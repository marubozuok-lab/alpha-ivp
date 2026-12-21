"""
Alpha Dashboard - daily IVP table.

Every trading day (GitHub Actions cron) this script:
  1. Screens the universe: US stocks / ADRs / ETFs, last close >= MIN_PRICE,
     average daily volume (shares) over VOL_WINDOW days >= MIN_AVG_VOL, and listed options.
  2. Keeps a 1-year history of IV30 per ticker (ATM, monthly expiry closest to 30 DTE,
     average of call+put implied vol from the option's daily close vs the stock's daily close).
     Missing days are back-filled automatically, so the first run builds the whole year.
  3. IVP = % of the previous 252 trading days with IV30 lower than today (same definition
     as lib/ivrank.percentile_rank in the backtest lab).
  4. Adds sector / industry (Yahoo) and the next earnings date (Nasdaq calendar, Yahoo fallback).
  5. Writes data/ivp.json for the dashboard.

Key: env var MASSIVE_API_KEY (GitHub secret). Never written to disk.
"""
import datetime as dt, json, math, os, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import exp, log, sqrt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
BASE = "https://api.massive.com"

MIN_PRICE = 50.0
MIN_AVG_VOL = 1_000_000
VOL_WINDOW = 20
LOOKBACK = 252            # IVP window (trading days)
KEEP_DAYS = 280           # history kept per ticker
MIN_OBS = 126             # IVP shown as partial below this many observations
MIN_SHOW = 60             # below this many observations IVP is not shown at all (too little history)
TARGET_DTE = 30
TIME_BUDGET_MIN = float(os.environ.get("TIME_BUDGET_MIN", "300"))
T0 = time.time()

SECTOR_HE = {
    "Technology": "טכנולוגיה", "Financial Services": "פיננסים", "Healthcare": "בריאות",
    "Consumer Cyclical": "צריכה מחזורית", "Consumer Defensive": "צריכה בסיסית",
    "Industrials": "תעשייה", "Energy": "אנרגיה", "Utilities": "תשתיות",
    "Real Estate": "נדל\"ן", "Basic Materials": "חומרי גלם", "Communication Services": "תקשורת",
}


def log_(*a):
    print("[%5.1fm]" % ((time.time() - T0) / 60), *a, flush=True)


def out_of_time():
    return (time.time() - T0) / 60 > TIME_BUDGET_MIN


def jload(name, default):
    fp = os.path.join(DATA, name)
    if os.path.exists(fp):
        with open(fp) as f:
            return json.load(f)
    return default


def jsave(name, obj, compact=True):
    fp = os.path.join(DATA, name)
    with open(fp + ".tmp", "w") as f:
        json.dump(obj, f, separators=(",", ":") if compact else None, ensure_ascii=False,
                  indent=None if compact else 1)
    os.replace(fp + ".tmp", fp)


# ---------------------------------------------------------------- Massive REST
def mget(path, params=None, retries=8):
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        sys.exit("MASSIVE_API_KEY is not set")
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            try:
                d = json.load(e)
            except Exception:
                d = {"status": "HTTP%d" % e.code}
            if e.code == 429:
                time.sleep(15); last = d; continue
        except Exception as e:
            last = e; time.sleep(2 + 2 * i); continue
        st = d.get("status")
        if st == "ERROR" and "exceeded" in (d.get("error") or ""):
            time.sleep(15); last = d; continue     # stocks plan rate limit (~5/min)
        if st in ("OK", "DELAYED", "NOT_AUTHORIZED"):
            return d
        last = d; time.sleep(2 + 2 * i)
    raise RuntimeError("Massive request failed %s: %s" % (path, last))


def mget_all(path, params):
    d = mget(path, params)
    out = list(d.get("results") or [])
    nxt = d.get("next_url")
    while nxt:
        u = urllib.parse.urlparse(nxt)
        q = dict(urllib.parse.parse_qsl(u.query)); q.pop("apiKey", None)
        d = mget(u.path, q)
        out += d.get("results") or []
        nxt = d.get("next_url")
    return out


# ---------------------------------------------------------------- Black-Scholes
def _N(x):
    return 0.5 * (1 + math.erf(x / sqrt(2)))


def rate(d):
    y = d.year + (d.month - 1) / 12
    if y < 2024.7: return 0.052
    if y < 2025.0: return 0.046
    if y < 2026.0: return 0.042
    return 0.037


def bs_call(S, K, T, sig, r):
    d1 = (log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqrt(T)); d2 = d1 - sig * sqrt(T)
    return S * _N(d1) - K * exp(-r * T) * _N(d2)


def implied(P, S, K, T, r, cp):
    if T <= 0 or P <= 0: return None
    if cp == "P":
        P = P + S - K * exp(-r * T)            # put -> call by parity
    if P <= max(S - K * exp(-r * T), 0.0) + 1e-4: return None
    lo, hi = 1e-3, 5.0
    if bs_call(S, K, T, hi, r) < P: return None
    for _ in range(70):
        m = 0.5 * (lo + hi)
        if bs_call(S, K, T, m, r) > P: hi = m
        else: lo = m
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- market data
def update_grouped(trading_days_needed=KEEP_DAYS + VOL_WINDOW):
    """data/grouped.json = {date: {ticker: [close, volume]}} (unadjusted), last ~300 trading days.
    Only tickers with close >= 0.6*MIN_PRICE and volume >= 200k are stored to keep the file small."""
    g = jload("grouped.json", {})
    tried = set(jload("grouped_empty.json", []))      # weekdays known to be holidays
    today = dt.date.today()
    d, found, steps = today, 0, 0
    while found < trading_days_needed and steps < 470 and not out_of_time():
        k = d.isoformat()
        if k in g:
            found += 1
        elif d == today and dt.datetime.now(dt.timezone.utc).hour < 22:
            pass                                          # US session not closed yet: never store a partial day
        elif d.weekday() < 5 and k not in tried:
            r = mget("/v2/aggs/grouped/locale/us/market/stocks/%s" % k, {"adjusted": "false"})
            rows = r.get("results") or []
            if rows:
                g[k] = {x["T"]: [x["c"], x.get("v", 0)] for x in rows
                        if x.get("c", 0) >= MIN_PRICE * 0.6 and x.get("v", 0) >= 200_000}
                found += 1
                log_("grouped", k, len(g[k]))
                if len(g) % 20 == 0: jsave("grouped.json", g)
            elif d < today - dt.timedelta(days=1):       # today/yesterday may not be published yet
                tried.add(k)
        d -= dt.timedelta(days=1); steps += 1
    days = sorted(g)[-(KEEP_DAYS + VOL_WINDOW + 10):]
    g = {k: g[k] for k in days}
    jsave("grouped.json", g); jsave("grouped_empty.json", sorted(tried)[-400:])
    return g


def ticker_types(refresh_days=7):
    """{ticker: {"name":..,"type":"CS"|"ADRC"|"ETF"}} from Massive reference, refreshed weekly."""
    meta = jload("tickers.json", {})
    TYPES = ["CS", "ADRC", "ETF", "ETV"]
    if meta.get("_ts") and meta.get("types") == TYPES and (time.time() - meta["_ts"]) < refresh_days * 86400:
        return meta["data"]
    data = {}
    for typ in TYPES:
        for x in mget_all("/v3/reference/tickers", {"market": "stocks", "type": typ, "active": "true", "limit": 1000}):
            data[x["ticker"]] = {"name": x.get("name", ""), "type": typ}
        log_("tickers", typ, len(data))
    jsave("tickers.json", {"_ts": time.time(), "types": TYPES, "data": data})
    return data


def screen(g, types):
    days = sorted(g)
    last = days[-1]; win = days[-VOL_WINDOW:]
    out = []
    for t, (c, v) in g[last].items():
        if t not in types or c < MIN_PRICE: continue
        vols = [g[d].get(t, [0, 0])[1] for d in win]
        if sum(vols) / len(win) >= MIN_AVG_VOL:
            out.append(t)
    return sorted(out)


# ---------------------------------------------------------------- IV30 history
def third_friday(y, m):
    d = dt.date(y, m, 15)
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


def monthly_for(day):
    """monthly (3rd Friday) expiry with DTE closest to 30, at least 10 days out."""
    c = []
    for k in range(0, 4):
        y, m = day.year + (day.month - 1 + k) // 12, (day.month - 1 + k) % 12 + 1
        e = third_friday(y, m)
        if (e - day).days >= 10: c.append(e)
    return min(c, key=lambda e: abs((e - day).days - TARGET_DTE))


def option_daily(occ, d0, d1):
    r = mget("/v2/aggs/ticker/%s/range/1/day/%s/%s" % (urllib.parse.quote(occ), d0, d1),
             {"adjusted": "false", "sort": "asc", "limit": 5000})
    out = {}
    for x in r.get("results") or []:
        day = dt.datetime.fromtimestamp(x["t"] / 1000, dt.timezone.utc).date().isoformat()
        out[day] = (x["c"], x.get("vw") or x["c"], x.get("v", 0))
    return out


def iv_for_days(t, days, closes):
    """IV30 for one ticker on the given trading days. -> {day: iv or None}"""
    res = {d: None for d in days}
    groups = {}
    for d in days:
        groups.setdefault(monthly_for(dt.date.fromisoformat(d)), []).append(d)
    for fri, ds in groups.items():
        Ss = [closes[d] for d in ds if closes.get(d)]
        if not Ss: continue
        cs = mget_all("/v3/reference/options/contracts", {
            "underlying_ticker": t, "as_of": ds[0], "contract_type": "call",
            "expiration_date.gte": (fri - dt.timedelta(days=1)).isoformat(),   # Thursday if Friday is a holiday
            "expiration_date.lte": fri.isoformat(),
            "strike_price.gte": round(min(Ss) * 0.85, 2), "strike_price.lte": round(max(Ss) * 1.15, 2),
            "limit": 1000})
        # standard contracts only: root == underlying (adjusted ones after splits/spin-offs are e.g. O:FDX1...)
        root = "O:" + t.replace(".", "")
        cs = [c for c in cs if c["ticker"].startswith(root) and c["ticker"][len(root)].isdigit()]
        if not cs: continue
        exp_ = max(c["expiration_date"] for c in cs)
        cs = [c for c in cs if c["expiration_date"] == exp_]
        by_k = {}
        for c in cs:
            by_k.setdefault(float(c["strike_price"]), c["ticker"])
        ks = sorted(by_k)
        pick = {d: sorted(ks, key=lambda k: abs(k - closes[d]))[:3] for d in ds if closes.get(d)}
        need = sorted({k for v in pick.values() for k in v})
        bars = {}
        for k in need:
            call_occ = by_k[k]
            put_occ = call_occ[:-9] + "P" + call_occ[-8:]      # O:AAPL251219C00150000 -> ...P...
            bars[(k, "C")] = option_daily(call_occ, ds[0], ds[-1])
            bars[(k, "P")] = option_daily(put_occ, ds[0], ds[-1])
        e = dt.date.fromisoformat(exp_)
        for d, kk in pick.items():
            day = dt.date.fromisoformat(d)
            T = ((e - day).days) / 365.0; r = rate(day)
            if T <= 0: continue
            vals = []
            for k in kk:
                c, p = bars[(k, "C")].get(d), bars[(k, "P")].get(d)
                if not (c and p): continue
                # same-day VWAPs of the call and the put -> parity-implied spot (time-aligned, dividend-adjusted)
                F = c[1] - p[1] + k * exp(-r * T)
                if not (0.7 * closes[d] < F < 1.3 * closes[d]): continue
                v = implied(c[1], F, k, T, r, "C")
                if v and 0.02 < v < 4: vals.append(v)
            if vals:
                vals.sort(); res[d] = round(vals[len(vals) // 2], 5)
    return res


def update_history(universe, g):
    hist = jload("iv_history_v3.json", {})          # {ticker: {date: iv}}
    tried = jload("iv_tried_v3.json", {})           # {ticker: {date: n_attempts}} for days with no data
    days = sorted(g)[-KEEP_DAYS:]
    recent = set(days[-5:])

    def todo(t):
        h = hist.get(t, {}); tr = tried.get(t, {})
        return [d for d in days if d not in h and g[d].get(t) and (d in recent and tr.get(d, 0) < 3 or tr.get(d, 0) < 1)]

    jobs = [(t, todo(t)) for t in universe]
    jobs = [j for j in jobs if j[1]]
    jobs.sort(key=lambda j: len(j[1]))           # daily updates first, then back-fills
    log_("tickers needing IV:", len(jobs), "days:", sum(len(j[1]) for j in jobs))

    def run(job):
        t, ds = job
        closes = {d: g[d][t][0] for d in ds}
        return t, iv_for_days(t, ds, closes)

    done = 0
    with ThreadPoolExecutor(12) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for f in as_completed(futs):
            try:
                t, res = f.result()
            except Exception as e:
                log_("IV error", e); continue
            for d, v in res.items():
                if v is None:
                    tried.setdefault(t, {})[d] = tried.get(t, {}).get(d, 0) + 1
                else:
                    hist.setdefault(t, {})[d] = v
            done += 1
            if done % 25 == 0:
                log_("IV done", done, "/", len(jobs)); jsave("iv_history_v3.json", hist); jsave("iv_tried_v3.json", tried)
            if out_of_time():
                log_("time budget reached - saving partial progress")
                for x in futs: x.cancel()
                break
    keep = set(days)
    hist = {t: {d: v for d, v in h.items() if d in keep} for t, h in hist.items()}
    tried = {t: {d: n for d, n in h.items() if d in keep} for t, h in tried.items()}
    jsave("iv_history_v3.json", hist); jsave("iv_tried_v3.json", tried)
    return hist


def despike(series, k=2.5, w=5):
    """drop single-day prints far above both neighbours' median (bad trades, corporate actions)."""
    out = []
    for i, (d, v) in enumerate(series):
        nb = [x for _, x in series[max(0, i - w):i] + series[i + 1:i + 1 + w]]
        if len(nb) >= 4:
            m = sorted(nb)[len(nb) // 2]
            if v > k * m or v < m / k: continue
        out.append((d, v))
    return out


def ivp(series):
    """series: list of (date, iv) sorted. -> (iv_last, ivp, n_obs) using the previous LOOKBACK obs."""
    series = despike(series)
    if not series: return None, None, 0
    last = series[-1][1]
    w = [v for _, v in series[-LOOKBACK - 1:-1]]
    if not w: return last, None, 0
    return last, round(100.0 * sum(1 for v in w if v < last) / len(w), 1), len(w)


# ---------------------------------------------------------------- sector + earnings
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36", "Accept": "application/json"}


def profiles(universe, types):
    prof = jload("profiles.json", {})
    stale = [t for t in universe if t not in prof or time.time() - prof[t].get("_ts", 0) > 30 * 86400
             or (not prof[t].get("sector") and time.time() - prof[t].get("_ts", 0) > 86400)]
    if stale:
        try:
            import yfinance as yf
        except ImportError:
            yf = None
        for i, t in enumerate(stale):
            p = {"_ts": time.time()}
            if yf:
                try:
                    info = yf.Ticker(t.replace(".", "-")).info or {}
                    if types.get(t, {}).get("type") in ("ETF", "ETV"):
                        p["sector"] = "ETF"; p["industry"] = info.get("category") or ""
                    else:
                        p["sector"] = info.get("sector") or ""; p["industry"] = info.get("industry") or ""
                except Exception as e:
                    log_("yahoo profile", t, str(e)[:80])
            prof[t] = p
            time.sleep(0.4)
            if i % 50 == 49: jsave("profiles.json", prof); log_("profiles", i + 1, "/", len(stale))
            if out_of_time(): break
        jsave("profiles.json", prof)
    return prof


def nasdaq_earnings(days_ahead=110):
    """{ticker: (date, time)} from the Nasdaq earnings calendar for the coming days."""
    out = {}
    today = dt.date.today()
    fails = 0
    for i in range(0, days_ahead):
        if fails >= 3 and not out:
            log_("nasdaq calendar unreachable from this runner - using Yahoo only"); break
        d = today + dt.timedelta(days=i)
        if d.weekday() >= 5: continue
        try:
            req = urllib.request.Request("https://api.nasdaq.com/api/calendar/earnings?date=" + d.isoformat(), headers=UA)
            with urllib.request.urlopen(req, timeout=12) as r:
                rows = ((json.load(r).get("data") or {}).get("rows")) or []
        except Exception as e:
            fails += 1; log_("nasdaq", d, str(e)[:60]); continue
        for x in rows:
            s = (x.get("symbol") or "").strip().upper()
            if s and s not in out:
                tm = x.get("time") or ""
                out[s] = (d.isoformat(), "BMO" if "pre" in tm else "AMC" if "after" in tm else "")
        time.sleep(0.25)
    log_("nasdaq earnings tickers:", len(out))
    return out


def yahoo_earnings(t):
    try:
        import yfinance as yf
        cal = yf.Ticker(t.replace(".", "-")).calendar or {}
        ds = cal.get("Earnings Date") if isinstance(cal, dict) else None
        ds = [x for x in (ds or []) if x >= dt.date.today()]
        return (min(ds).isoformat(), "") if ds else None
    except Exception:
        return None


def earnings(universe, types):
    cache = jload("earnings.json", {})
    nas = nasdaq_earnings()
    today = dt.date.today().isoformat()
    for t in universe:
        if types.get(t, {}).get("type") in ("ETF", "ETV"): continue
        if t in nas:
            cache[t] = {"date": nas[t][0], "time": nas[t][1], "src": "nasdaq", "_ts": time.time()}
        elif (not cache.get(t) or cache[t].get("date", "") < today
              or time.time() - cache[t].get("_ts", 0) > 3 * 86400) and not out_of_time():
            y = yahoo_earnings(t)
            cache[t] = ({"date": y[0], "time": "", "src": "yahoo", "_ts": time.time()} if y
                        else {"date": "", "time": "", "src": "", "_ts": time.time()})
            time.sleep(0.3)
    jsave("earnings.json", cache)
    return cache


# ---------------------------------------------------------------- main
def main():
    types = ticker_types()
    g = update_grouped()
    universe = screen(g, types)
    log_("universe:", len(universe))
    hist = update_history(universe, g)
    prof = profiles(universe, types)
    earn = earnings(universe, types)

    last_day = sorted(g)[-1]
    today = dt.date.today()
    rows = []
    for t in universe:
        ser = sorted(hist.get(t, {}).items())
        if not ser: continue                      # no listed options / no data
        iv, p, n = ivp(ser)
        if n < MIN_SHOW: p = None
        if iv and iv > 1.5:                       # >150% IV30 on a $50+ liquid name = data problem (e.g. FDX after the spin-off)
            log_("suspect IV hidden", t, round(iv * 100)); iv, p = None, None
        pr = prof.get(t, {}); e = earn.get(t, {})
        sec = pr.get("sector") or ""
        days_to = (dt.date.fromisoformat(e["date"]) - today).days if e.get("date") else None
        rows.append({
            "t": t, "name": types.get(t, {}).get("name", ""), "type": "ETF" if types.get(t, {}).get("type") in ("ETF", "ETV") else "STK",
            "sector": sec, "sector_he": "תעודת סל" if sec == "ETF" else SECTOR_HE.get(sec, sec),
            "industry": pr.get("industry") or "", "price": round(g[last_day][t][0], 2),
            "avg_vol": int(sum(g[d].get(t, [0, 0])[1] for d in sorted(g)[-VOL_WINDOW:]) / VOL_WINDOW),
            "iv": round(iv * 100, 1) if iv else None, "iv_date": ser[-1][0],
            "ivp": p, "n_obs": n, "partial": n < MIN_OBS,
            "earn": e.get("date") or None, "earn_time": e.get("time") or "", "days_to_earn": days_to,
        })
    out = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "market_date": last_day,
        "rules": {"min_price": MIN_PRICE, "min_avg_vol": MIN_AVG_VOL, "vol_window": VOL_WINDOW,
                  "ivp_lookback": LOOKBACK, "iv": "ATM IV30, monthly expiry closest to 30 DTE, median over 3 nearest strikes, put-call parity on same-day option VWAPs"},
        "complete": not out_of_time(),
        "rows": sorted(rows, key=lambda r: r["t"]),
    }
    jsave("ivp.json", out, compact=False)
    log_("wrote ivp.json rows:", len(rows), "complete:", out["complete"])


if __name__ == "__main__":
    main()
