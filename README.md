# Alpha Dashboard - IVP table data

Daily job (GitHub Actions, Mon-Fri 23:20 UTC) that builds `data/ivp.json` for the IVP tab of the Alpha Dashboard.

- Universe: US stocks, ADRs and ETFs with last close >= $50 and 20-day average volume >= 1M shares, with listed options.
- IV30: ATM, monthly expiry closest to 30 DTE, average of call and put implied vol (Black-Scholes on the option's daily close vs the stock's daily close). Source: Massive.
- IVP: % of the previous 252 trading days with a lower IV30. Tickers with < 126 days of history are flagged `partial`.
- Sector / industry: Yahoo. Earnings date: Nasdaq earnings calendar, Yahoo as fallback.
- The first run back-fills one year automatically; if it runs out of time it saves progress and the next run continues.

Secret required: `MASSIVE_API_KEY` (Settings > Secrets and variables > Actions).
Run manually: Actions > daily-ivp > Run workflow.
