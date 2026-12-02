# Data

Run `python src/data_collector.py` from the project root to download SPY prices
and FRED DGS3MO yields. Use `--ticker`, `--start`, `--end` and `--data-dir` to
change the defaults. Start is inclusive; end is exclusive and defaults to today.

- `raw/spy_prices.csv`: Yahoo Finance close and dividend/split-adjusted close.
- `raw/dgs3mo.csv`: original daily Treasury yields, including missing observations.
- `processed/spy_daily.csv`: aligned equity-session prices, yields and returns.
- `processed/spy_metadata.json`: requested dates, coverage, sources and versions.

Raw files include up to 14 calendar days before the requested start for
initialization. Rows without a previous price or usable lagged yield are omitted
from processed data. Prices are never filled; missing yields use only earlier
observations. Filenames containing `spy` change with the chosen ticker.

| Processed column | Meaning |
| --- | --- |
| `close` | Unadjusted equity close |
| `adjusted_close` | Dividend/split-adjusted equity close |
| `treasury_yield_pct` | Latest available yield on or before the session date, in annualized percent |
| `lagged_treasury_yield_pct` | Yield carried from the previous equity session |
| `asset_return` | Adjusted close-to-close simple return |
| `cash_return` | Lagged yield divided by `100 * 252` |
| `excess_return` | Asset return minus cash return |

Returns are decimals and are indexed by the date they are realized. An allocation
chosen at close **t** earns the return on row **t+1**. Do not use row t's return as
the reward for an action chosen with row t's information. Cash is the project's
252-session approximation, without a separate weekend accrual multiplier.

Sources: [Yahoo Finance via yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
and [FRED DGS3MO](https://fred.stlouisfed.org/series/DGS3MO).
Downloads are current historical snapshots, not historical publication vintages.
Re-running collection replaces the corresponding files; retain a snapshot for
reproducible experiments.
