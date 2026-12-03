# Bloomberg research data

Copy `.env.template` to `.env` in the project root. With the default
`USE_BBG=false`, data preparation reads the saved parquet offline. To refresh
from a logged-in Terminal, set `USE_BBG=true` in the copy. Run the preparation
command through `uv run --env-file .env` to load the file. An existing shell
setting takes precedence.

Each parquet contains one domestic equity index and its local three-month government yield, aligned to that equity market's trading sessions. The December 2, 2026 snapshot contains the following inputs.

| File | Equity level (PX_LAST) | Bill series and yield field | Usable dates | Sessions |
| --- | --- | --- | --- | ---: |
| `bloomberg/spxt_index_daily.parquet` | S&P 500 gross total return, USD, `SPXT Index` | `USGG3M Index`, `PX_LAST` | 1989-09-12 to 2026-12-02 | 9,379 |
| `bloomberg/dax_index_daily.parquet` | DAX gross return, EUR, `DAX Index` | `GTDEM3M Govt`, `YLD_YTM_MID` | 2002-11-19 to 2026-12-02 | 6,107 |
| `bloomberg/nkytr_index_daily.parquet` | Nikkei 225 total return, JPY, `NKYTR Index` | `GJGB3M Index`, `PX_LAST` | 2002-01-07 to 2026-12-02 | 6,099 |

Each index provider incorporates reinvested dividends and handles constituent splits when constructing the level. Percentage changes in that level give the equity total return. The German bill series quotes a price as well as a yield, so the collector explicitly requests its mid yield to maturity. For the two yield indices, the quoted index level is already an annual percentage. The adjacent metadata files record the Bloomberg identifiers, requested and realized dates, collection timestamps and library versions.

## Schema and timing

| Column | Definition |
| --- | --- |
| `adjusted_close` | Local-currency total-return index level |
| `treasury_yield_pct` | Latest available local bill yield, in annual percent, at or before the equity session |
| `lagged_treasury_yield_pct` | Yield available on the preceding equity session |
| `asset_return` | Fractional change in the index since the previous session |
| `cash_return` | Lagged annual percentage yield divided by 25,200 |
| `excess_return` | Equity return less cash return |

Rows are dated by realization. A weight chosen after observing session t earns the return on session t+1 under the project's close-to-close convention. Cash uses a 252-session accrual approximation and can earn a negative return. Each experiment uses its own market calendar. The original paper uses Global Financial Data bill yields and begins in 1970. These Bloomberg snapshots have different coverage. [Shu, Yu and Mulvey, section 2](https://arxiv.org/html/2402.05272#S2)

The snapshots and their provenance were committed locally at the project owner's request. Bloomberg data are licensed. The files under `raw/` and `processed/` belong to the legacy SPY collector. The Bloomberg research pipeline reads the three parquet files above.
