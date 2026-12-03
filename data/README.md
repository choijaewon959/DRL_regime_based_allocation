# Bloomberg research data

The preparation command reads the committed snapshots offline by default. With `USE_BBG=true` it requests raw Bloomberg levels, validates the returns and writes each parquet with its adjacent provenance file. The same market registry specifies the expected index, bill and yield field during a refresh and an offline check. An existing shell setting takes precedence over the value in `.env`. [Setup and data commands](../README.md#reproduce-the-project)

Each parquet contains one domestic equity index and its local three-month government yield, aligned to that equity market's trading sessions. For an alternate storage location, set `BBG_PARQUET` to the U.S. `*_daily.parquet` path. The German and Japanese files use the names below in that same directory. The December 2, 2026 snapshot contains the following inputs.

| File | Equity level | Bill series and yield field | Usable dates | Sessions |
| --- | --- | --- | --- | ---: |
| `bloomberg/spxt_index_daily.parquet` | S&P 500 gross total return, USD. Historical `SPX Index` gross-dividend field joined to `SPXT Index`, `PX_LAST` | `USGG3M Index`, `PX_LAST` | 1970-01-02 to 2026-12-02 | 14,353 |
| `bloomberg/dax_index_daily.parquet` | DAX gross return, EUR, `DAX Index` | `GTDEM3M Govt`, `YLD_YTM_MID` | 2002-11-19 to 2026-12-02 | 6,107 |
| `bloomberg/nkytr_index_daily.parquet` | Nikkei 225 total return, JPY, `NKYTR Index` | `GJGB3M Index`, `PX_LAST` | 2002-01-07 to 2026-12-02 | 6,099 |

Each index provider incorporates reinvested dividends and handles constituent splits when constructing the level. Percentage changes in that level give the equity total return. The German bill series quotes a price as well as a yield, so the collector explicitly requests its mid yield to maturity. For the two yield indices, the quoted index level is already an annual percentage. The adjacent metadata files record the Bloomberg identifiers, requested and realized dates, collection timestamps and library versions.

For the U.S., the collector scales `SPX Index / TOT_RETURN_INDEX_GROSS_DVDS` to the first `SPXT Index / PX_LAST` close on September 11, 1989. The historical field supplies returns through that session. Subsequent returns come from SPXT. A December 1969 close and bill yield supply the first January 1970 return. In 1970, the historical field's dividend contribution appears at month-end, which affects daily signals. The collector excludes the four repeated SPXT closes dated September 11–14, 2001 before lagging yields or calculating returns. [SEC market closure review](https://www.sec.gov/divisions/marketreg/lessonslearned.htm)

## Schema and timing

| Column | Definition |
| --- | --- |
| `adjusted_close` | Local-currency total-return index level |
| `treasury_yield_pct` | Latest available local bill yield, in annual percent, at or before the equity session |
| `lagged_treasury_yield_pct` | Yield available on the preceding equity session |
| `asset_return` | Fractional change in the index since the previous session |
| `cash_return` | Lagged annual percentage yield divided by 25,200 |
| `excess_return` | Equity return less cash return |

Rows are dated by realization. The weight held at close t earns the return realized on session t+1. The market signal used for that trade comes from t−1. Cash uses a 252-session accrual approximation and can earn a negative return. Each experiment uses its domestic trading calendar. All three pulls requested history from 1970. The table reports actual paired index and bill coverage. The original paper used Global Financial Data bill yields. [Signal and execution timing](../docs/METHODOLOGY.md#signals-and-execution) · [Shu, Yu and Mulvey, section 2](https://arxiv.org/html/2402.05272#S2)

The three Bloomberg snapshots and their provenance are included in the repository for offline research. Bloomberg data are licensed.

## Monthly-λ walk-forward notebook

`notebooks/regime_allocation.ipynb` uses `src.us_history.prepare_us_history` to join WRDS/CRSP decimal `DlyTotRet` for 1970–1989 with saved Bloomberg SPXT `asset_return` from January 1990. The splice uses returns directly, never a percentage change across unrelated price levels. The pre-1990 CRSP value-weighted S&P 500-universe index (`INDNO=1000500`) and post-1990 SPXT index are different proxies.

The newer `wrds/spx_500_index.csv` contains only dates and IDs. Its rows match the return-bearing extract restored from commit `390b760` into `wrds/spx_500_returns.csv`; the date-only input is preserved. Its recovery provenance is recorded in `wrds/spx_500_returns_metadata.json`. WRDS extracts and the generated merged history stay local.

`fred/dtb3.csv` and its original download sidecar restore the earlier public Treasury snapshot from that same commit. Use its discount-basis quote through 1989 and Bloomberg USGG3M quotes from 1990. Treasury income is the preceding merged equity session's yield divided by `100 * 252`; the first 1970 row uses an actual December 1969 quote, and the first 1990 cash return uses the last 1989 quote. There is no backfill or conversion from discount to investment yield. This is a yield-based return proxy.

The prepared file is `processed/us_wrds_bloomberg_daily.parquet`, with source flags and SHA-256 provenance in its metadata sidecar. Initial model training begins in 1970; initial online validation is 1982–1989. Performance covers January 1990–December 2023, with genuine delayed JM signals from 1990 rather than a Treasury-only startup through 2009. Keep the requested unrooted features, no clipping, `jump_penalty=λ`, semiannual 3,000-session refits and separate monthly eight-year λ selection for delays 1, 5 and 10. Every delay has 408 monthly selections over the 34-year evaluation. The fixed-λ diagnostic compares online regime switches per year over 1982–2023 with Table 3 of the paper; it uses 42 calendar years, before delay and monthly λ selection.

Metrics, daily backtests, audits, figures, the executed notebook and HTML report are saved under `results/spxt_walk_forward/`. The three-market DQN workflow remains separate.
