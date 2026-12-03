# Data

- `raw/spy_500_index.csv`: original user-provided equity returns, unchanged. Use `DlyCalDt` and decimal daily total return `DlyTotRet` directly. `INDNO=1000500` identifies the CRSP value-weighted S&P 500 universe index. Coverage is 1970–2025; this experiment ends in 2023.
- `raw/dtb3.csv`: unmodified FRED daily US 3-month Treasury bill quotes, including December 1969 quotes to initialize the first equity return.
- `raw/treasury_source.json`: download URL, date bounds, quote basis, timestamp and raw-file SHA-256.
- `treasury/daily.csv`: processed daily inputs, described below.
- `treasury/sources.json`: both raw source filenames/hashes, Treasury formula and processed coverage.
- `results/`: current performance, daily backtests, refit/selection audits and settings for every delay.

The notebook uses two small functions: `collect_treasury()` downloads or reuses
raw DTB3 quotes; `preprocess()` reads the two local sources and writes the
processed dataset. Preprocessing never downloads data. To run them directly:

```sh
python -m src.data_collector
python -m src.preprocessor
```

`treasury/daily.csv` contains:

| Column | Meaning |
| --- | --- |
| `date` | Equity return realization date |
| `asset_return` | Supplied daily equity total return (`DlyTotRet`, decimal) |
| `treasury_yield_pct` | Current or most recent available DTB3 quote, annualized percent |
| `lagged_treasury_yield_pct` | Quote from the previous equity session; a genuine prior quote initializes the first row |
| `cash_return` | Estimated Treasury return: lagged yield / (100 × 252) |
| `excess_return` | Equity return minus estimated Treasury return |

DTB3 is the daily US 3-month Treasury bill secondary-market rate quoted on a
**discount basis**. Treasury daily return is approximated as the previous
equity session's annualized quote divided by `100 * 252`. This is not a
bill-price holding-period return, and no discount-to-investment-basis
conversion is applied. It is a public proxy for the paper's GFD series.
Missing quotes are forward-filled; yields are never backfilled. The first
1970 equity return uses a quote actually observed in December 1969.
Historical snapshots are not point-in-time vintages.

The notebook plots cumulative sums of daily excess returns; red shading marks executed Treasury holding dates. CAGR uses compounded total portfolio returns.
Strategy returns use `DlyTotRet` directly. The original input file remains intact.

The paper's chronology is implemented:

- Initial training history: **1970–1981**, approximately 12 years.
- Initial online validation: **1982–1989**, eight calendar years.
- Out-of-sample evaluation: **1990–2023**, 34 calendar years.
- Training/inference: rolling **3,000 sessions**, model/scaler refits every January and July.
- λ selection: **monthly**, using the latest eight years of past online strategy returns; **408 selections per delay** during testing.
- Paper execution delays: **1, 5 and 10**, corresponding to signal/λ shifts **2, 6 and 11**. A close-t signal executes at close t+d and earns the return dated t+d+1. Each delay has its own matching validation and penalty selections.
- λ candidates: **0, 5, 15, 35, 70, 150**, a fixed replication grid selected using past validation only; the paper’s exact CV grid is unpublished.
- Costs: initial portfolio establishment is free; subsequent equity weight changes cost **10 bp** per unit traded. All runs share evaluation dates.

Validation and model training continue to move forward throughout testing;
the initial 1982–1989 window is not held fixed. Previous test observations
are available only for subsequent decisions.

Sources: user-provided index CSV; [CRSP identifier guide](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/);
[FRED DTB3](https://fred.stlouisfed.org/series/DTB3);
[Shu et al., Section 3.4.3](https://arxiv.org/html/2402.05272#S3.SS4.SSS3).
