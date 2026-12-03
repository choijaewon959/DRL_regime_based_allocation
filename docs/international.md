# Germany and Japan: the frozen U.S. design out of market

Shu, Yu and Mulvey (2024) test the jump-model 0/1 rule separately on the S&P 500, the DAX and the Nikkei 225. This project does the same for the DQN. The design is chosen on U.S. validation data only. The DAX and the Nikkei 225 then show whether the agent's behavior carries over to markets it was not designed on.

## Data

Each market uses its own Bloomberg series in local currency. There is no currency conversion and no mixing of returns across markets. [data/README.md](../data/README.md) records the fields and snapshot dates.

| Market | Total-return index | 3-month cash yield | Currency |
| --- | --- | --- | --- |
| United States | `SPXT Index` (S&P 500 total return) | `USGG3M Index`, `PX_LAST` | USD |
| Germany | `DAX Index` (a performance index: dividends reinvested) | `GTDEM3M Govt`, `YLD_YTM_MID` | EUR |
| Japan | `NKYTR Index` (Nikkei 225 gross total return) | `GJGB3M Index`, `PX_LAST` | JPY |

The German bill uses its mid yield because a bill's last price can be a price rather than a yield. `src.international_data` refuses a saved file whose metadata names any other series, such as the price-only `DAXK Index` or `NKY Index`. German and Japanese bill yields were negative for several years, so holding cash lost money in those years.

## What is frozen and what is local

The U.S. run (`src.train`) writes its choices to `selection.json` in the study directory. The foreign agents reuse that design.

- **Frozen from the United States.** State set, drawdown penalty kappa, network, DQN hyperparameters, training steps, episode length, action grid, trading cost, the validation-Sharpe checkpoint rule and the seeds.
- **Fit locally in each market.** The three features, the online jump-model labels (own 3,000-session window, λ = 50), the feature scaler (own training span), returns and cash, and the agents themselves.

Nothing is tuned on German or Japanese data. Foreign validation data choose only each seed's best checkpoint, as in the United States.

## Splits

Bloomberg's daily history for both foreign series starts in 2002. The jump model needs 3,000 feature rows after a 120-session warm-up, so online labels begin in January 2015 for the Nikkei and in July 2015 for the DAX. The U.S. split, which trains through 2014, would leave the foreign agents nothing to train on. The foreign splits are therefore as follows.

| Split | Realized returns | U.S. counterpart |
| --- | --- | --- |
| Train | First label to 2016-12-31 | First label (2002) to 2014-12-31 |
| Validation | 2017-01-01 to 2018-12-31 | 2015-01-01 to 2018-12-31 |
| Test | 2019-01-01 to the end of the data | Same dates |

All three markets use the same held-out calendar period. Trading dates follow local exchange holidays. Each market's `coverage.csv` records its first and last decision dates and session counts. Training requires at least one 252-session episode.

These splits carry three consequences that bear on any conclusion:

- **Short training.** A foreign agent trains on 1.5 years of labelled sessions in Germany and 2 years in Japan, against about twelve in the United States. Its 252-session episodes overlap heavily, so training revisits each session many times. Expect more overfitting and wider seed dispersion than in the U.S. run.
- **Short validation.** Two validation years instead of four make each seed's checkpoint choice noisier.
- **Unequal market history.** 2015-2016 contains the August 2015 and early-2016 sell-offs, so both regimes appear in training. The test span, though, includes market episodes that training never saw.

## Run it

From the project root, after `uv sync --locked` and copying `.env.template` to `.env`, one command runs the whole study for one fixed seed:

```powershell
uv run --env-file .env python -m src.run_project --seeds 0
```

It writes to `results/seeds-0/`. To run each stage separately using the default `results/` directory:

```powershell
uv run --env-file .env python -m src.international_data
uv run --env-file .env python -m src.train --seeds 0
uv run --env-file .env python -m src.evaluate
uv run --env-file .env python -m src.international --seeds 0
uv run --env-file .env python -m src.report --extra-metrics results/international/de/metrics.csv results/international/jp/metrics.csv
```

1. `src.train` trains the U.S. agents and freezes the design in `results/selection.json`.
2. `src.evaluate` scores the U.S. agents and baselines.
3. `src.international` trains one German and one Japanese agent with seed 0, evaluates them against the same three baselines and prints the test comparison for all three markets.
4. `src.report` adds the German and Japanese rows to the slides.

Without `--seeds`, `src.international` repeats the seeds recorded in the U.S. selection. The five-seed study is `uv run --env-file .env python -m src.run_project --seeds 0 1 2 3 4`, or the stages above with `--seeds 0 1 2 3 4` on `src.train` and no `--seeds` on `src.international`.

`--markets de` or `--markets jp` runs one market, and `--workers N` caps the parallel training processes. A rerun reuses a finished training run only if its configuration, market data and split dates match. Otherwise it stops and asks for a fresh `RESULTS_DIR`. Each process uses a single torch thread on the CPU, so a given seed reproduces the same agent on the same machine and package versions.

Evaluation replays each agent's best checkpoint on its validation span. The study stops if the replayed validation Sharpe differs from the one training recorded, because the test result would then belong to a different agent.

## Outputs

Everything is written under `RESULTS_DIR/international/`: `results/international/` stage by stage, or `results/seeds-0/international/` from `src.run_project --seeds 0`. Git ignores both. Model outputs are not committed. Each user regenerates them from a fixed seed.

| File | Contents |
| --- | --- |
| `summary.md` | Test metrics by market and strategy for the markets of the latest run. Agent cells read median [min, max] across seeds. The U.S. block appears when `src.evaluate` has run. |
| `<market>/metrics.csv` | Train, validation and test metrics for the baselines and each seed's agent, with a `market` column. `src.report --extra-metrics` reads it. |
| `<market>/coverage.csv` | Decision dates per split and the share traded on a bear label |
| `<market>/paths.parquet` | Daily weight, return and wealth of every strategy and seed |
| `<market>/equity_test.png` | Test wealth of the baselines, every seed and the seed median |
| `<market>/allocations_test.png` | Test weights of the agent and the rules |
| `<market>/runs/` | Each foreign seed's training curve, best checkpoint and summary |

## Reading the comparison

- **Compare within a market.** Each agent competes with buy-and-hold, the 0/1 rule and the fractional rule on the same dates, costs and cash. Levels across markets differ for reasons unrelated to the method.
- **Medians are per metric.** The median Sharpe and the median drawdown can come from different seeds, so no single seed's path produced the median row. The equity figure draws every seed, so no seed is picked for its test result.
- **Training variability.** Across-seed ranges condition on the same realized market history. Statistical inference about the difference between two strategies would also have to account for dependence between their returns and through time. This study reports descriptive comparisons.
- **Validation-to-test gap.** Compare the same policy across the two splits in `metrics.csv`. A gap can arise from checkpoint selection, market conditions or sampling variation. The gap alone cannot identify its cause.
- **Cash is relative.** The reward and Sharpe use returns in excess of local cash. With negative German and Japanese yields, going to cash earns less than zero in absolute terms, while the excess-return accounting treats it as neutral.

## References

- Shu, Y., Yu, C. and Mulvey, J. M. (2024). Downside risk reduction using regime-switching signals: a statistical jump model approach. arXiv:2402.05272.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.
