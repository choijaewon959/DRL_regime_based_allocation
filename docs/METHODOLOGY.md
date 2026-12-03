# Methodology

This document records every modelling and timing decision of the U.S. study, with the module that implements it and the test that guards it. Germany and Japan reuse these modules with their own splits, documented in `docs/international.md`.

## Data

The research input is the S&P 500 total-return index (`SPXT Index`, `PX_LAST`) and the 3-month Treasury bill yield (`USGG3M Index`, `PX_LAST`), saved once from Bloomberg to `data/bloomberg/spxt_index_daily.parquet` with a metadata sidecar. Provenance and coverage are in `data/README.md`.

SPXT reinvests each constituent's dividends on the ex-date. Constituent corporate actions do not move the level: a split changes shares and price together, and other actions go through the index divisor (S&P DJI, *S&P U.S. Indices Methodology* and *Index Mathematics Methodology*). The level is therefore the adjusted price. The Bloomberg request asks for raw values (`CshAdjNormal`, `CshAdjAbnormal` and `CapChg` all false), so the level is not adjusted a second time. `src.market_data.load_daily` refuses a file whose sidecar names any other series, so price-only `SPX Index` cannot stand in. Test: `tests/test_market_data.py`.

Returns are indexed by the date they are realized. The cash return on date t is the bill yield known at the previous session divided by 100 × 252. The excess return is the index return minus the cash return (`src.market_data.prepare_daily_data`).

## Regime signal

Three features from daily excess returns (`src.features`), each using returns up to and including t only:

- the log of the exponentially weighted downside deviation, with a 10-session half-life;
- the Sortino ratio, meaning the EWM mean over the EWM downside deviation, with 20- and 60-session half-lives.

The first 120 sessions (two half-lives of the slowest average) are dropped.

Online regimes come from the official `jumpmodels` package (`src.regimes`). The model has two states and jump penalty λ = 50, which is fixed and not cross-validated. It is refit at the first session on or after 1 January and 1 July, on the 3,000 feature rows before that date. Clipping at 3 standard deviations and standardization are fit on the same window. Labels for the following half-year come from `predict_online` run over the window and those sessions, so each label uses only rows up to its own date. The package orders states by cumulative return in the window, so state 0 is always the bull state. Tests in `tests/test_features_regimes.py` rewrite every return after a cut date and check that no earlier feature or label moves. They also check the half-life convention and the bull/bear identification.

## Timing and splits

`src.market_frame` fixes two rules shared by every strategy:

- **Execution delay of one session.** A signal computed from data up to close t is traded at close t + 1. The jump-model rules and the agent's market observations use the same lag. The agent's own weight and drawdown are current.
- **Chronological splits by realization date.** The train split runs from the first online label to 2014-12-31, validation from 2015 to 2018, and test from 2019-01-01 to the last saved session. The first label falls after 3,000 usable feature rows, so the train split starts in mid-2002 rather than the plan's nominal 2000.

## Accounting

`src.backtest` uses one convention for every strategy and for the environment.

- `weight[t]` is the index weight chosen at close t and held over (t, t+1]. The rest earns the bill rate.
- The weight drifts with relative returns between trades. Turnover is the absolute gap between the target and the drifted weight, as a fraction of portfolio value.
- The cost is 10 bp per unit of turnover, paid at close t. The net return is gross − cost × turnover × (1 + gross). With zero turnover, net return equals the gross return on the existing holdings. A portfolio starting and ending entirely in cash earns the bill return exactly.
- Every backtest starts in cash, so entering the market counts as a trade.
- Sharpe is the annualized mean over the standard deviation of net excess returns. A path with no excess-return variation, such as all cash, has a Sharpe of 0. Turnover is reported as one-way turnover per year.

Tests in `tests/test_backtest_env.py` work drift, turnover and costs out by hand, check that zero exposure earns exactly the bill rate, and check the one-session delay of both rules.

## Baselines

- **Buy and hold.** 100% in the index on every session.
- **JM 0/1.** The paper's rule: 100% in the index after a bull label and 0% after a bear label.
- **Fractional rule.** The trailing 10-session mean of the bull indicator, snapped to the 25% grid. It shows whether the agent learns more than smoothing. It holds cash until ten labels exist, which affects only the first nine train sessions.

## The MDP

`src.env.AllocationEnv`:

- **State.** The three features, standardized with means and standard deviations from training decision dates only, plus the regime label. The full state adds the drifted index weight and the episode drawdown.
- **Action.** An index weight in {0, 25, 50, 75, 100}%.
- **Reward.** In percent per session: 100 × (net return − bill return − κ × max(drawdown after − drawdown before, 0)). The penalty charges each loss by how much it deepens the drawdown, at the moment it happens. A penalty on the drawdown *level* would also charge every session of a recovery, which the agent cannot avoid.
- **Episodes.** 252 sessions from a uniformly random start in the train split, truncated rather than terminated. Evaluation walks a whole split from cash.

Tests check that the Gymnasium checker passes for every state set. Driving the environment with "always 100%" and with "follow the label" reproduces the buy-and-hold and JM 0/1 backtests to 1e-12, through separate date-alignment code. A worked example shows that the drawdown penalty skips recoveries.

## Training and selection

`src.train` uses Stable-Baselines3 DQN with an MLP of [64, 64], learning rate 1e-4, a 50,000-transition buffer, γ = 0.99 and 200,000 steps. Everything else is the library default. Training runs on the CPU with one torch thread per process and a fixed seed per run.

- **Checkpoints.** Every 10,000 steps the greedy policy is scored on the train and validation splits, and the best validation Sharpe checkpoint is kept. Sharpe does not depend on κ, so runs with different penalties compare on one scale.
- **Stage 1.** The full-state agent at κ ∈ {0, 1, 3}. Validation picks the κ with the best median Sharpe across seeds, and the smaller κ on a tie.
- **Stage 2.** The state ablations (features only, label only, features and label) at that κ. The full state comes from stage 1.
- **Isolation.** U.S. training cuts the data at the validation end before computing features and regimes. The selected design is recorded in the study directory's `selection.json`, for example `results/seeds-0/selection.json`.

Training tests check that the same seed reproduces a run exactly and that rewriting returns after validation leaves training unchanged. They also check the κ rule against mean-based and best-seed alternatives. Separate evaluation tests verify the replay of the selected checkpoints. [Training tests](../tests/test_train.py) · [Evaluation tests](../tests/test_evaluate.py)

## Evaluation and reporting

`src.evaluate` requires the frozen selection and trains or selects nothing. It replays each run's checkpoint over all splits and runs the baselines through the same accounting. It stops if a replayed validation Sharpe differs from the value recorded during training. The slide generator reads the frozen evaluation. The final notebook also runs the pipeline and inspects a trained action-value vector. The deck reports the agent as the seed median with the [min, max] range, and its comparison sentences say whether all, none or some seeds beat each baseline.

## Limitations

- There is one market path per country and relatively few regime shifts. The seed range measures optimization noise, not market uncertainty, and a formal inference procedure would need to account for serial dependence and shared market exposures.
- Validation covers 2015 to 2018. Its worst sell-off, in late 2018, is much shallower than 2008 or 2020, so the checkpoint and κ choices rest on a narrow sample of stress.
- Costs are a flat 10 bp with no market impact or borrowing, and weights are long-only on a five-level grid.
- The cash leg uses a 252-session approximation with no weekend accrual.
