# Three-market experiment protocol

The experiment asks whether a DQN can size equity exposure more effectively than a binary regime rule or a simple fractional rule after costs. Each country contributes a separate portfolio in its domestic equity index and cash. The U.S. validation period determines the reward design. German and Japanese agents learn their own policies under that design.

## Signals and execution

Each market uses a gross total-return index and a local three-month government yield. The inputs, adjustment conventions, cash accrual and missing-yield treatment are documented with the data. [Bloomberg data dictionary](../data/README.md)

From daily excess returns, compute the logarithm of exponentially weighted downside deviation with a 10-session half-life and exponentially weighted Sortino ratios with 20- and 60-session half-lives. Downside deviation includes each positive return as a zero contribution to squared downside. Discard the first 120 sessions.

On the first trading session on or after January 1 and July 1, fit the official two-state jump model on the preceding 3,000 feature rows. Estimate clipping bounds (three standard deviations) and the feature standardization on that window. The state with higher cumulative training return receives the bull label. Between refits, infer the current state online. The paper reselected its jump penalty monthly on eight years of past validation returns. This project fixes the jump penalty at 50 across all three markets. [Original study, penalty selection](https://arxiv.org/html/2402.05272#S3.SS4.SSS3) · [Signal implementation](../src/regimes.py) · [Causality tests](../tests/test_features_regimes.py)

A signal observed at Monday's close can first be traded at Tuesday's close and first earn Wednesday's close-to-close return, assuming three consecutive trading days. The DQN sees the same delayed market information as the rules, together with its current drifted holdings and drawdown. Each evaluation split starts in cash and pays for its first equity purchase. [Accounting equations and example](MDP.md#one-transition-from-observation-to-reward) · [Environment and backtest checks](../tests/test_backtest_env.py)

## Chronological splits

Split membership follows the date a return is realized. The holdout starts after U.S. model selection ends in December 2018. All countries share the same test calendar period and follow their own trading calendars. The table gives coverage for the committed snapshots.

| Market | First online regime | DQN training | Checkpoint validation | Held-out returns |
| --- | --- | --- | --- | --- |
| S&P 500 | Jul 2002 | Jul 2002–Dec 2014 | Jan 2015–Dec 2018 | Jan 2019–Dec 2, 2026 |
| DAX | Jul 2015 | Jul 2015–Dec 2016 | Jan 2017–Dec 2018 | Jan 2019–Dec 2, 2026 |
| Nikkei 225 | Jan 2015 | Jan 2015–Dec 2016 | Jan 2017–Dec 2018 | Jan 2019–Dec 2, 2026 |

The shorter foreign histories leave 382 German and 487 Japanese training decisions, compared with 3,147 in the United States. Germany and Japan therefore use a later training cutoff and two years of validation. Their 252-session training episodes overlap heavily. A longer U.S. experiment could refit agents at successive historical cutoffs and join their subsequent test periods. The implemented experiment keeps each selected DQN frozen throughout the holdout while the jump model continues its scheduled refits. [U.S. splits and signal timing](../src/market_frame.py) · [International splits and coverage](../src/international.py)

## Strategies and selection

| Strategy | Target equity exposure |
| --- | --- |
| Buy-and-hold | Invest fully in the equity index at entry. |
| Binary jump-model rule | Hold 100% equity on a bull label and cash on a bear label. |
| Fractional rule | Average the last ten bull indicators and round to the nearest 25% exposure. Hold cash until ten labels are available. |
| DQN | Take the highest-valued action on the same five-level grid. The full state includes market features, regime, drifted equity weight and drawdown. |

All four use the same cash return, drift and 10 basis point one-way cost per unit of turnover. The DQN reward includes net excess return and a penalty for deepening drawdown. The training coefficient κ controls that penalty. The jump penalty λ controls how readily the estimated market regime changes. [MDP, reward and DQN update](MDP.md)

1. **U.S. reward selection.** Train full-state DQNs at κ = 0, 1 and 3 for each requested seed. Score greedy policies every 10,000 steps and retain the checkpoint with the highest validation Sharpe for each run. Select κ by median validation Sharpe across seeds, taking the smaller κ on a tie.
2. **U.S. state ablations.** At the selected κ, train three additional policies using features alone, the label alone, and features plus the label. Compare these with the full state to measure the contribution of market signals and portfolio information. Freeze the design and checkpoint choices before holdout evaluation.
3. **Germany and Japan.** Transfer the U.S. full-state design, selected κ, network, action grid, cost, training budget and checkpoint rule. Fit the jump model, DQN feature scaler and agent separately on each market's history. Each seed's foreign validation score selects its local checkpoint.
4. **Evaluation.** Replay the selected checkpoints and verify that their validation Sharpe matches the score recorded during training. Score the three rules and each greedy policy on the same sessions within a market. The standard U.S. study has six training runs per seed, with one additional run per seed in each foreign market. [Training tests](../tests/test_train.py) · [Evaluation tests](../tests/test_evaluate.py) · [International tests](../tests/test_international.py)

## Reading the results

Report cumulative and annualized net return, annualized volatility, net excess Sharpe, maximum drawdown, annual one-way turnover and mean equity exposure. Sharpe uses the sample standard deviation of daily net excess returns and a 252-session year. A constant excess-return path receives Sharpe zero by convention. Drawdown is the positive peak-to-trough loss. A turnover of 1.0 means trades totaling one portfolio value per year. [Metric definitions](../src/backtest.py)

Compare a DQN with the binary and fractional rules to assess learned sizing, and with buy-and-hold to assess the entire timing strategy. Read drawdown alongside exposure and turnover. Holding less equity can reduce losses while giving up gains. The flat trading cost omits market impact and variation in spreads. Local bill yields can be negative, and cash accrual uses a trading-session approximation.

For multiple seeds, the tables report the median and range separately for each metric. The median Sharpe and median drawdown can come from different policies. Seed dispersion measures optimization variability on one market history. Estimating uncertainty about the performance difference would also require accounting for serial dependence and common shocks across markets. [Reproduction commands and output locations](../README.md)
