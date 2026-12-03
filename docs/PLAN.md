# Experiment and presentation plan

## Research objective

Evaluate whether a learned fractional allocation improves the risk–return trade-off after costs relative to a binary regime rule and a simple smoothing rule. A negative finding is informative if the experiment can distinguish weak timing from lower equity exposure, high turnover or unstable learning.

The five-day design uses one environment, five discrete actions and a single tuned reward coefficient. A U.S. development study plus two domestic-market replications is feasible on CPU with overlapping training episodes. Available historical paths and the scarcity of independent crises limit the conclusions. The project compares realized strategies conditional on the supplied data.

## Build and evaluation stages

| Stage | Implementation and acceptance criterion |
| --- | --- |
| Data | Two-mode Bloomberg preparation. Each market pairs a domestic gross total-return index with a local three-month government yield. A live refresh must reproduce the saved-parquet inputs for the same dates. |
| Signals | Compute causal downside and Sortino features. Fit the official two-state jump model on rolling 3,000-session windows with semiannual refits and fixed penalty 50. Perturbing future returns must preserve earlier signals. |
| Control | Use five equity weights and a cash balance. Reconcile the environment and backtest against explicit trades, including drift, initial entry costs and drawdown. |
| U.S. training | Compare three penalty coefficients across the requested seeds. Select by median validation Sharpe. Compare features, regime label, both market inputs and full portfolio state with the selected coefficient. |
| External comparison | Refit separate DQNs in Germany and Japan using the U.S.-selected design and domestic training data. Keep the same action set, costs and held-out calendar period. |
| Reporting | Generate metrics, equity and allocation paths, learning curves, regime-conditioned policy plots, a runnable notebook and a 10-minute slide deck. Keep model outputs local. |

## Ten-minute talk

Spend the first minute introducing the paper and the fractional smoothing benchmark. Spend three minutes on decision timing, portfolio state, reward shaping and the DQN update. Use four minutes for the validation protocol, learning curves and U.S. ablations. Use the last two minutes for cross-market evidence, its limitations, and one potential improvement justified by the results.

The baseline comparisons and reward/state ablations are the empirical core. A possible follow-up is a longer U.S. walk-forward study that refits agents at successive historical cutoffs. The current study evaluates frozen DQNs over one holdout. [Formal model](MDP.md) · [Three-market experiment protocol and dates](METHODOLOGY.md#chronological-splits)
