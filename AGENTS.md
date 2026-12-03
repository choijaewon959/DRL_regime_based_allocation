# AGENTS.md

## Objective
Extend [Shu et al. (2024)](https://arxiv.org/html/2402.05272) by replacing binary regime-based allocation with fractional allocation using deep reinforcement learning. This is a five-day mini project for a 10-minute presentation.

## Data and regime detection
- Use `data/raw/spy_500_index.csv` for equity returns: `DlyTotRet` is a decimal daily total return, used directly with `DlyCalDt`. Do not apply `pct_change` to it or download substitute equity returns. Keep the original file unchanged and record its provenance. Use FRED `DTB3` consistently for daily US 3-month Treasury bill rates covering 1970 onward. Record its discount-basis quote and the yield-based return approximation; DGS3MO cannot cover the initial training period.
- Approximate daily cash returns using lagged yields divided by (100 × 252). Calculate excess returns.
- Standardize all three features without outlier clipping. Fit the scaler only on each 3,000-session training window and freeze it until the next refit. Keep source returns unchanged.
- Use three EWM features with `adjust=True`: `DD_h = sqrt(EWM_h(min(excess, 0)^2))`; `downside_10 = DD_10` and `sortino_h = EWM_h(excess) / DD_h` for half-lives 20 and 60. Use ordinary square-root downside deviation without a log transform. Drop undefined rows without adding an epsilon.
- Follow the downside/Sortino formulas in the author's [feature example](https://raw.githubusercontent.com/Yizhan-Oliver-Shu/jump-models/master/examples/nasdaq/feature.py), retaining the paper's three-feature subset rather than the example's nine columns.
- Use the official [`jumpmodels`](https://github.com/Yizhan-Oliver-Shu/jump-models) package with two regimes and online inference. Do not reimplement the estimator.
- Current penalty experiment: pass `jump_penalty=lambda / 2`, retaining the nominal grid `[0, 5, 15, 35, 70, 150]`, seed 42 and ten initializations. Record nominal λ and actual model penalty separately; do not describe this experimental scaling as a verified paper convention.
- **Risk-on** means bull (model label 0; hold SPY); **risk-off** means bear (model label 1; hold US 3-month Treasuries). Shade only risk-off periods red in regime plots; leave risk-on periods unshaded.

## DRL
- Use Gymnasium and Stable-Baselines3 DQN.
- State: three original features, regime label, current risky-asset weight and portfolio drawdown.
- Actions: 0%, 25%, 50%, 75%, 100% risky-asset exposure; remaining capital earns cash returns.
- Reward: portfolio excess return minus transaction costs (10 bps per unit of turnover) and a configurable drawdown penalty.

## Evaluation
- Compare against buy-and-hold, original binary JM allocation and a simple fractional rule.
- Use chronological train/validation/test splits, past-only preprocessing and next-period returns. Avoid look-ahead bias.
- Follow the paper's chronology: training history starts in **1970** (not 1907), initial online validation covers **1982–1989**, and walk-forward out-of-sample testing covers **1990–2023 (34 years)**. Use 3,000-session rolling training/inference and semiannual refits. Reselect λ every month using the latest eight calendar years of past online results, beginning with 1982–1989; do not freeze validation or λ after 1990. Follow the paper’s execution convention: delays 1, 5 and 10 use signal/λ shifts of 2, 6 and 11 sessions in both validation and testing. A close-t signal executes at close t+d and first earns t+d+1. Use the predeclared replication λ grid `[0, 5, 15, 35, 70, 150]`; the paper’s exact CV grid is unpublished. Keep the grid fixed and select λ using past validation only.
- Exclude initial portfolio establishment from costs and turnover. Charge 10 bp per unit of subsequent equity weight change, consistently in validation and testing.
- Report CAGR, annualized volatility, Sharpe ratio, maximum drawdown and Calmar. Plot equity curves and allocations. Plot cumulative sums of daily excess returns with red shading on executed Treasury holding dates. Keep the full-period excess-return and Treasury allocation plots; omit the regime-at-close, executed equity allocation and selected penalty panels, and the GFC detail figure.

## Project structure
- `data/raw/`: unchanged supplied `spy_500_index.csv`, raw FRED `dtb3.csv` and `treasury_source.json`.
- `data/treasury/daily.csv` and `sources.json`: processed daily equity returns, Treasury yields, lagged yields, Treasury return approximations and excess returns, with provenance. Keep only the current outputs in `data/results/`; remove unused data and superseded experiments rather than retaining archives.
- `src/data_collector.py`: collect Treasury quotes only; no equity download dependency.
- `src/preprocessor.py`: align the two local raw sources and write the processed dataset; no downloads.
- `notebooks/regime_allocation.ipynb`: keep all project analysis in this single notebook, with minimal data retrieval cells calling `src/`.
- `src/`: reusable code for data preparation, regime detection, the DRL environment, training and evaluation.

## Implementation
Keep code simple, reproducible and modular. Use the user-supplied index file and public Treasury data, fixed random seeds and minimal hyperparameter tuning. Prioritize a working end-to-end experiment over complexity. No proprietary employer data or code.
