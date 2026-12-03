# AGENTS.md

## Objective
Extend [Shu et al. (2024)](https://arxiv.org/html/2402.05272) by replacing binary regime-based allocation with fractional allocation using deep reinforcement learning. This is a five-day mini project for a 10-minute presentation.

## Data and regime detection
- Primary data: a daily S&P 500 total-return index (`SPXT Index`) and the 3-month Treasury bill yield (`USGG3M Index`) from Bloomberg, pulled once with `src/bbg_collector.py` on the Windows machine that has the Terminal and saved to `data/bloomberg/*.parquet`. All later steps read the parquet through `load_daily`; never call Bloomberg from them.
- Bloomberg data is licensed. `data/bloomberg/` is git-ignored; never commit or publish its contents.
- Fallback when the parquet is absent: adjusted SPY prices (`yfinance`) and `DGS3MO` (FRED) via `src/data_collector.py`. Its history starts in 1993, shorter than the paper's.
- Approximate daily cash returns using lagged yields divided by (100 × 252). Calculate excess returns.
- Reproduce the paper's three EWM features: downside deviation (10-day half-life) and Sortino ratios (20- and 60-day half-lives).
- Use the official [`jumpmodels`](https://github.com/Yizhan-Oliver-Shu/jump-models) package with two regimes and online inference. Do not reimplement the estimator.

## DRL
- Use Gymnasium and Stable-Baselines3 DQN.
- State: three original features, regime label, current risky-asset weight and portfolio drawdown.
- Actions: 0%, 25%, 50%, 75%, 100% risky-asset exposure; remaining capital earns cash returns.
- Reward: portfolio excess return minus transaction costs (10 bps per unit of turnover) and a configurable drawdown penalty.

## Evaluation
- Compare against buy-and-hold, original binary JM allocation and a simple fractional rule.
- Use chronological train/validation/test splits, past-only preprocessing and next-period returns. Avoid look-ahead bias.
- Report cumulative returns, Sharpe ratio, maximum drawdown and turnover. Plot equity curves and allocations.

## Project structure
- `data/`: downloaded and processed datasets (`data/bloomberg/` is local only).
- `docs/PLAN.md`: feasibility verdict, MDP design, experiment list and build steps.
- `notebooks/`: exploratory analysis and experiment walkthroughs.
- `src/`: reusable code for data preparation, regime detection, the DRL environment, training and evaluation.

## Implementation
Manage the environment with uv (`uv sync`, `uv run`); `pyproject.toml` and `uv.lock` are the source of truth. Keep code simple, reproducible and modular. Use fixed random seeds and minimal hyperparameter tuning. Prioritize a working end-to-end experiment over complexity. No proprietary employer data or code.
