# Regime-Based Allocation with Deep Reinforcement Learning

A five-day mini project extending [Shu et al. (2024)](https://arxiv.org/html/2402.05272) from binary regime-based allocation to fractional risky-asset exposure using DQN.

## Project structure

- `data/`: downloaded public data and processed datasets.
- `notebooks/`: exploratory analysis and experiment walkthroughs.
- `src/`: reusable code for data preparation, regime detection, the DRL environment, training and evaluation.
- `AGENTS.md`: project scope and implementation guidelines.

## Setup

Use Python 3.10 or newer. Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Planned experiment

Use adjusted SPY prices from Yahoo Finance and 3-month Treasury yields from FRED. Detect two regimes with the official `jumpmodels` package and train a Gymnasium/Stable-Baselines3 DQN agent to choose 0%, 25%, 50%, 75% or 100% risky-asset exposure.

Compare against buy-and-hold, binary jump-model allocation and a simple fractional rule using chronological splits, past-only preprocessing and next-period returns. Report cumulative returns, Sharpe ratio, maximum drawdown and turnover, with equity and allocation plots.

## Collect data

```bash
python src/data_collector.py --ticker SPY --start 1993-01-29
```

Add `--end YYYY-MM-DD` for a fixed, exclusive end date. Source downloads are saved
under `data/raw/`; aligned daily returns and collection metadata are saved under
`data/processed/`. See `data/README.md` for column definitions and return timing.

Open `notebooks/01_data_collection.ipynb` to collect, inspect and plot the data.
Regime detection and DRL training will be added later.
