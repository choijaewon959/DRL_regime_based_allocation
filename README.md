# Regime-Based Allocation with Deep Reinforcement Learning

A five-day mini project extending [Shu et al. (2024)](https://arxiv.org/html/2402.05272) from binary regime-based allocation to fractional risky-asset exposure using DQN.

## Project structure

- `data/`: downloaded public data and processed datasets.
- `notebooks/`: exploratory analysis and experiment walkthroughs.
- `src/`: reusable code for data preparation, regime detection, the DRL environment, training and evaluation.
- `docs/PLAN.md`: project plan and experiment design.
- `AGENTS.md`: project scope and implementation guidelines.

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/). From the project root:

```bash
uv sync
uv run pytest
```

`uv sync` creates `.venv` from `uv.lock` (Python 3.12). `blpapi` is downloaded from Bloomberg's package index, which `pyproject.toml` already configures.

## Planned experiment

Use a Bloomberg S&P 500 total-return index and 3-month Treasury bill yields (SPY and FRED as a public fallback). Detect two regimes with the official `jumpmodels` package and train a Gymnasium/Stable-Baselines3 DQN agent to choose 0%, 25%, 50%, 75% or 100% risky-asset exposure.

Compare against buy-and-hold, binary jump-model allocation and a simple fractional rule using chronological splits, past-only preprocessing and next-period returns. Report cumulative returns, Sharpe ratio, maximum drawdown and turnover, with equity and allocation plots.

## Collect data

### Bloomberg (primary), run once on the Windows machine with the Terminal

1. Install uv in PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.
2. Clone the repository, check out this branch and run `uv sync` in the project root.
3. Open the Bloomberg Terminal and log in. Leave it running.
4. On the Terminal, confirm that `SPXT Index` and `USGG3M Index` load and note how far back their daily history goes.
5. Pull the data:

   ```powershell
   uv run python -m src.bbg_collector --ticker "SPXT Index" --yield-ticker "USGG3M Index" --start 1970-01-01
   ```

   The command prints the row count and the first and last dates. It writes `data/bloomberg/spxt_index_daily.parquet` and `spxt_index_metadata.json`.
6. Copy the `data/bloomberg/` folder to the same location on any machine that will run the experiments. The folder is git-ignored because the data is licensed, so it does not travel with `git push`.

The index must be a total-return index, because its level is used directly as the adjusted price. Change `--ticker` for other markets (the output filename follows the ticker). After the pull, no step needs the Terminal: code reads the parquet with `src.bbg_collector.load_daily`.

### Public fallback (SPY and FRED)

```bash
uv run python src/data_collector.py --ticker SPY --start 1993-01-29
```

Add `--end YYYY-MM-DD` for a fixed, exclusive end date. Source downloads are saved under `data/raw/`; aligned daily returns and metadata are saved under `data/processed/`. See `data/README.md` for column definitions and return timing, which the Bloomberg parquet shares.

## Plan

`docs/PLAN.md` holds the feasibility verdict, the MDP design, the DRL experiment list and the build steps. Regime detection and DRL training are not built yet.
