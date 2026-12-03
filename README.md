# Fractional allocation with jump-model regimes

This project tests whether a DQN can improve on binary regime switching and simple exposure smoothing after turnover costs. It runs separate local-currency experiments on the S&P 500, DAX and Nikkei 225. Each market has a Bloomberg total-return index and a domestic three-month bill yield.

## Run locally

From the project root with Python 3.12 and uv installed, run in PowerShell:

```powershell
uv sync --locked
Copy-Item .env.template .env
uv run --env-file .env python -m src.international_data
uv run pytest
```

`USE_BBG=false` reads the three committed parquet snapshots offline. To refresh the files on a Windows machine with a logged-in Bloomberg Terminal, set `USE_BBG=true` in `.env` and rerun data preparation. An environment variable set in the shell overrides the file. The snapshots end on December 2, 2026. The returns and cash accrual convention are specified in [the data dictionary](data/README.md).

## Experiment

The agent chooses equity exposure in increments of 25%. It earns the local bill return on cash and pays ten basis points per unit of one-way turnover. The benchmarks are buy-and-hold, the online jump model's binary rule, and a trailing average of its bull signals rounded to the same five exposures. Validation data determine the drawdown penalty and best checkpoint. The held-out comparison uses frozen choices.

Model outputs are generated locally under `results/`. Use a fixed integer seed to reproduce a run. The default research design repeats the comparison across seeds 0 through 4 to measure training variability.
