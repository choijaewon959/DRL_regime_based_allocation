# Fractional allocation with jump-model regimes

This project tests whether a DQN can improve on binary regime switching and simple exposure smoothing after turnover costs. It extends [Shu, Yu and Mulvey (2024)](https://arxiv.org/html/2402.05272) and runs separate local-currency experiments on the S&P 500, DAX and Nikkei 225. Each market has a Bloomberg total-return index and a domestic three-month bill yield.

## Set up

From the project root with Python 3.12 and uv installed, run in PowerShell:

```powershell
uv sync --locked
Copy-Item .env.template .env
uv run --env-file .env python -m src.international_data
uv run pytest
```

`USE_BBG=false` reads the three committed parquet snapshots offline. To refresh the files on a Windows machine with a logged-in Bloomberg Terminal, set `USE_BBG=true` in `.env` and rerun data preparation. An environment variable set in the shell overrides the file. The snapshots end on December 2, 2026. The returns and cash accrual convention are specified in [the data dictionary](data/README.md). `RESULTS_DIR` (default `results/`) moves all outputs.

## Experiment

The agent chooses equity exposure in increments of 25%. It earns the local bill return on cash and pays ten basis points per unit of one-way turnover. The benchmarks are buy-and-hold, the online jump model's binary rule, and a trailing average of its bull signals rounded to the same five exposures. Validation data determine the drawdown penalty and best checkpoint. The held-out comparison uses frozen choices. [The methodology](docs/METHODOLOGY.md) records every timing, accounting and modelling decision and the test that checks it.

## Run the study

Choose a seed. One command runs all three markets, evaluates them and builds the slides:

```powershell
uv run --env-file .env python -m src.run_project --seeds 0
```

It writes to `results/seeds-0/`, and the slides are `results/seeds-0/report/presentation.html`. Arrow keys move between slides. The same seed on the same data and package versions reproduces every number.

The same study, stage by stage, into `results/`:

```powershell
uv run --env-file .env python -m src.train --seeds 0
uv run --env-file .env python -m src.evaluate
uv run --env-file .env python -m src.international --seeds 0
uv run --env-file .env python -m src.report --extra-metrics results/international/de/metrics.csv results/international/jp/metrics.csv
uv run --env-file .env jupyter nbconvert --to notebook --execute notebooks/02_results.ipynb --output-dir results/notebooks
```

1. `src.train` runs six U.S. trainings per seed. It trains three drawdown penalties, freezes the one with the best validation Sharpe in `results/selection.json`, then trains three state ablations at that penalty. Finished runs are kept, so an interrupted command resumes.
2. `src.evaluate` reads the held-out test years for the first time. It trains and selects nothing, and it stops if a replayed agent disagrees with its training record.
3. `src.international` reruns the frozen U.S. design on the DAX and Nikkei 225 with their own dates. See [the international notes](docs/international.md).
4. `src.report` writes the 10-minute slide deck. Without `--extra-metrics` it shows the U.S. only.
5. The notebook shows the U.S. tables and figures with more diagnostics. To run it on a `src.run_project` study, first set `$env:RESULTS_DIR = "results/seeds-0"`.

Reporting reads saved outputs, so `src.report` and the notebook rerun without retraining. The research design repeats the study across seeds 0 through 4 to measure training variability: `uv run --env-file .env python -m src.run_project --seeds 0 1 2 3 4 --workers 6`. The U.S. part is 30 trainings, one CPU core each.

## Outputs stay local

Models, metrics, figures, executed notebooks and slides go to `results/`, which Git ignores. They come from licensed data and from the seeds you chose. The repository holds only code, tests, the cleared notebook and the slide generator.
