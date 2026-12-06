# Learning fractional equity exposure with DQN

Can a regime-aware agent improve on simple exposure smoothing after trading costs? This graduate deep reinforcement learning project compares DQN with buy-and-hold, binary jump-model switching and a five-level fractional rule. Each experiment holds one domestic equity index and local cash. U.S. validation selects the reward design. Germany and Japan test whether that design travels to other markets. [Shu, Yu and Mulvey (2024)](https://arxiv.org/html/2402.05272)

## Reproduce the project

Install uv and use Python 3.12. From the project root in PowerShell:

```powershell
uv sync --locked --python 3.12
Copy-Item .env.template .env
uv run --env-file .env python -m src.run_project --seeds 0 --workers 2
```

The command trains and evaluates all three markets and writes a self-contained presentation to `results/seeds-0/report/presentation.html`. Use the arrow keys to present. Set `--seeds 0 1 2 3 4` for the five-seed study. Each seed set gets its own output folder. Matching completed training runs can be reused. The included seed is an example chosen in advance.

**Data mode.** Leave `USE_BBG=false` in `.env` to use the committed parquet snapshots offline. Set it to `true` to refresh them on a Windows machine with a logged-in Bloomberg Terminal. The research stages read parquet in either mode. [Tickers, fields and coverage](data/README.md)

To prepare or check data on its own, use `uv run --env-file .env python -m src.international_data`. Append `--markets us` for just the S&P 500. This command replaces the former U.S.-only `src.prepare_data` and `src.bbg_collector` workflow.

**Notebook.** Open [the final notebook](notebooks/02_results.ipynb), choose the seeds in the first code cell, and run all cells. It runs the same pipeline, shows a trained network's five action values, reconstructs a trade, and connects the resulting allocations to the three-market comparison.

```powershell
uv run --env-file .env jupyter lab notebooks/02_results.ipynb
```

The committed notebook has cleared outputs. To save a local executed copy:

```powershell
uv run --env-file .env jupyter nbconvert --to notebook --execute notebooks/02_results.ipynb --ExecutePreprocessor.timeout=-1 --output-dir results/notebooks
uv run pytest -q
```

## Find a result

The table uses paths relative to a study directory, such as `results/seeds-0/`. Git ignores generated results. To keep a study with changed inputs alongside an earlier run, pass a fresh directory to `--results-root`.

| Path in the study | Contents |
| --- | --- |
| `selection.json` and `runs/` | Frozen U.S. design, per-seed checkpoints and training curves |
| `evaluation/` | U.S. metrics, daily portfolio paths and evaluation figures' source data |
| `international/summary.md` | Held-out results for all three markets |
| `international/de/` and `international/jp/` | Local split coverage, runs, metrics, daily paths, equity curves and allocations |
| `report/presentation.html` | Self-contained ten-minute deck with embedded charts |

## Project documents

For the separate monthly-λ walk-forward analysis, execute `notebooks/regime_allocation.ipynb`. It uses log excess returns with square-root downside measures, reads only `data/bloomberg/spxt_index_daily.parquet`, uses 1970 onward for initial training and 1982–1989 validation, and evaluates 1990–2023. The notebook shows regimes, Treasury allocation and performance for 1-, 5- and 10-day trading delays, with λ selected separately for each delay. Outputs are in `results/spxt_walk_forward/`. [Data details](data/README.md#monthly-λ-walk-forward-notebook)

The same notebook extends binary JM with one retained DQN policy: net excess return after trading costs, using the delayed bull/bear indicator. Its six inputs are the three market features, indicator, previous equity weight and portfolio drawdown; actions are 0%, 25%, 50%, 75% and 100% equity. Fit a fresh policy every January and July on the preceding eight years, starting with 1982–1989. Use seed 42, hidden layers [32,32], 20,000 steps per fit and the final checkpoint. Evaluate 1990–2023 with the same Treasury income, delay and costs as JM, carrying wealth and holdings across refits. This design was retained after exploratory comparisons on the evaluation period. Outputs are in `results/spxt_walk_forward/dqn_net_excess/`. A transition-only extension enforces JM on stable days and gives DQN control only when the absolute official JM DP cost difference falls below its past eight-year 20th-percentile cutoff. The cutoff is frozen between refits, and a binary eligibility flag supplements the original state. The policy is retrained with this gate and the same net-excess reward, including all sessions and handoff costs. Its comparison is saved in `results/spxt_walk_forward/dqn_transitions/`.

- [Experiment protocol](docs/METHODOLOGY.md) covers signal timing, the three markets' train/validation/test periods, baselines and selection rules. The reported experiment uses a fixed DQN holdout starting in 2019.
- [MDP and DQN](docs/MDP.md) derives turnover, portfolio returns, reward and the Bellman target, including a worked trade.
- [Bloomberg data dictionary](data/README.md) records the dividend- and split-adjusted inputs, source fields, dates and parquet schema.
- [Project plan](docs/PLAN.md) gives the research objective, experiment sequence and presentation outline.
- [Seed check](docs/SEED_CHECK.md) reruns both DQN studies with several training seeds and shows how far the results move.
