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

**Data mode.** Leave `USE_BBG=false` in `.env` to run offline from the three committed parquet snapshots. Set it to `true` to refresh them on a Windows machine with a logged-in Bloomberg Terminal. Training and evaluation always read parquet. The snapshots include dividend reinvestment and constituent split adjustments. Germany uses the quoted mid yield on its three-month bill. [Tickers, fields and coverage](data/README.md)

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

Model checkpoints, performance tables, generated figures, executed notebooks and rendered slides belong under `results/`, which Git ignores. Read the [MDP and DQN derivation](docs/MDP.md) for the state, reward, Bellman target and worked accounting example. The [methodology](docs/METHODOLOGY.md) and [international study notes](docs/international.md) document split boundaries, selection rules and interpretation.
