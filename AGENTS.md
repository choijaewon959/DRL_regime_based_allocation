# Project instructions

Extend Shu, Yu and Mulvey's binary jump-model allocation strategy with a fractional DQN policy for a graduate final project and a ten-minute presentation. Keep the U.S. walk-forward study (1990–2023) reproducible. [Experiment plan](docs/PLAN.md)

- Use uv with the committed `pyproject.toml` and `uv.lock`. The README owns the setup, execution and notebook commands. [Run the project](README.md)
- Prepare the S&P 500, DAX and Nikkei 225 inputs through `src.international_data`. Research stages read the saved parquet. The three named Bloomberg snapshots and their provenance sidecars are authorized for local Git commits. Other licensed extracts stay local. Publishing requires separate authorization. Exclude proprietary employer data and code. [Data contract](data/README.md)
- Use the official `jumpmodels` estimator, Gymnasium and Stable-Baselines3 DQN. Keep chronological splits, causal preprocessing, a delayed trading signal, and design choices made on 1990–2006 only. Check all policies with the same cost and cash accounting. [Experiment protocol](docs/METHODOLOGY.md) · [MDP and reward](docs/MDP.md)
- Use fixed seeds. Keep the final notebook cleared in Git and put checkpoints, metrics, figures, executed notebooks and rendered slides under `results/`. [Final notebook](notebooks/regime_allocation.ipynb)
