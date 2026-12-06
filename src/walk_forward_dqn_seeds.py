"""Rerun the notebook's walk-forward DQN with several training seeds.

    uv run python -m src.walk_forward_dqn_seeds --seeds 42 0 1 2 3 4 5 --workers 4

Only the DQN training seed changes. The data, features, jump-model labels, costs
and `compare_dqn` are the notebook's own, so seed 42 gives the notebook's DQN row.
Each seed trains one network per semiannual refit. Outputs go to
`results/spxt_walk_forward/dqn_seeds/seed_<k>/`, with `summary.csv` next to them.
Finished seeds are reused. The jump-model candidates come from `.cache/walk_forward`
when the notebook has been run; without that cache they are fitted first, which
takes much longer than the DQN training.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
import contextlib
from multiprocessing import get_context
import os
from pathlib import Path
import time

import pandas as pd

from src.feature_experiments import compare_experiment_delays, run_experiment
from src.international_data import MARKETS, Market, load_market
from src.market_data import PROJECT_ROOT
from src.walk_forward import WalkForwardConfig
from src.walk_forward_dqn import DqnConfig, compare_dqn, refit_schedule

DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "spxt_walk_forward" / "dqn_seeds"
SEEDS = (42, 0, 1, 2, 3, 4, 5)
BENCHMARKS = ["Buy and hold", "JM 0/1"]
METRICS = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Annual traded notional", "Mean equity weight"]


def notebook_inputs():
    """The notebook's 1970–2023 data and its one-day-delay JM result (experiment D)."""
    daily = load_market(MARKETS[Market.US]).loc["1970":"2023"]
    fitted = run_experiment(daily, "D", cache_dir=PROJECT_ROOT / ".cache" / "walk_forward",
                            config=WalkForwardConfig(validation_start="1982-01-01"), test_start="1990-01-01")
    return daily, compare_experiment_delays(daily, fitted, (1,))[1]


def summarize(backtests, metrics):
    """Headline metrics plus return before costs, costs, and the weight held in each JM regime."""
    bull = backtests["JM 0/1"].weight.eq(1)
    rows = {}
    for name, bt in backtests.items():
        rows[name] = {**metrics.loc[name, METRICS],
                      "Excess return before costs per year": 252 * (bt.excess_return + bt.cost).mean(),
                      "Trading cost per year": 252 * bt.cost.mean(),
                      "Mean weight on JM bull days": bt.weight[bull].mean(),
                      "Mean weight on JM bear days": bt.weight[~bull].mean()}
    return pd.DataFrame(rows).T


def seed_table(per_seed):
    """The two benchmarks, one DQN row per seed, and the mean over seeds."""
    seeds = sorted(per_seed)
    dqn = pd.DataFrame({f"DQN seed {seed}": per_seed[seed].loc["DQN"] for seed in seeds}).T
    mean = dqn.mean().to_frame(f"DQN mean of {len(seeds)} seeds").T
    # The benchmarks do not depend on the DQN seed.
    return pd.concat([per_seed[seeds[0]].loc[BENCHMARKS], dqn, mean]).rename_axis("strategy")


def _run_seed(args):
    daily, result, output, seed = args
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        comparison = compare_dqn(daily, result, Path(output) / f"seed_{seed}", DqnConfig(seed=seed))
    return seed, summarize(comparison["backtests"], comparison["metrics"])


def _progress(output, seeds, total, done, start):
    fits = sum(1 for seed in seeds for _ in (output / f"seed_{seed}" / "models").glob("*/fit.json"))
    filled = round(24 * fits / total)
    elapsed = time.time() - start
    left = f"about {elapsed / fits * (total - fits) / 60:.0f} min left" if 0 < fits < total else ""
    print(f"walk-forward DQN seeds {'█' * filled}{'░' * (24 - filled)} {fits}/{total} networks, "
          f"{done}/{len(seeds)} seeds finished, {elapsed / 60:.0f} min so far {left}", flush=True)


def run_seeds(seeds=SEEDS, output_dir=DEFAULT_OUTPUT, workers=1):
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or workers < 1:
        raise ValueError("Use distinct seeds and a positive worker count.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    daily, result = notebook_inputs()
    total = len(seeds) * len(refit_schedule(daily, result))
    start, per_seed = time.time(), {}
    with ProcessPoolExecutor(min(workers, len(seeds)), mp_context=get_context("spawn")) as pool:
        pending = {pool.submit(_run_seed, (daily, result, output, seed)) for seed in seeds}
        while pending:
            finished, pending = wait(pending, timeout=30)
            per_seed.update(future.result() for future in finished)
            _progress(output, seeds, total, len(per_seed), start)
    table = seed_table(per_seed)
    table.to_csv(output / "summary.csv")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    table = run_seeds(args.seeds, args.output_dir, args.workers)
    print(table[["Sharpe", "CAGR", "Max drawdown", "Annual traded notional",
                 "Excess return before costs per year"]].round(4).to_string())
    print(f"Saved {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
