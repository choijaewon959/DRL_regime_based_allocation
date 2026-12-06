"""Train both walk-forward DQN designs over several seeds and compare them with JM.

    uv run python -m src.walk_forward_dqn_seeds --seeds 0 1 2 3 4 --workers 8

Each (design, seed) pair trains one network per semiannual refit with
`compare_dqn`, on the notebook's data and jump-model labels. Outputs go to
`results/spxt_walk_forward/dqn/<design>/seed_<k>/`; finished fits are reused.
The summary files next to them report every metric on the design period
(1990–2006), the confirmation period (2007–2023) and the full period, how often
each DQN departs from JM, which regime its return gap comes from, and a block
bootstrap test of the seed-mean Sharpe difference from JM. The jump-model
candidates come from `.cache/walk_forward` when the notebook has been run;
without that cache they are fitted first, which takes much longer.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
import contextlib
from dataclasses import replace
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src import walk_forward as wf
from src.feature_experiments import compare_experiment_delays, run_experiment
from src.international_data import MARKETS, Market, load_market
from src.market_data import PROJECT_ROOT
from src.walk_forward import WalkForwardConfig
from src.walk_forward_dqn import Actions, DqnConfig, compare_dqn, refit_schedule

DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "spxt_walk_forward" / "dqn"
SEEDS = (0, 1, 2, 3, 4)
DESIGNS = {
    "DQN": DqnConfig(),
    "JM-adjusted DQN": DqnConfig(actions=Actions.JM_ADJUSTMENT),
}
PERIODS = {"1990–2006": ("1990", "2006"), "2007–2023": ("2007", "2023"), "1990–2023": ("1990", "2023")}
BENCHMARKS = ["Buy and hold", "JM 0/1"]
METRICS = ["Sharpe", "CAGR", "Volatility", "Max drawdown", "Calmar", "Annual traded notional", "Mean equity weight"]
BLOCK_SESSIONS = 63
BOOTSTRAP_SAMPLES = 2_000


def notebook_inputs():
    """The notebook's 1970–2023 data and its one-day-delay JM result (experiment D)."""
    daily = load_market(MARKETS[Market.US]).loc["1970":"2023"]
    fitted = run_experiment(daily, "D", cache_dir=PROJECT_ROOT / ".cache" / "walk_forward",
                            config=WalkForwardConfig(validation_start="1982-01-01"), test_start="1990-01-01")
    return daily, compare_experiment_delays(daily, fitted, (1,))[1]


def design_folder(output, design):
    return Path(output) / design.lower().replace(" ", "_").replace("-", "_")


def period_slice(backtest, start, end):
    """One period of a continuous backtest, with wealth and drawdown restarted at its first session."""
    part = backtest.loc[start:end].copy()
    part["equity"] = (1 + part.net_return).cumprod()
    part["drawdown"] = part.equity / part.equity.cummax().clip(lower=1.0) - 1
    return part


def metric_table(benchmarks, dqn_runs):
    """Long table: one row per strategy, seed and period. Benchmarks have seed NaN."""
    rows = []
    for period, (start, end) in PERIODS.items():
        for name, bt in benchmarks.items():
            rows.append({"strategy": name, "seed": np.nan, "period": period,
                         **wf.performance(period_slice(bt, start, end))[METRICS]})
        for (design, seed), bt in dqn_runs.items():
            rows.append({"strategy": design, "seed": seed, "period": period,
                         **wf.performance(period_slice(bt, start, end))[METRICS]})
    return pd.DataFrame(rows)


def seed_summary(metrics):
    """Benchmarks as they are; each DQN design as its seed mean with the seed range of Sharpe."""
    grouped = metrics.groupby(["period", "strategy"], sort=False)
    table = grouped[METRICS].mean()
    table["Sharpe min"] = grouped.Sharpe.min()
    table["Sharpe max"] = grouped.Sharpe.max()
    table["Seeds"] = grouped.seed.count()
    return table


def deviation_table(jm, dqn_runs):
    """How often each DQN holds a different weight from JM, and where its return gap comes from.

    The gap is the DQN's net excess return minus JM's, after costs, annualized and
    split by JM's regime on each day; the two parts sum to the whole gap.
    """
    bull = jm.weight.eq(1)
    rows = []
    for (design, seed), bt in dqn_runs.items():
        departs = (bt.weight - jm.weight).abs() > 1e-9
        gap = bt.excess_return - jm.excess_return
        rows.append({
            "strategy": design, "seed": seed,
            "Days away from JM": departs.mean(),
            "Bull days away from JM": departs[bull].mean(),
            "Bear days away from JM": departs[~bull].mean(),
            "Mean weight on bull days": bt.weight[bull].mean(),
            "Mean weight on bear days": bt.weight[~bull].mean(),
            "Return gap vs JM per year": 252 * gap.mean(),
            "from bull days": 252 * gap.where(bull, 0.0).mean(),
            "from bear days": 252 * gap.where(~bull, 0.0).mean(),
        })
    return pd.DataFrame(rows)


def _sharpe(excess, cash):
    """Match performance(): mean excess return divided by net-return volatility."""
    net = excess + cash[:, None]
    return np.sqrt(252) * excess.mean(axis=0) / net.std(axis=0, ddof=1)


def sharpe_gap_test(jm_excess, dqn_excess, cash_return,
                    samples=BOOTSTRAP_SAMPLES, block=BLOCK_SESSIONS, seed=0):
    """Seed-mean Sharpe minus JM's Sharpe, with a two-sided circular block bootstrap p-value.

    Dates are resampled jointly for cash, JM and every seed, which keeps their
    daily co-movement and serial dependence within each block. The denominator
    is net-return volatility, exactly as in the reported performance tables.
    """
    if not jm_excess.index.equals(dqn_excess.index) or not jm_excess.index.equals(cash_return.index):
        raise ValueError("JM, DQN and cash returns must have identical date indices.")
    returns = np.column_stack([jm_excess.to_numpy(), dqn_excess.to_numpy()])
    cash = cash_return.to_numpy()
    observed = _sharpe(returns[:, 1:], cash).mean() - _sharpe(returns[:, :1], cash)[0]
    rng = np.random.default_rng(seed)
    n = len(returns)
    starts = rng.integers(0, n, size=(samples, -(-n // block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(samples, -1)[:, :n]
    draws = np.array([_sharpe(returns[i, 1:], cash[i]).mean()
                      - _sharpe(returns[i, :1], cash[i])[0] for i in index])
    return observed, float(np.mean(np.abs(draws - observed) >= abs(observed)))


def significance_table(jm, dqn_runs):
    rows = []
    for design in dict.fromkeys(design for design, _ in dqn_runs):
        seeds = sorted(seed for name, seed in dqn_runs if name == design)
        for period, (start, end) in PERIODS.items():
            excess = pd.DataFrame({seed: dqn_runs[design, seed].excess_return.loc[start:end] for seed in seeds})
            cash = (jm.net_return - jm.excess_return).loc[start:end]
            gap, p = sharpe_gap_test(jm.excess_return.loc[start:end], excess, cash)
            rows.append({"strategy": design, "period": period, "Sharpe minus JM": gap, "p-value": p})
    return pd.DataFrame(rows)


def _run(args):
    daily, result, output, design, seed = args
    config = DESIGNS[design]
    folder = design_folder(output, design) / f"seed_{seed}"
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        comparison = compare_dqn(daily, result, folder, replace(config, seed=seed))
    return design, seed, comparison["backtests"]


def _progress(output, tasks, total, done, start):
    fits = sum(1 for design, seed in tasks
               for _ in (design_folder(output, design) / f"seed_{seed}" / "models").glob("*/fit.json"))
    elapsed = time.time() - start
    left = f", about {elapsed / fits * (total - fits) / 60:.0f} min left" if 0 < fits < total else ""
    print(f"walk-forward DQN: {fits}/{total} networks, {done}/{len(tasks)} runs finished, "
          f"{elapsed / 60:.0f} min so far{left}", flush=True)


def run_study(seeds=SEEDS, designs=tuple(DESIGNS), output_dir=DEFAULT_OUTPUT, workers=1, inputs=None):
    """Train or reuse every (design, seed) run; return the summary tables, DQN backtests and benchmarks.

    `inputs` is the notebook's (daily, result) pair; by default it is rebuilt from the JM cache.
    """
    seeds, designs = tuple(seeds), tuple(designs)
    if not seeds or len(set(seeds)) != len(seeds) or workers < 1 or not set(designs) <= set(DESIGNS):
        raise ValueError(f"Use distinct seeds, a positive worker count and designs from {list(DESIGNS)}.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    daily, result = inputs or notebook_inputs()
    tasks = [(design, seed) for design in designs for seed in seeds]
    total = len(tasks) * len(refit_schedule(daily, result))
    start, runs, benchmarks = time.time(), {}, None
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        pending = {pool.submit(_run, (daily, result, output, design, seed)) for design, seed in tasks}
        while pending:
            finished, pending = wait(pending, timeout=60)
            for future in finished:
                design, seed, backtests = future.result()
                runs[design, seed] = backtests["DQN"]
                benchmarks = {name: backtests[name] for name in BENCHMARKS}
            _progress(output, tasks, total, len(runs), start)
    runs = dict(sorted(runs.items(), key=lambda item: (designs.index(item[0][0]), item[0][1])))
    jm = benchmarks["JM 0/1"]
    tables = {"metrics": metric_table(benchmarks, runs), "deviation": deviation_table(jm, runs),
              "significance": significance_table(jm, runs)}
    tables["summary"] = seed_summary(tables["metrics"]).reset_index()
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return tables, runs, benchmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    tables, _, _ = run_study(args.seeds, args.designs, args.output_dir, args.workers)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tables["summary"].round(3).to_string(index=False))
        print(tables["deviation"].groupby("strategy").mean(numeric_only=True).drop(columns="seed").round(3).T)
        print(tables["significance"].round(3).to_string(index=False))
    print(f"Saved tables in {args.output_dir}")


if __name__ == "__main__":
    main()
