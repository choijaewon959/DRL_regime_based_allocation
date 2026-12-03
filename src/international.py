"""Repeat the U.S.-frozen DQN design on the DAX and the Nikkei 225.

    uv run python -m src.train --seeds 0          # U.S.: validation freezes the design
    uv run python -m src.evaluate                 # U.S. holdout
    uv run python -m src.international --seeds 0  # Germany and Japan with that design
    uv run python -m src.report --extra-metrics results/international/de/metrics.csv results/international/jp/metrics.csv

`src.run_project --seeds 0` runs the same sequence in one command.

`src.train` writes the U.S. choice of state, drawdown penalty and training length
to `RESULTS_DIR/selection.json`. Each foreign market then gets its own features,
online jump-model labels, training-span scaler and agents, trained on its own
local-currency returns and bill rate with the U.S. validation-checkpoint rule.
Nothing is tuned on foreign data. Without `--seeds`, the seeds recorded in the
selection are used, so a five-seed U.S. study is repeated with the same five seeds.

Labels need 3,000 feature rows, so with Bloomberg history from 2002 they start in
2015 in both foreign markets. A foreign agent therefore trains on the labelled
sessions through 2016, keeps its best 2017-2018 checkpoint, and is tested on the
U.S. test dates, from 2019 on.

Evaluation follows `src.evaluate`: the same baselines and accounting, and a replay
of every checkpoint's validation Sharpe that must equal the one training recorded.
Outputs go under RESULTS_DIR/international (git-ignored, never committed):

    summary.md                  test comparison by market, DQN as median [min, max]
    <market>/metrics.csv        every split, strategy and seed: the `src.evaluate`
                                columns plus `market`, for `src.report --extra-metrics`
    <market>/coverage.csv       decision dates and bear-label share per split
    <market>/paths.parquet      daily weight, return and wealth of every strategy
    <market>/equity_test.png    test wealth, every seed and the seed median
    <market>/allocations_test.png
    <market>/runs/...           training runs: curve, best checkpoint, summary
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import DQN

from src import plots
from src.env import FeatureScaler, market_path, rollout
from src.evaluate import (
    BASELINES,
    EVALUATION_DIR,
    REPLAY_TOLERANCE,
    EvaluationError,
    load_selection,
    record,
)
from src.international_data import MARKETS, Market, load_market
from src.market_frame import (
    TEST,
    Split,
    build_market_frame,
    decision_dates,
    signals_at_decision,
)
from src.regimes import Regime
from src.report import summary_table
from src.settings import Settings
from src.train import (
    EPISODE_SESSIONS,
    MODEL_FILE,
    SUMMARY_FILE,
    ExperimentConfig,
    experiment_table,
    run_dir,
    run_experiment,
    single_thread_worker,
)

logger = logging.getLogger(__name__)

INTERNATIONAL_DIR = "international"
FOREIGN_MARKETS = (Market.DE, Market.JP)
# Foreign labels start in 2015, so the U.S. train end (2014) would leave nothing to
# train on. Train runs to the end of 2016 and validation keeps two years, so the test
# span starts on the U.S. date in every market.
FOREIGN_TRAIN = Split("train", datetime(2000, 1, 1), datetime(2016, 12, 31))
FOREIGN_VALIDATION = Split("validation", datetime(2017, 1, 1), datetime(2018, 12, 31))
FOREIGN_SPLITS = (FOREIGN_TRAIN, FOREIGN_VALIDATION, TEST)
FIGURE_DPI = 150
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)  # the src.train default: one CPU core per training


class StudyError(RuntimeError):
    """A split layout cannot hold one training episode."""


def frozen_design(results_dir: Path) -> tuple[ExperimentConfig, tuple[int, ...]]:
    """The U.S. base experiment and the seeds it was frozen with.

    Raises:
        EvaluationError: If `src.train` has not written the selection yet.
    """
    selection = load_selection(results_dir)
    configs = {config.name: config for config in experiment_table(selection)}
    return configs[selection["base_experiment"]], tuple(selection["seeds"])


def split_coverage(frame: pd.DataFrame, splits: tuple[Split, ...]) -> pd.DataFrame:
    """Decision dates per split and the share of them that trade on a bear label."""
    regime = signals_at_decision(frame)["regime"]
    rows = []
    for split in splits:
        dates = decision_dates(frame, split)
        rows.append(
            {
                "split": split.name,
                "first_decision": dates[0].date() if len(dates) else None,
                "last_decision": dates[-1].date() if len(dates) else None,
                "decisions": len(dates),
                "bear_share": float(regime.loc[dates].eq(Regime.BEAR).mean()) if len(dates) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def check_feasible(market: Market, coverage: pd.DataFrame) -> None:
    """Refuse a split layout where training cannot draw one full episode.

    Raises:
        StudyError: If a split has no decision dates or the training span is
            shorter than `train.EPISODE_SESSIONS`.
    """
    if (coverage["decisions"] == 0).any():
        empty = coverage.loc[coverage["decisions"] == 0, "split"].tolist()
        raise StudyError(f"{market}: no labelled decision dates in {empty}.")
    train_sessions = int(coverage.set_index("split").loc[FOREIGN_TRAIN.name, "decisions"])
    if train_sessions < EPISODE_SESSIONS:
        raise StudyError(f"{market}: {train_sessions} training decisions, fewer than one {EPISODE_SESSIONS}-session episode.")


def evaluate_market(
    frame: pd.DataFrame, splits: tuple[Split, Split, Split], config: ExperimentConfig, seeds: tuple[int, ...], root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`src.evaluate.evaluate` for one market's own splits and the frozen experiment only.

    Args:
        splits: Train, validation and test, in that order.

    Returns:
        Metrics rows and daily paths in the `src.evaluate` layout.

    Raises:
        EvaluationError: If a run is missing or its replayed validation Sharpe
            differs from the one recorded during training.
    """
    train, validation, _ = splits
    signals = signals_at_decision(frame)
    scaler = FeatureScaler.fit(frame, train)
    rows, paths = [], []
    for split in splits:
        dates = decision_dates(frame, split)
        for name, rule in BASELINES.items():
            row, path = record(name, name, None, split.name, rule(signals).loc[dates].fillna(0.0), frame)
            rows.append(row)
            paths.append(path)
    for seed in seeds:
        folder = run_dir(root, config.name, seed)
        if not (folder / SUMMARY_FILE).exists():
            raise EvaluationError(f"{folder} has no finished run.")
        recorded = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))["validation"]["sharpe"]
        model = DQN.load(folder / MODEL_FILE, device="cpu")
        for split in splits:
            weights = rollout(model, market_path(frame, split, scaler), config.mdp)
            row, path = record("dqn", config.name, seed, split.name, weights, frame)
            if split is validation and abs(row["sharpe"] - recorded) > REPLAY_TOLERANCE:
                raise EvaluationError(f"{folder}: replayed validation Sharpe {row['sharpe']:.12f}, training recorded {recorded:.12f}.")
            rows.append(row)
            paths.append(path)
    return pd.DataFrame(rows), pd.concat(paths, ignore_index=True)


def train_runs(
    frames: dict[Market, pd.DataFrame], config: ExperimentConfig, seeds: tuple[int, ...], out: Path, workers: int
) -> None:
    """Train every (market, seed) pair in single-threaded processes. Finished runs are kept."""
    tasks = [(market, seed) for market in frames for seed in seeds]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=context, initializer=single_thread_worker) as pool:
        futures = {}
        for market, seed in tasks:
            splits = (FOREIGN_TRAIN, FOREIGN_VALIDATION)
            futures[pool.submit(run_experiment, config, seed, frames[market], out / market, *splits)] = (market, seed)
        for future in as_completed(futures):
            future.result()
            logger.info("trained %s seed %s", *futures[future])


def markdown_table(table: pd.DataFrame) -> str:
    """A `report.summary_table` frame (string cells) as a Markdown table."""
    lines = ["| Strategy | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    lines += [f"| {label} | " + " | ".join(row) + " |" for label, row in zip(table.index, table.to_numpy())]
    return "\n".join(lines)


def comparison(metrics: pd.DataFrame, results_dir: Path, base: str) -> str:
    """Test tables for each market, the U.S. first when `src.evaluate` has run."""
    us_metrics = results_dir / EVALUATION_DIR / "metrics.csv"
    if us_metrics.exists():
        metrics = pd.concat([pd.read_csv(us_metrics).assign(market=Market.US.value), metrics], ignore_index=True)
    sections = [f"Frozen design: {base}. Test split; DQN cells are the seed median [min, max]."]
    for market, rows in metrics.groupby("market", sort=False):
        sections.append(f"## {MARKETS[Market(str(market))].name}\n\n{markdown_table(summary_table(rows, TEST.name, base))}")
    return "\n\n".join(sections) + "\n"


def save_figures(paths: pd.DataFrame, frame: pd.DataFrame, base: str, folder: Path) -> None:
    """The U.S. report's test-span figures, drawn for one foreign market."""
    for name, figure in (
        ("equity_test", plots.equity_curves(paths, TEST.name, base)),
        ("allocations_test", plots.allocation_paths(paths, frame, TEST.name, base)),
    ):
        figure.savefig(folder / f"{name}.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(figure)


def run_study(markets: tuple[Market, ...], seeds: tuple[int, ...] | None, settings: Settings, workers: int) -> str:
    """Train and evaluate the foreign agents, write the outputs, and return the comparison."""
    config, frozen_seeds = frozen_design(settings.results_dir)
    seeds = seeds or frozen_seeds
    out = settings.results_dir / INTERNATIONAL_DIR
    frames = {market: build_market_frame(load_market(MARKETS[market], settings.parquet_path.parent)) for market in markets}
    for market, frame in frames.items():
        coverage = split_coverage(frame, FOREIGN_SPLITS)
        check_feasible(market, coverage)
        (out / market).mkdir(parents=True, exist_ok=True)
        coverage.to_csv(out / market / "coverage.csv", index=False)
    train_runs(frames, config, seeds, out, workers)

    plt.switch_backend("Agg")  # files only, no window
    plots.apply_style()
    tables = []
    for market, frame in frames.items():
        metrics, paths = evaluate_market(frame, FOREIGN_SPLITS, config, seeds, out / market)
        metrics = metrics.assign(market=market.value)
        metrics.to_csv(out / market / "metrics.csv", index=False)
        paths.to_parquet(out / market / "paths.parquet", index=False)
        save_figures(paths, frame, config.name, out / market)
        tables.append(metrics)
    text = comparison(pd.concat(tables, ignore_index=True), settings.results_dir, config.name)
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--markets", nargs="+", type=Market, choices=FOREIGN_MARKETS, default=list(FOREIGN_MARKETS))
    parser.add_argument("--seeds", type=int, nargs="+", help="Default: the seeds in the U.S. selection.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    seeds = tuple(args.seeds) if args.seeds else None
    try:
        text = run_study(tuple(args.markets), seeds, Settings.from_env(), args.workers)
    except (StudyError, EvaluationError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
