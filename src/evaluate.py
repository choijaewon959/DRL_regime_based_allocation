"""Evaluate the frozen U.S. experiment selection on the chronological splits.

    uv run python -m src.evaluate

`src.train` must have written `selection.json` in the current study directory. This step trains nothing
and selects nothing: it loads each run's best validation checkpoint, replays the
greedy policy over the train, validation and test splits, and runs the three
baselines through the same accounting. Before anything is written it checks that
the replayed validation Sharpe of every run equals the value training recorded,
so a changed dataset or nondeterministic replay cannot pass silently. Outputs go
to the study directory's `evaluation/` and are rewritten identically on every rerun.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN

from src.backtest import (
    backtest,
    buy_and_hold,
    compute_metrics,
    fractional_rule,
    jm_binary,
)
from src.env import FeatureScaler, MarketPath, market_path, rollout
from src.market_data import load_daily
from src.market_frame import (
    SPLITS,
    TRAIN,
    VALIDATION,
    build_market_frame,
    decision_dates,
    signals_at_decision,
)
from src.settings import Settings
from src.train import (
    MODEL_FILE,
    SELECTION_FILE,
    SUMMARY_FILE,
    experiment_table,
    run_dir,
    single_thread_worker,
)

logger = logging.getLogger(__name__)

EVALUATION_DIR = "evaluation"
# Replay and training-time scoring run the same deterministic code on the same
# data, so they should agree exactly; the tolerance only absorbs float printing.
REPLAY_TOLERANCE = 1e-9
BASELINES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "buy_and_hold": lambda signals: buy_and_hold(pd.DatetimeIndex(signals.index)),
    "jm_binary": jm_binary,
    "fractional_rule": fractional_rule,
}


class EvaluationError(RuntimeError):
    """The frozen selection is missing or a replay disagrees with training."""


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Everything the notebook and slides read, in long format."""

    metrics: pd.DataFrame  # one row per strategy, experiment, seed and split
    paths: pd.DataFrame  # one row per strategy, experiment, seed and realized session
    curves: pd.DataFrame  # training-time checkpoint scores of every run


def load_selection(results_dir: Path) -> dict[str, Any]:
    """Read the frozen selection, or explain how to produce it."""
    path = results_dir / SELECTION_FILE
    if not path.exists():
        raise EvaluationError(f"{path} is missing; run `uv run python -m src.train` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def record(
    strategy: str, experiment: str, seed: int | None, split: str, weights: pd.Series, frame: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Backtest one weight path and label its metrics row and its daily path."""
    result = backtest(weights, frame)
    labels = {"strategy": strategy, "experiment": experiment, "seed": seed, "split": split}
    path = result.assign(decision_date=weights.index, **labels).rename_axis("date").reset_index()
    return labels | compute_metrics(result).as_dict(), path


def evaluate_baselines(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Metrics rows and daily paths of the three rules on every split.

    Raises:
        EvaluationError: If a rule has no weight on a validation or test decision date.
    """
    signals = signals_at_decision(frame)
    rows, paths = [], []
    for split in SPLITS:
        dates = decision_dates(frame, split)
        for name, rule in BASELINES.items():
            weights = rule(signals).loc[dates]
            if weights.isna().any():
                # The fractional rule needs ten labels, so only the first sessions of
                # the train split may lack a weight; it holds cash there.
                if split is not TRAIN:
                    raise EvaluationError(f"{name} has no weight on some {split.name} decision dates.")
                weights = weights.fillna(0.0)
            row, path = record(name, name, None, split.name, weights, frame)
            rows.append(row)
            paths.append(path)
    return rows, paths


def evaluate(frame: pd.DataFrame, selection: dict[str, Any], results_dir: Path) -> Evaluation:
    """Evaluate baselines and every selected run on every split.

    Args:
        frame: The full market frame (`src.market_frame.build_market_frame`).
        selection: The frozen selection written by `src.train`.
        results_dir: Folder holding `runs/<experiment>/seed_<n>/`.

    Raises:
        EvaluationError: If a run is missing, its replayed validation Sharpe
            differs from the one recorded during training, or a baseline lacks
            a weight outside the train split.
    """
    scaler = FeatureScaler.fit(frame, TRAIN)
    market_paths: dict[str, MarketPath] = {split.name: market_path(frame, split, scaler) for split in SPLITS}
    rows, paths = evaluate_baselines(frame)
    curves = []

    for config in experiment_table(selection):
        for seed in selection["seeds"]:
            folder = run_dir(results_dir, config.name, seed)
            if not (folder / SUMMARY_FILE).exists():
                raise EvaluationError(f"{folder} has no finished run; rerun `src.train` with the same arguments.")
            summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
            model = DQN.load(folder / MODEL_FILE, device="cpu")
            for split in SPLITS:
                weights = rollout(model, market_paths[split.name], config.mdp)
                row, path = record("dqn", config.name, seed, split.name, weights, frame)
                if split is VALIDATION and abs(row["sharpe"] - summary["validation"]["sharpe"]) > REPLAY_TOLERANCE:
                    raise EvaluationError(
                        f"{config.name} seed {seed}: replayed validation Sharpe {row['sharpe']:.12f} "
                        f"differs from training's {summary['validation']['sharpe']:.12f}."
                    )
                rows.append(row)
                paths.append(path)
            curves.append(pd.read_csv(folder / "curve.csv").assign(experiment=config.name, seed=seed))
            logger.info("evaluated %s seed %s", config.name, seed)

    return Evaluation(pd.DataFrame(rows), pd.concat(paths, ignore_index=True), pd.concat(curves, ignore_index=True))


def save(evaluation: Evaluation, frame: pd.DataFrame, out_dir: Path) -> None:
    """Write the evaluation tables and the market frame the figures need."""
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluation.metrics.to_csv(out_dir / "metrics.csv", index=False)
    evaluation.curves.to_csv(out_dir / "curves.csv", index=False)
    evaluation.paths.to_parquet(out_dir / "paths.parquet", index=False)
    frame.to_parquet(out_dir / "market_frame.parquet")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    single_thread_worker()  # replay with the thread count training scored with
    settings = Settings.from_env()
    selection = load_selection(settings.results_dir)
    frame = build_market_frame(load_daily(settings.parquet_path))
    evaluation = evaluate(frame, selection, settings.results_dir)
    out_dir = settings.results_dir / EVALUATION_DIR
    save(evaluation, frame, out_dir)
    runs = len(selection["experiments"]) * len(selection["seeds"])
    print(f"Evaluated {len(BASELINES)} baselines and {runs} trained runs on {len(SPLITS)} splits into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
