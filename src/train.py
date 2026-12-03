"""Train DQN agents on the allocation MDP: the experiment table, one run, and the staged runner.

    uv run python -m src.train

Stage 1 trains the full-state agent at each drawdown penalty kappa. The kappa with
the best median validation Sharpe across seeds becomes the base agent. Stage 2
trains the state ablations at that kappa. The choice is frozen in
`results/selection.json`, which `src.evaluate` requires before it reads the test
split. Training never sees data after the validation end: each run cuts the
market frame there before building anything. Finished runs are kept, so a
rerun after an interruption trains only what is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from src.backtest import backtest, compute_metrics
from src.env import (
    AllocationEnv,
    FeatureScaler,
    MarketPath,
    MdpConfig,
    StateSet,
    market_path,
    rollout,
)
from src.market_data import load_daily
from src.market_frame import TRAIN, VALIDATION, Split, build_market_frame
from src.settings import Settings

logger = logging.getLogger(__name__)

SEEDS = (0, 1, 2, 3, 4)
TOTAL_STEPS = 200_000
EVAL_EVERY = 10_000  # environment steps between validation checkpoints
EPISODE_SESSIONS = 252  # one trading year per training episode, from a random start
KAPPAS = (0.0, 1.0, 3.0)  # drawdown penalty: none, losses that deepen drawdown count double, four times
NET_ARCH = (64, 64)
# The plan's starting values; everything else is Stable-Baselines3's DQN default.
DQN_PARAMS: dict[str, Any] = {"learning_rate": 1e-4, "buffer_size": 50_000, "gamma": 0.99}
SELECTION_FILE = "selection.json"
SUMMARY_FILE = "summary.json"
MODEL_FILE = "best_model.zip"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """One row of the experiment table."""

    name: str
    mdp: MdpConfig
    total_steps: int = TOTAL_STEPS
    eval_every: int = EVAL_EVERY

    def as_json(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


def kappa_name(kappa: float) -> str:
    return f"kappa_{kappa:g}"


def reward_experiments(total_steps: int = TOTAL_STEPS) -> list[ExperimentConfig]:
    """Stage 1: the full-state agent at each drawdown penalty."""
    return [ExperimentConfig(kappa_name(kappa), MdpConfig(kappa=kappa), total_steps) for kappa in KAPPAS]


def state_experiments(kappa: float, total_steps: int = TOTAL_STEPS) -> list[ExperimentConfig]:
    """Stage 2: the state ablations at the chosen kappa. The full state is the stage-1 run."""
    return [
        ExperimentConfig(f"state_{state}", MdpConfig(state=state, kappa=kappa), total_steps)
        for state in StateSet
        if state is not StateSet.FULL
    ]


def run_dir(results_dir: Path, name: str, seed: int) -> Path:
    return results_dir / "runs" / name / f"seed_{seed}"


class ValidationCheckpoint(BaseCallback):
    """Every `eval_every` steps, score the greedy policy and keep the best validation model.

    The score is the validation Sharpe of net excess returns from `src.backtest`,
    a measure that does not depend on kappa, so checkpoints and kappas compare
    on the same scale. Training-span scores are recorded for the overfitting gap.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        paths: dict[str, MarketPath],
        mdp: MdpConfig,
        eval_every: int,
        final_step: int,
        model_path: Path,
    ) -> None:
        super().__init__()
        self.frame = frame
        self.paths = paths
        self.mdp = mdp
        self.eval_every = eval_every
        self.final_step = final_step
        self.model_path = model_path
        self.curve: list[dict[str, float]] = []
        self.best_sharpe = -np.inf

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_every and self.num_timesteps != self.final_step:
            return True
        row: dict[str, float] = {"step": self.num_timesteps}
        for split, path in self.paths.items():
            metrics = compute_metrics(backtest(rollout(self.model, path, self.mdp), self.frame))
            row |= {f"{split}_{key}": value for key, value in metrics.as_dict().items()}
        self.curve.append(row)
        if row["validation_sharpe"] > self.best_sharpe:
            self.best_sharpe = row["validation_sharpe"]
            self.model.save(self.model_path)
        return True


def run_experiment(
    config: ExperimentConfig,
    seed: int,
    frame: pd.DataFrame,
    results_dir: Path,
    train: Split = TRAIN,
    validation: Split = VALIDATION,
) -> dict[str, Any]:
    """Train one seed of one experiment and return its summary.

    Writes `curve.csv` (train and validation metrics at each checkpoint), the best
    validation checkpoint and `summary.json` into the run directory. A finished run
    with the same configuration is returned without retraining.

    Raises:
        RuntimeError: If a finished run exists with a different configuration.
    """
    out = run_dir(results_dir, config.name, seed)
    summary_path = out / SUMMARY_FILE
    if config.total_steps < 1 or config.eval_every < 1:
        raise ValueError("Training and evaluation intervals must be positive.")
    frame = frame.loc[: validation.end]
    identity = {
        "frame_sha256": hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest(),  # ty: ignore[not-callable]
        "training_dates": [train.start.isoformat(), train.end.isoformat()],
        "validation_dates": [validation.start.isoformat(), validation.end.isoformat()],
        "network": list(NET_ARCH),
        "algorithm": DQN_PARAMS,
        "episode_sessions": EPISODE_SESSIONS,
    }
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["config"] != config.as_json() or summary.get("inputs") != identity:
            raise RuntimeError(f"{out} belongs to a different or unverified study. Use a fresh RESULTS_DIR.")
        if not all((out / filename).is_file() for filename in ("curve.csv", MODEL_FILE)):
            raise RuntimeError(f"{out} is missing the curve or selected checkpoint. Use a fresh RESULTS_DIR.")
        return summary

    out.mkdir(parents=True, exist_ok=True)
    scaler = FeatureScaler.fit(frame, train)
    paths = {"train": market_path(frame, train, scaler), "validation": market_path(frame, validation, scaler)}
    env = AllocationEnv(paths["train"], config.mdp, episode_length=EPISODE_SESSIONS)
    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": list(NET_ARCH)},
        seed=seed,
        device="cpu",
        **DQN_PARAMS,
    )
    checkpoint = ValidationCheckpoint(frame, paths, config.mdp, config.eval_every, config.total_steps, out / MODEL_FILE)
    model.learn(total_timesteps=config.total_steps, callback=checkpoint)

    curve = pd.DataFrame(checkpoint.curve)
    curve.to_csv(out / "curve.csv", index=False)
    best = curve.loc[curve["validation_sharpe"].idxmax()]
    summary = {
        "experiment": config.name,
        "seed": seed,
        "inputs": identity,
        "config": config.as_json(),
        "best_step": int(best["step"]),
        "validation": {key.removeprefix("validation_"): float(best[key]) for key in best.index if key.startswith("validation_")},
        "train_at_best": {key.removeprefix("train_"): float(best[key]) for key in best.index if key.startswith("train_")},
    }
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)  # the summary marks the run finished, so write it last and whole
    return summary


def single_thread_worker() -> None:
    """One torch thread per process: parallel runs then neither compete nor vary by thread count."""
    torch.set_num_threads(1)


def run_all(
    configs: list[ExperimentConfig], seeds: tuple[int, ...], frame: pd.DataFrame, results_dir: Path, workers: int
) -> list[dict[str, Any]]:
    """Run every (config, seed) pair in separate single-threaded processes."""
    tasks = [(config, seed) for config in configs for seed in seeds]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=context, initializer=single_thread_worker) as pool:
        futures = [pool.submit(run_experiment, config, seed, frame, results_dir) for config, seed in tasks]
        summaries = []
        for future in futures:
            summaries.append(future.result())
            logger.info("finished %s seed %s", summaries[-1]["experiment"], summaries[-1]["seed"])
    return summaries


def median_validation_sharpe(summaries: list[dict[str, Any]]) -> dict[str, float]:
    table = pd.DataFrame({"experiment": s["experiment"], "sharpe": s["validation"]["sharpe"]} for s in summaries)
    return table.groupby("experiment")["sharpe"].median().to_dict()


def select_kappa(summaries: list[dict[str, Any]]) -> float:
    """The kappa whose full-state agent has the best median validation Sharpe (ties: smaller kappa)."""
    medians = median_validation_sharpe(summaries)
    return max(KAPPAS, key=lambda kappa: (medians[kappa_name(kappa)], -kappa))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    settings = Settings.from_env()
    seeds = tuple(args.seeds)
    if args.workers < 1 or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("Use a positive worker count and distinct seeds in [0, 2**32).")

    frame = build_market_frame(load_daily(settings.parquet_path).loc[: VALIDATION.end])
    stage1 = run_all(reward_experiments(args.steps), seeds, frame, settings.results_dir, args.workers)
    kappa = select_kappa(stage1)
    logger.info("validation selects kappa %g", kappa)
    stage2 = run_all(state_experiments(kappa, args.steps), seeds, frame, settings.results_dir, args.workers)

    experiments = [config.name for config in reward_experiments(args.steps)]
    experiments += [config.name for config in state_experiments(kappa, args.steps)]
    selection = {
        "rule": "kappa with the best median validation Sharpe of the full-state agent; "
        "each run keeps its best validation-Sharpe checkpoint",
        "kappa": kappa,
        "base_experiment": kappa_name(kappa),
        "experiments": experiments,
        "seeds": list(seeds),
        "total_steps": args.steps,
        "validation_sharpe_median": median_validation_sharpe(stage1 + stage2),
        "frozen_at_utc": datetime.now(UTC).isoformat(),
    }
    path = settings.results_dir / SELECTION_FILE
    path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    logger.info("selection frozen in %s", path)
    return 0


def experiment_table(selection: dict[str, Any]) -> list[ExperimentConfig]:
    """Rebuild the configurations named in a frozen selection."""
    steps = selection["total_steps"]
    every = reward_experiments(steps) + state_experiments(selection["kappa"], steps)
    by_name = {config.name: config for config in every}
    return [by_name[name] for name in selection["experiments"]]


if __name__ == "__main__":
    raise SystemExit(main())
