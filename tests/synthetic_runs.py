"""Tiny seeded training runs on synthetic data that spans the train, validation and test splits."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.market_frame import build_market_frame
from src.regimes import RegimeSchedule
from src.train import (
    SELECTION_FILE,
    ExperimentConfig,
    reward_experiments,
    run_experiment,
)
from tests.conftest import synthetic_daily

SCHEDULE = RegimeSchedule(window=400)  # half-yearly refits on a short window keep the fixture fast
TINY_STEPS, TINY_EVAL_EVERY = 400, 200
SEED = 0


def tiny_config() -> ExperimentConfig:
    return replace(reward_experiments()[0], total_steps=TINY_STEPS, eval_every=TINY_EVAL_EVERY)


def long_daily() -> pd.DataFrame:
    """Synthetic sessions from 2010, so the first labels precede the 2014 train end."""
    daily = synthetic_daily(seed=11, sessions=2900)
    return daily.set_axis(pd.bdate_range("2010-01-04", periods=len(daily), name="date"))


def long_frame(daily: pd.DataFrame) -> pd.DataFrame:
    return build_market_frame(daily, SCHEDULE)


def train_one_seed(frame: pd.DataFrame, results_dir: Path) -> Path:
    """Train one tiny run and freeze a single-seed selection for it, as `src.train` would."""
    config = tiny_config()
    run_experiment(config, SEED, frame, results_dir)
    selection = {
        "kappa": config.mdp.kappa,
        "base_experiment": config.name,
        "experiments": [config.name],
        "seeds": [SEED],
        "total_steps": TINY_STEPS,
        "validation_sharpe_median": {},
    }
    (results_dir / SELECTION_FILE).write_text(json.dumps(selection), encoding="utf-8")
    return results_dir
