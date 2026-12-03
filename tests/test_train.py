"""Seeded training is reproducible, isolated from test-period data, and picks kappa by the validation median."""

import pandas as pd
import pytest

from src.market_frame import VALIDATION
from src.train import run_dir, run_experiment, select_kappa
from tests.synthetic_runs import (
    SEED,
    long_daily,
    long_frame,
    tiny_config,
    train_one_seed,
)


@pytest.fixture(scope="module")
def daily():
    return long_daily()


@pytest.fixture(scope="module")
def trained(daily, tmp_path_factory):
    return train_one_seed(long_frame(daily), tmp_path_factory.mktemp("results"))


def curve(results_dir):
    return pd.read_csv(run_dir(results_dir, tiny_config().name, SEED) / "curve.csv")


def test_same_seed_reproduces_the_run(daily, trained, tmp_path):
    run_experiment(tiny_config(), SEED, long_frame(daily), tmp_path)
    pd.testing.assert_frame_equal(curve(tmp_path), curve(trained))


def test_cached_run_refuses_revised_training_history(daily, trained):
    altered = long_frame(daily)
    altered.iloc[0, altered.columns.get_loc("asset_return")] += 0.01
    with pytest.raises(RuntimeError, match="fresh RESULTS_DIR"):
        run_experiment(tiny_config(), SEED, altered, trained)


def test_training_never_sees_data_after_validation(daily, trained, tmp_path):
    # A leak of test-period returns into training or checkpoint choice would change the curve.
    altered = daily.copy()
    altered.loc[altered.index > VALIDATION.end, ["asset_return", "excess_return"]] *= -3.0
    run_experiment(tiny_config(), SEED, long_frame(altered), tmp_path)
    pd.testing.assert_frame_equal(curve(tmp_path), curve(trained))


def test_kappa_choice_uses_the_seed_median_and_prefers_the_smaller_kappa_on_ties():
    # Mean or best-seed rules would pick kappa 3; a larger-kappa tie-break would pick 1.
    sharpes = {"kappa_0": [0.1, 0.5, 0.5], "kappa_1": [0.5, 0.5, -2.0], "kappa_3": [0.9, 0.2, 0.2]}
    summaries = [
        {"experiment": name, "validation": {"sharpe": sharpe}} for name, values in sharpes.items() for sharpe in values
    ]
    assert select_kappa(summaries) == 0.0
