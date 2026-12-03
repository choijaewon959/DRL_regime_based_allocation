"""The six feature specifications share causal inference and portfolio accounting."""

import numpy as np
import pandas as pd
import pytest

from src import walk_forward as wf
from src.feature_experiments import (
    EXPERIMENTS, METRICS, compare_experiment_delays, experiment_inputs, run_experiment, select_lambda,
)


def sample():
    dates = pd.bdate_range("2018-01-01", "2020-12-31", name="date")
    asset = np.random.default_rng(42).normal(0.0003, 0.012, len(dates))
    return pd.DataFrame({"asset_return": asset, "cash_return": 0.0001,
                         "excess_return": asset - 0.0001}, index=dates)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_each_specification_has_the_requested_feature_values_and_is_causal(name):
    daily = sample()
    daily["asset_return"], daily["excess_return"] = -0.0199, -0.02
    original = daily.copy()
    experiment = EXPERIMENTS[name]
    model_daily, features = experiment_inputs(daily, experiment)
    value = -0.02 if experiment.returns == "simple" else np.log(0.9801 / 1.0001)
    moment = value ** 2
    downside = moment if experiment.downside == "none" else np.sqrt(moment)
    if experiment.downside == "log":
        downside = np.log(downside)
    denominator = moment if experiment.denominator == "none" else np.sqrt(moment)
    np.testing.assert_allclose(features.downside_10, downside)
    np.testing.assert_allclose(features[["sortino_20", "sortino_60"]], value / denominator)
    np.testing.assert_allclose(model_daily.excess_return, value)
    prefix_daily, prefix_features = experiment_inputs(daily.iloc[:100], experiment)
    pd.testing.assert_frame_equal(prefix_features, features.loc[prefix_features.index])
    pd.testing.assert_frame_equal(prefix_daily, model_daily.iloc[:100])
    pd.testing.assert_frame_equal(daily, original)


def test_b_matches_the_existing_unrooted_simple_features_exactly():
    daily = sample()
    _, features = experiment_inputs(daily, EXPERIMENTS["B"])
    pd.testing.assert_frame_equal(features, wf.make_features(daily.excess_return))


@pytest.mark.parametrize("return_type", ["simple", "log"])
def test_validation_scores_use_the_requested_returns_after_costs(return_type):
    daily = sample()
    signals = pd.DataFrame({0.0: 1, 5.0: (np.arange(len(daily)) // 20) % 2}, index=daily.index)
    config = wf.WalkForwardConfig(train_window=20, validation_years=1, penalties=(0.0, 5.0))
    selections, scores = select_lambda(daily, signals, config, return_type)
    for penalty in signals.columns:
        bt = wf.backtest(daily, signals[penalty].shift(2).fillna(0), config.cost)
        net = bt.net_return if return_type == "simple" else np.log1p(bt.net_return)
        cash = daily.cash_return if return_type == "simple" else np.log1p(daily.cash_return)
        for row in scores.loc[scores.penalty.eq(penalty)].itertuples():
            window = net.loc[row.validation_start:row.validation_end]
            expected = np.sqrt(252) * (window - cash.loc[window.index]).mean() / window.std()
            assert row.sharpe == pytest.approx(expected)
    for row in selections.itertuples():
        candidates = scores.loc[scores.month.eq(row.month)].set_index("penalty").sharpe
        assert row.penalty == candidates.idxmax()
        assert row.validation_sharpe == pytest.approx(candidates.max())


def test_all_experiments_report_common_simple_return_metrics(tmp_path, monkeypatch):
    daily = sample()
    config = wf.WalkForwardConfig(train_window=20, validation_years=1, penalties=(5.0,))

    def candidate(features, returns, penalty, config, progress=False):
        dates = features.index[config.train_window - 1:]
        return pd.Series((np.arange(len(dates)) // 20) % 2, index=dates, name=penalty), pd.DataFrame()

    monkeypatch.setattr(wf, "online_signals", candidate)
    for name in EXPERIMENTS:
        run = run_experiment(daily, name, tmp_path, tmp_path / "cache", config, "2020-01-01")
        assert run.settings["metrics_returns"] == "simple"
        pd.testing.assert_series_equal(run.metrics.loc["JM 0/1"],
                                       wf.performance(run.backtests["JM 0/1"])[METRICS], check_names=False)
        np.testing.assert_allclose(run.backtests["JM 0/1"].equity,
                                   (1 + run.backtests["JM 0/1"].net_return).cumprod())


def test_selected_log_experiment_revalidates_each_delay_without_refitting(tmp_path, monkeypatch):
    daily = sample()
    config = wf.WalkForwardConfig(train_window=20, validation_years=1, penalties=(0.0, 5.0))

    def candidate(features, returns, penalty, config, progress=False):
        dates = features.index[config.train_window - 1:]
        values = (np.arange(len(dates)) // (10 if penalty == 0 else 30)) % 2
        return pd.Series(values, index=dates, name=penalty), pd.DataFrame()

    monkeypatch.setattr(wf, "online_signals", candidate)
    fitted = run_experiment(daily, "D", tmp_path, tmp_path / "cache", config, "2020-01-01")
    monkeypatch.setattr(wf, "online_signals", lambda *args: pytest.fail("Delay evaluation must reuse fitted candidates"))
    runs = compare_experiment_delays(daily, fitted)
    pd.testing.assert_frame_equal(runs[1].positions, fitted.positions)
    pd.testing.assert_frame_equal(runs[1].metrics, fitted.metrics)
    for delay, run in runs.items():
        cfg = wf.WalkForwardConfig(**run.settings["config"])
        assert cfg.signal_lag == delay + 1
        expected, scores = select_lambda(daily, fitted.signals, cfg, "log")
        pd.testing.assert_frame_equal(run.selections, expected)
        pd.testing.assert_frame_equal(run.validation_scores, scores)
        pd.testing.assert_series_equal(run.metrics.loc["JM 0/1"],
                                       wf.performance(run.backtests["JM 0/1"])[METRICS], check_names=False)
