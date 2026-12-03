"""Refit boundaries must preserve the information available on each date."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.walk_forward as wf


def boundary_data():
    dates = pd.bdate_range(end="2020-06-26", periods=3000).append(
        pd.bdate_range("2020-06-29", "2020-07-06")
    ).rename("date")
    rng = np.random.default_rng(42)
    asset = rng.normal(0.0003, 0.012, len(dates))
    asset[0] = -0.01
    # A sharp change makes old and current scaler coordinates easy to distinguish.
    asset[3000:] = [-0.40, 0.30, -0.25, 0.20, -0.10, 0.15]
    daily = pd.DataFrame({"asset_return": asset, "cash_return": 0.0001}, index=dates)
    daily["excess_return"] = daily.asset_return - daily.cash_return
    return daily, wf.make_features(daily.excess_return), wf.WalkForwardConfig(penalties=(5.0,), n_init=1)


def test_current_scaler_and_centroids_cover_all_3000_inference_observations():
    daily, features, config = boundary_data()
    scalers, models = [], []
    original_scaler, original_model = wf.StandardScaler, wf.JumpModel

    class ObservedScaler(original_scaler):
        def fit(self, X, y=None, sample_weight=None):
            self.raw_training = X.copy()
            scalers.append(self)
            return super().fit(X, y, sample_weight)

    class ObservedModel(original_model):
        def fit(self, X, **kwargs):
            self.training_input = np.array(X, copy=True)
            result = super().fit(X, **kwargs)
            self.fitted_centers = self.centers_.copy()
            self.windows = []
            models.append(self)
            return result

        def predict_online(self, X):
            np.testing.assert_array_equal(self.centers_, self.fitted_centers)
            self.windows.append(np.array(X, copy=True))
            result = super().predict_online(X)
            np.testing.assert_array_equal(self.centers_, self.fitted_centers)
            return result

    with patch.object(wf, "StandardScaler", ObservedScaler), patch.object(wf, "JumpModel", ObservedModel):
        signals, audit = wf.online_signals(features, daily.excess_return, 5.0, config)

    assert len(scalers) == len(models) == len(audit) == 2
    assert list(audit.predict_start) == [pd.Timestamp("2020-06-26"), pd.Timestamp("2020-07-01")]
    for scaler, model, row in zip(scalers, models, audit.itertuples()):
        end = features.index.get_loc(row.fit_end) + 1
        train = features.iloc[end - 3000:end]
        pd.testing.assert_frame_equal(scaler.raw_training, train)
        mean, std = train.mean().to_numpy(), train.std(ddof=0).to_numpy()
        np.testing.assert_allclose(scaler.mean_, mean)
        np.testing.assert_allclose(scaler.scale_, std)
        np.testing.assert_allclose(model.training_input, (train.to_numpy() - mean) / std)
        dates = signals.loc[row.predict_start:row.predict_end].index
        assert len(model.windows) == len(dates)
        for date, transformed in zip(dates, model.windows):
            stop = features.index.get_loc(date) + 1
            raw_window = features.iloc[stop - 3000:stop].to_numpy()
            assert transformed.shape == (3000, 3)
            np.testing.assert_allclose(transformed, (raw_window - mean) / std)
    assert not np.allclose(scalers[0].mean_, scalers[1].mean_)


def test_new_refits_and_future_observations_cannot_revise_previous_labels():
    daily, features, config = boundary_data()
    full, _ = wf.online_signals(features, daily.excess_return, 5.0, config)
    # Stop immediately before, at, and after the July refit.
    for cutoff in ["2020-06-30", "2020-07-01", "2020-07-02"]:
        prefix, _ = wf.online_signals(features.loc[:cutoff], daily.excess_return, 5.0, config)
        pd.testing.assert_series_equal(prefix, full.loc[prefix.index])
    changed = daily.copy()
    changed.loc["2020-07-02":, "asset_return"] = -0.70
    changed["excess_return"] = changed.asset_return - changed.cash_return
    altered, _ = wf.online_signals(wf.make_features(changed.excess_return), changed.excess_return, 5.0, config)
    pd.testing.assert_series_equal(altered.loc[:"2020-07-01"], full.loc[:"2020-07-01"])


def test_cache_hits_and_extended_histories_do_not_overwrite_saved_predictions(tmp_path):
    daily, features, config = boundary_data()
    short_daily, short_features = daily.loc[:"2020-06-30"], features.loc[:"2020-06-30"]
    first, _, first_settings = wf._fit_candidates(short_daily, short_features, config, tmp_path, False)
    saved = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.iterdir()}
    with patch.object(wf, "online_signals", side_effect=AssertionError("A cache hit must not refit")):
        cached, _, _ = wf._fit_candidates(short_daily, short_features, config, tmp_path, False)
    pd.testing.assert_frame_equal(cached, first, check_freq=False)
    extended, _, extended_settings = wf._fit_candidates(daily, features, config, tmp_path, False)
    assert first_settings["fingerprint"] != extended_settings["fingerprint"]
    pd.testing.assert_frame_equal(extended.loc[first.index], first, check_freq=False)
    for path, (content, mtime) in saved.items():
        assert path.read_bytes() == content
        assert path.stat().st_mtime_ns == mtime


def test_ewm_features_are_computed_once_continuously_across_refits():
    dates = pd.bdate_range("2018-01-01", "2020-12-31", name="date")
    returns = pd.Series(np.random.default_rng(42).normal(0.0003, 0.012, len(dates)), index=dates)
    returns.loc["2020-06-26":"2020-06-30"] = -0.02
    returns.loc["2020-07-01":"2020-07-10"] = 0.02
    daily = pd.DataFrame({"asset_return": returns, "cash_return": 0.0001,
                          "excess_return": returns - 0.0001})
    config = replace(wf.WalkForwardConfig(), train_window=20, validation_years=1, penalties=(5.0,))

    def candidate(features, excess_returns, penalty, config, progress=False):
        dates = features.index[config.train_window - 1:]
        return pd.Series(1, index=dates, name=penalty), pd.DataFrame()

    with patch.object(wf, "make_features", wraps=wf.make_features) as make, \
            patch.object(wf, "online_signals", side_effect=candidate) as fit:
        run = wf.run_walk_forward(daily, config)
    make.assert_called_once()
    pd.testing.assert_series_equal(make.call_args.args[0], daily.excess_return)
    pd.testing.assert_frame_equal(fit.call_args.args[0], run.features)
    july = pd.Timestamp("2020-07-01")
    expected = wf.make_features(daily.loc[:july, "excess_return"])
    pd.testing.assert_series_equal(run.features.loc[july], expected.loc[july])
    assert run.features.loc[july, "downside_10"] > 0
    assert wf.make_features(daily.loc[july:, "excess_return"]).index[0] > july
