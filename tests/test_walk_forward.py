"""Causality, full-window training, monthly selection and trade accounting."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.walk_forward import (
    WalkForwardConfig, backtest, compare_delays, make_features, make_positions, monthly_selection,
    online_signals, performance, run_walk_forward,
)


def sample_data():
    dates = pd.bdate_range("2018-01-01", "2020-12-31", name="date")
    rng = np.random.default_rng(42)
    asset = rng.normal(0.0003, 0.012, len(dates))
    cash = np.linspace(0.00002, 0.0001, len(dates))
    return pd.DataFrame({"asset_return": asset, "cash_return": cash,
                         "excess_return": asset - cash}, index=dates)


def fake_signals(features, excess_returns, penalty, config, progress=False):
    dates = features.index[config.train_window - 1:]
    values = np.ones(len(dates), dtype=int) if penalty == 0 else (np.arange(len(dates)) // 20) % 2
    signals = pd.Series(values, index=dates, name=float(penalty))
    audit = pd.DataFrame([{
        "penalty": float(penalty), "fit_start": features.index[0],
        "fit_end": features.index[config.train_window - 1],
        "train_sessions": config.train_window, "predict_start": dates[0], "predict_end": dates[-1],
    }])
    return signals, audit


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.daily = sample_data()
        self.config = WalkForwardConfig(train_window=20, validation_years=1,
                                        warmup=5, penalties=(0.0, 50.0), n_init=1)

    def test_feature_values_and_future_invariance(self):
        negative = pd.Series(-0.02, index=pd.bdate_range("2020-01-01", periods=100))
        features = make_features(negative, warmup=5)
        np.testing.assert_allclose(features.downside_10, 0.0004)
        np.testing.assert_allclose(features[["sortino_20", "sortino_60"]], -50)
        self.assertEqual(len(make_features(negative)), len(negative))
        prefix = make_features(self.daily.excess_return.iloc[:100], warmup=5)
        all_features = make_features(self.daily.excess_return, warmup=5)
        pd.testing.assert_frame_equal(prefix, all_features.loc[prefix.index])

    def test_features_drop_zero_downside_rows_and_stay_finite(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        returns = pd.Series([0.0, 0.01, -0.02, 0.03, -0.01], index=dates)
        self.assertTrue(make_features(returns.iloc[:2]).empty)
        features = make_features(returns)
        pd.testing.assert_index_equal(features.index, dates[2:])
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertEqual(list(features), ["downside_10", "sortino_20", "sortino_60"])

    def test_official_model_uses_full_past_windows_and_preserves_prefix(self):
        features = make_features(self.daily.excess_return.iloc[:200], warmup=5)
        full, audit = online_signals(features, self.daily.excess_return, 0.0, self.config)
        prefix, _ = online_signals(features.iloc[:100], self.daily.excess_return, 0.0, self.config)
        pd.testing.assert_series_equal(prefix, full.loc[prefix.index])
        self.assertTrue((audit.train_sessions == self.config.train_window).all())
        self.assertTrue((audit.fit_end == audit.predict_start).all())
        self.assertEqual(full.index[0], features.index[self.config.train_window - 1])
        populated = audit.loc[(audit.bull_sessions > 0) & (audit.bear_sessions > 0)]
        self.assertTrue((populated.bull_cumulative_excess >= populated.bear_cumulative_excess).all())

    def test_all_features_use_training_scaler_without_clipping_outliers(self):
        dates = pd.bdate_range("2020-01-02", periods=23, name="date")
        features = pd.DataFrame({"downside_10": [0.0] * 19 + [2.0, 100.0, 200.0, 300.0],
                                 "sortino_20": [0.0] * 19 + [-4.0, -100.0, -200.0, -300.0],
                                 "sortino_60": [0.0] * 19 + [8.0, 400.0, 800.0, 1200.0]}, index=dates)
        original = features.copy()
        train = features.iloc[:20]
        mean, std = train.mean(), train.std(ddof=0)
        expected = (features - mean) / std
        model = MagicMock()
        model.labels_ = np.arange(20) % 2
        model.predict_online.side_effect = lambda window: np.zeros(len(window), dtype=int)
        returns = pd.Series(np.linspace(-0.01, 0.01, 23), index=dates)
        with patch("src.walk_forward.JumpModel", return_value=model) as constructor:
            _, audit = online_signals(features, returns, 50.0, self.config)
        constructor.assert_called_once_with(n_components=2, jump_penalty=50.0, cont=False,
                                            n_init=self.config.n_init, random_state=self.config.seed)
        self.assertEqual(audit.model_jump_penalty.iloc[0], 50.0)
        self.assertEqual(audit.penalty.iloc[0], 50.0)
        np.testing.assert_allclose(model.fit.call_args.args[0], expected.iloc[:20], atol=1e-12)
        for i, call in enumerate(model.predict_online.call_args_list):
            np.testing.assert_allclose(call.args[0], expected.iloc[i:i + 20], atol=1e-12)
        self.assertEqual(len(audit), 1)
        self.assertTrue((np.abs(model.predict_online.call_args.args[0][-1]) > 3).all())
        pd.testing.assert_frame_equal(features, original)

    def test_monthly_windows_use_exact_calendar_years_and_past_dates(self):
        signals = pd.DataFrame({0.0: 1, 50.0: 0}, index=self.daily.index)
        selections, scores = monthly_selection(self.daily, signals, self.config)
        self.assertEqual(selections.month.iloc[0], pd.Timestamp("2019-01-01"))
        self.assertTrue((selections.selection_date < selections.month).all())
        self.assertTrue((scores.validation_end == scores.selection_date).all())
        expected = selections.month.apply(lambda dt: dt - pd.DateOffset(years=1))
        pd.testing.assert_series_equal(selections.validation_start, expected, check_names=False)

    def test_monthly_scores_match_separate_costed_backtests(self):
        signals = pd.DataFrame({0.0: 1, 50.0: (np.arange(len(self.daily)) // 20) % 2},
                               index=self.daily.index)
        _, scores = monthly_selection(self.daily, signals, self.config)
        for penalty in signals.columns:
            weights = signals[penalty].shift(self.config.signal_lag).fillna(0)
            candidate = backtest(self.daily, weights, self.config.cost)
            for row in scores.loc[scores.penalty == penalty].itertuples():
                window = candidate.loc[row.validation_start:row.validation_end]
                self.assertAlmostEqual(row.sharpe, performance(window)["Sharpe"])

    def test_initial_validation_boundary_then_rolls_monthly(self):
        signals = pd.DataFrame({0.0: 1, 50.0: 0}, index=self.daily.index)
        config = WalkForwardConfig(train_window=20, validation_years=1,
                                   validation_start="2019-01-01", penalties=(0.0, 50.0))
        selections, _ = monthly_selection(self.daily, signals, config)
        self.assertEqual(selections.month.iloc[0], pd.Timestamp("2020-01-01"))
        self.assertEqual(selections.validation_start.iloc[0], pd.Timestamp("2019-01-01"))
        self.assertEqual(selections.validation_start.iloc[1], pd.Timestamp("2019-02-01"))
        self.assertTrue((selections.validation_end < selections.month).all())

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_paper_chronology_has_34_years_and_408_monthly_selections(self, mocked):
        dates = pd.bdate_range("1970-01-02", "2023-12-29", name="date")
        rng = np.random.default_rng(42)
        asset = rng.normal(0.0003, 0.01, len(dates))
        daily = pd.DataFrame({"asset_return": asset, "cash_return": 0.0001,
                              "excess_return": asset - 0.0001}, index=dates)
        config = WalkForwardConfig(validation_start="1982-01-01", penalties=(0.0, 50.0))
        run = run_walk_forward(daily, config, test_start="1990-01-01")
        self.assertEqual(set(run.positions.index.year), set(range(1990, 2024)))
        self.assertEqual(len(run.selections), 34 * 12)
        self.assertEqual(run.selections.month.iloc[0], pd.Timestamp("1990-01-01"))
        self.assertEqual(run.selections.validation_start.iloc[0], pd.Timestamp("1982-01-01"))
        self.assertEqual(run.selections.validation_end.iloc[0], pd.Timestamp("1989-12-29"))
        self.assertEqual(run.selections.validation_start.iloc[-1], pd.Timestamp("2015-12-01"))
        self.assertEqual(run.selections.month.iloc[-1], pd.Timestamp("2023-12-01"))

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_penalty_and_signal_both_obey_trading_delay(self, mocked):
        result = run_walk_forward(self.daily, self.config)
        self.assertEqual(mocked.call_count, len(self.config.penalties))
        for dt, row in result.positions.dropna(subset=["penalty"]).iterrows():
            self.assertLess(row.signal_date, dt)
            self.assertLessEqual(row.selection_date, row.signal_date)
            date_position = result.signals.index.get_loc(dt)
            self.assertEqual(row.signal_date, result.signals.index[date_position - self.config.signal_lag])
            self.assertEqual(row.weight, result.signals.at[row.signal_date, row.penalty])
            eligible = result.selections.loc[result.selections.selection_date <= row.signal_date]
            self.assertEqual(row.penalty, eligible.penalty.iloc[-1])
        self.assertTrue(pd.isna(result.positions.penalty.iloc[0]))
        self.assertEqual(result.positions.weight.iloc[0], 0)
        self.assertEqual(result.positions.selection_date.iloc[1], result.selections.selection_date.iloc[0])
        self.assertEqual(result.positions.penalty.iloc[1], result.selections.penalty.iloc[0])

    def test_paper_one_day_delay_executes_next_close_and_earns_following_return(self):
        dates = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-04"])
        signals = pd.DataFrame({5.0: [1, 0, 1]}, index=dates)
        selections = pd.DataFrame({"selection_date": [dates[0]],
                                   "month": [pd.Timestamp("2020-02-01")], "penalty": [5.0]})
        positions = make_positions(signals, selections, WalkForwardConfig().signal_lag)
        # Friday's signal executes Monday close, then earns Tuesday's return.
        self.assertTrue(pd.isna(positions.signal_date.iloc[0]))
        self.assertEqual(positions.signal_date.iloc[1], dates[0])
        np.testing.assert_array_equal(positions.weight, [0, 1])
        daily = pd.DataFrame({"cash_return": [0.001, 0.001], "excess_return": [0.1, -0.2]},
                             index=dates[1:])
        bt = backtest(daily, positions.weight, cost=0)
        np.testing.assert_allclose(bt.net_return, [0.001, -0.199])

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_future_returns_do_not_change_earlier_selection(self, mocked):
        original = run_walk_forward(self.daily, self.config)
        changed = self.daily.copy()
        cutoff = pd.Timestamp("2020-01-01")
        changed.loc[changed.index >= cutoff, "asset_return"] += 0.2
        changed["excess_return"] = changed.asset_return - changed.cash_return
        altered = run_walk_forward(changed, self.config)
        before = original.selections.selection_date < cutoff
        pd.testing.assert_frame_equal(original.selections.loc[before], altered.selections.loc[before])
        dates = original.positions.index[original.positions.index < cutoff]
        pd.testing.assert_frame_equal(original.positions.loc[dates], altered.positions.loc[dates])

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_requested_start_preserves_prior_signals_and_resets_wealth(self, mocked):
        original = run_walk_forward(self.daily, self.config)
        later = run_walk_forward(self.daily, self.config, test_start="2020-01-01")
        pd.testing.assert_frame_equal(later.positions, original.positions.loc["2020-01-01":])
        self.assertEqual(later.settings["test_start"], "2020-01-01")
        self.assertLess(later.positions.signal_date.iloc[0], later.positions.index[0])
        for name, result in later.backtests.items():
            expected = backtest(self.daily.loc[later.positions.index], result.weight, self.config.cost)
            pd.testing.assert_frame_equal(result, expected)
        with self.assertRaisesRegex(ValueError, "Requested test start is unavailable"):
            run_walk_forward(self.daily, self.config, test_start="2018-01-01")

    def test_costs_initial_loss_and_reported_turnover(self):
        dates = pd.bdate_range("2020-01-01", periods=3)
        daily = pd.DataFrame({"cash_return": 0.0, "excess_return": [-0.1, 0.2, 0.1]}, index=dates)
        result = backtest(daily, pd.Series([1, 0, 1], index=dates), cost=0.001)
        np.testing.assert_allclose(result.cost, [0, 0.001, 0.001])
        np.testing.assert_allclose(result.net_return, [-0.1, -0.001, 0.099])
        self.assertAlmostEqual(result.drawdown.iloc[0], -0.1)
        self.assertAlmostEqual(performance(result)["Annual traded notional"], 2 * 252 / 3)
        buy_hold = backtest(daily, pd.Series(1.0, index=dates))
        self.assertEqual(performance(buy_hold)["Annual turnover (paper convention)"], 0)
        self.assertEqual(buy_hold.cost.sum(), 0)
        np.testing.assert_allclose(buy_hold.net_return, daily.excess_return)
        # Starting in Treasury is free; a later switch into equity still costs 10 bp.
        later_entry = backtest(daily, pd.Series([0, 1, 1], index=dates))
        np.testing.assert_allclose(later_entry.cost, [0, 0.001, 0])

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_delays_revalidate_and_shift_signals_and_penalties(self, mocked):
        fitted = run_walk_forward(self.daily, self.config, test_start="2020-01-01")
        with patch("src.walk_forward.monthly_selection", wraps=monthly_selection) as select:
            runs = compare_delays(self.daily, fitted)
        self.assertEqual([call.args[2].signal_lag for call in select.call_args_list], [2, 6, 11])
        self.assertEqual(mocked.call_count, len(self.config.penalties))
        pd.testing.assert_frame_equal(runs[1].positions, fitted.positions)
        pd.testing.assert_frame_equal(runs[1].metrics, fitted.metrics)
        for delay, run in runs.items():
            pd.testing.assert_index_equal(run.positions.index, fitted.positions.index)
            expected_selections, _ = monthly_selection(self.daily, fitted.signals,
                                                       WalkForwardConfig(**run.settings["config"]))
            pd.testing.assert_frame_equal(run.selections, expected_selections)
            for date, row in run.positions.iterrows():
                position = fitted.signals.index.get_loc(date)
                self.assertEqual(row.signal_date, fitted.signals.index[position - delay - 1])
                self.assertEqual(row.weight, fitted.signals.at[row.signal_date, row.penalty])
                self.assertLessEqual(row.selection_date, row.signal_date)
        for delays in [(), (0,), (-1,), (1.5,), (True,)]:
            with self.subTest(delays=delays), self.assertRaisesRegex(ValueError, "positive integer"):
                compare_delays(self.daily, fitted, delays)

    @patch("src.walk_forward.online_signals", side_effect=fake_signals)
    def test_earlier_performance_start_holds_treasury_until_validated_signals(self, mocked):
        fitted = run_walk_forward(self.daily, self.config)
        runs = compare_delays(self.daily, fitted, performance_start="2018-02-01")
        for delay, run in runs.items():
            self.assertEqual(run.positions.index[0], pd.Timestamp("2018-02-01"))
            before = run.positions.index < fitted.positions.index[0]
            self.assertTrue(before.any())
            self.assertTrue(run.positions.loc[before, "weight"].eq(0).all())
            self.assertTrue(run.positions.loc[before, ["penalty", "signal_date", "selection_date"]].isna().all().all())
            bt = run.backtests["JM 0/1"]
            np.testing.assert_allclose(bt.net_return.loc[before], self.daily.cash_return.reindex(bt.index).loc[before])
            self.assertTrue(bt.cost.loc[before].eq(0).all())
            self.assertEqual(run.settings["test_start"], "2018-02-01")
            for strategy_bt in run.backtests.values():
                pd.testing.assert_index_equal(strategy_bt.index, run.positions.index)
            first_equity = run.positions.index[run.positions.weight.eq(1)][0]
            self.assertAlmostEqual(bt.cost.loc[first_equity], self.config.cost)
            pd.testing.assert_series_equal(run.metrics.loc["JM 0/1"], performance(bt), check_names=False)
        with self.assertRaisesRegex(ValueError, "available return history"):
            compare_delays(self.daily, fitted, performance_start="1900-01-01")

    def test_calmar_and_daily_expected_shortfall(self):
        result = backtest(self.daily, pd.Series(1.0, index=self.daily.index))
        stats = performance(result)
        expected_calmar = 252 * result.excess_return.mean() / abs(result.drawdown.min())
        tail = result.net_return[result.net_return <= result.net_return.quantile(0.05)]
        self.assertAlmostEqual(stats["Calmar"], expected_calmar)
        self.assertAlmostEqual(stats["Daily ES (5%)"], tail.mean())

    def test_short_history_fails_before_model_fitting(self):
        with patch("src.walk_forward.online_signals") as estimator:
            with self.assertRaisesRegex(ValueError, "Insufficient history"):
                run_walk_forward(self.daily.iloc[:100], self.config)
            estimator.assert_not_called()

    def test_invalid_configuration_is_rejected(self):
        for kwargs in [{"penalties": (-1,)}, {"signal_lag": 0}, {"refit_months": 5}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                WalkForwardConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
