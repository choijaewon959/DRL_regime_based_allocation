"""Period, deviation and significance tables of the two-design DQN study."""

import numpy as np
import pandas as pd
import pytest

from src import walk_forward as wf
from src.walk_forward_dqn_seeds import (
    METRICS, deviation_table, metric_table, period_slice, seed_summary, sharpe_gap_test)


def backtests(dqn_weights):
    dates = pd.bdate_range("2006-12-26", periods=6, name="date")
    excess = pd.Series([0.01, -0.02, 0.01, 0.0, 0.02, -0.01], index=dates)
    daily = pd.DataFrame({"cash_return": 0.0001, "excess_return": excess})
    weights = {"Buy and hold": [1] * 6, "JM 0/1": [1, 1, 0, 0, 1, 1], "DQN": dqn_weights}
    return {name: wf.backtest(daily, pd.Series(w, index=dates, dtype=float)) for name, w in weights.items()}


def test_period_slice_restarts_wealth_and_drawdown():
    bt = backtests([1] * 6)["Buy and hold"]
    part = period_slice(bt, "2007", "2007")
    assert part.index[0] == pd.Timestamp("2007-01-01")
    assert part.equity.iloc[0] == pytest.approx(1 + bt.net_return.loc["2007-01-01"])
    assert part.drawdown.iloc[0] == 0


def test_deviation_table_counts_days_away_from_jm_and_splits_the_gap_by_regime():
    runs = backtests([1, 1, 0.5, 0, 1, 0.75])
    row = deviation_table(runs["JM 0/1"], {("DQN", 0): runs["DQN"]}).iloc[0]
    assert row["Days away from JM"] == pytest.approx(2 / 6)
    assert row["Bull days away from JM"] == pytest.approx(1 / 4)
    assert row["Bear days away from JM"] == pytest.approx(1 / 2)
    assert row["Mean weight on bear days"] == pytest.approx(0.25)
    assert row["from bull days"] + row["from bear days"] == pytest.approx(row["Return gap vs JM per year"])
    # Bear day 3 holds 0.5 of a +1% excess return after paying 0.05% to buy in.
    gap = runs["DQN"].excess_return - runs["JM 0/1"].excess_return
    assert row["from bear days"] == pytest.approx(252 * gap.iloc[2:4].sum() / 6)


def test_seed_summary_averages_seeds_and_keeps_the_sharpe_range():
    runs = backtests([1, 1, 0.5, 0, 1, 0.75])
    dqn = {("DQN", 0): runs["DQN"], ("DQN", 1): runs["Buy and hold"]}
    metrics = metric_table({"JM 0/1": runs["JM 0/1"]}, dqn)
    summary = seed_summary(metrics).loc["1990–2023"]
    seeds = metrics[(metrics.strategy == "DQN") & (metrics.period == "1990–2023")]
    assert summary.loc["DQN", "Sharpe"] == pytest.approx(seeds.Sharpe.mean())
    assert summary.loc["DQN", ["Sharpe min", "Sharpe max"]].tolist() == [seeds.Sharpe.min(), seeds.Sharpe.max()]
    assert summary.loc["DQN", "Seeds"] == 2 and summary.loc["JM 0/1", "Seeds"] == 0
    assert set(METRICS) <= set(summary.columns)


def test_sharpe_gap_test_finds_no_gap_for_jm_itself_and_a_clear_gap_for_noise():
    rng = np.random.default_rng(1)
    jm = pd.Series(rng.normal(0.0005, 0.01, 2_000))
    cash = pd.Series(0.0, index=jm.index)
    gap, p = sharpe_gap_test(jm, pd.DataFrame({0: jm, 1: jm}), cash, samples=200)
    assert gap == pytest.approx(0) and p == 1
    worse = pd.DataFrame({0: jm - 0.001, 1: jm - 0.001})
    gap, p = sharpe_gap_test(jm, worse, cash, samples=200)
    assert gap < 0 and p < 0.01


def test_bootstrap_statistic_matches_reported_sharpe_with_time_varying_cash():
    dates = pd.bdate_range("2000-01-03", periods=100)
    rng = np.random.default_rng(7)
    daily = pd.DataFrame({"cash_return": rng.uniform(0.0, 0.003, len(dates)),
                          "excess_return": rng.normal(0.001, 0.01, len(dates))}, index=dates)
    jm = wf.backtest(daily, pd.Series((np.arange(len(dates)) // 10) % 2, index=dates))
    runs = [wf.backtest(daily, pd.Series(weight, index=dates)) for weight in (0.25, 0.75)]
    excess = pd.DataFrame({i: bt.excess_return for i, bt in enumerate(runs)})
    gap, _ = sharpe_gap_test(jm.excess_return, excess, daily.cash_return, samples=20)
    expected = np.mean([wf.performance(bt).Sharpe for bt in runs]) - wf.performance(jm).Sharpe
    assert gap == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="identical date indices"):
        sharpe_gap_test(jm.excess_return, excess.iloc[::-1], daily.cash_return, samples=20)
