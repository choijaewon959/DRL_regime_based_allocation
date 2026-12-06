"""Summary columns of the multi-seed DQN rerun, checked against hand-computed values."""

import pandas as pd
import pytest

from src import walk_forward as wf
from src.walk_forward_dqn_seeds import METRICS, seed_table, summarize


def comparison(dqn_weights):
    dates = pd.bdate_range("2020-01-06", periods=4, name="date")
    excess = pd.Series([0.01, -0.02, 0.01, 0.0], index=dates)
    daily = pd.DataFrame({"cash_return": 0.0001, "excess_return": excess})
    weights = {"Buy and hold": [1, 1, 1, 1], "JM 0/1": [1, 1, 0, 0], "DQN": dqn_weights}
    backtests = {name: wf.backtest(daily, pd.Series(w, index=dates, dtype=float)) for name, w in weights.items()}
    return backtests, pd.DataFrame({name: wf.performance(bt) for name, bt in backtests.items()}).T


def test_summary_separates_costs_and_regime_weights():
    table = summarize(*comparison([0.5, 1.0, 0.5, 0.5]))
    dqn = table.loc["DQN"]
    # Before costs: 0.5 * 1% + 1.0 * (-2%) + 0.5 * 1% + 0.5 * 0% = -1% over four sessions.
    assert dqn["Excess return before costs per year"] == pytest.approx(252 * -0.01 / 4)
    # Two half-weight trades at 10 bp each; entering the first position is free.
    assert dqn["Trading cost per year"] == pytest.approx(252 * 0.001 / 4)
    assert dqn["Mean weight on JM bull days"] == pytest.approx(0.75)
    assert dqn["Mean weight on JM bear days"] == pytest.approx(0.5)
    assert table.loc["JM 0/1", ["Mean weight on JM bull days", "Mean weight on JM bear days"]].tolist() == [1, 0]
    assert table.loc["Buy and hold", "Trading cost per year"] == 0
    assert set(METRICS) <= set(table.columns)


def test_seed_table_lists_benchmarks_each_seed_and_their_mean():
    per_seed = {7: summarize(*comparison([0.5, 1.0, 0.5, 0.5])), 3: summarize(*comparison([1.0, 1.0, 1.0, 1.0]))}
    table = seed_table(per_seed)
    assert table.index.tolist() == ["Buy and hold", "JM 0/1", "DQN seed 3", "DQN seed 7", "DQN mean of 2 seeds"]
    pd.testing.assert_series_equal(table.loc["DQN seed 3"], table.loc["Buy and hold"], check_names=False)
    assert table.loc["DQN mean of 2 seeds", "Mean equity weight"] == pytest.approx((1.0 + 0.625) / 2)
