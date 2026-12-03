"""Feature definitions, regime identification and the no-look-ahead property."""

import numpy as np
import pandas as pd
import pytest

from src.features import compute_features
from src.market_frame import build_market_frame
from src.regimes import Regime

from tests.conftest import TEST_SCHEDULE


def test_constant_loss_gives_known_downside_deviation_and_sortino():
    excess = pd.Series(-0.01, index=pd.bdate_range("2020-01-01", periods=5))
    features = compute_features(excess, warmup=0)
    assert features["dd_log_10"].to_numpy() == pytest.approx(np.log(0.01))
    assert features["sortino_20"].to_numpy() == pytest.approx(-1.0)


def test_downside_deviation_uses_a_ten_session_half_life():
    # A 2% loss followed by a flat day. By the half-life definition the older
    # observation weighs 2**-0.1 against 1 for today's. Using span=10 or com=10
    # in place of halflife=10 gives a different value.
    excess = pd.Series([-0.02, 0.0], index=pd.bdate_range("2020-01-01", periods=2))
    older = 2**-0.1
    expected = np.sqrt(0.02**2 * older / (older + 1.0))
    assert compute_features(excess, warmup=0)["dd_log_10"].iloc[1] == pytest.approx(np.log(expected))


def test_regime_labels_ignore_future_data(daily):
    # Rewriting every return after the cut must not move any feature or label before it.
    cut = daily.index[1100]
    altered = daily.copy()
    altered.loc[altered.index > cut, ["asset_return", "excess_return"]] *= -3.0
    original = build_market_frame(daily, TEST_SCHEDULE)
    rewritten = build_market_frame(altered, TEST_SCHEDULE)
    pd.testing.assert_frame_equal(original.loc[:cut], rewritten.loc[:cut])
    assert not original.equals(rewritten)


def test_bull_label_marks_the_calm_high_return_state(frame, daily):
    # Swapped states would make the 0/1 rule invest in stress and sit out calm markets.
    returns = daily["asset_return"].reindex(frame.index)
    calm = returns.index.isin(daily.index[(np.arange(len(daily)) // 150) % 2 == 0])
    bull = frame["regime"].eq(Regime.BULL).to_numpy()
    assert returns[bull].mean() > returns[~bull].mean()
    assert calm[bull].mean() > 0.5 > calm[~bull].mean()
