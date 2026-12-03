"""Synthetic market data shared by the pipeline tests. No licensed data is read."""

import numpy as np
import pandas as pd
import pytest

from src.market_frame import build_market_frame
from src.regimes import RegimeSchedule

# Small enough for fast refits, long enough for several calm/stress cycles.
SYNTHETIC_SESSIONS = 1400
TEST_SCHEDULE = RegimeSchedule(window=400, refit_months=tuple(range(1, 13)))


def synthetic_daily(seed: int = 7, sessions: int = SYNTHETIC_SESSIONS) -> pd.DataFrame:
    """Alternating calm (positive drift, low vol) and stress (negative drift, high vol) blocks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=sessions)
    stress = (np.arange(sessions) // 150) % 2 == 1
    asset = np.where(stress, rng.normal(-0.002, 0.02, sessions), rng.normal(0.0008, 0.007, sessions))
    cash = np.full(sessions, 0.0001)
    return pd.DataFrame(
        {"asset_return": asset, "cash_return": cash, "excess_return": asset - cash},
        index=pd.DatetimeIndex(dates, name="date"),
    )


@pytest.fixture(scope="session")
def daily() -> pd.DataFrame:
    return synthetic_daily()


@pytest.fixture(scope="session")
def frame(daily) -> pd.DataFrame:
    return build_market_frame(daily, TEST_SCHEDULE)
