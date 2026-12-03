"""One row per session with realized returns, the paper's features and the online regime.

Also fixes the two timing rules every strategy shares: the chronological splits,
and what a decision at close t may know (signals computed at close t - delay).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from src.features import FEATURE_COLUMNS, compute_features
from src.regimes import RegimeSchedule, online_regimes

RETURN_COLUMNS = ("asset_return", "cash_return", "excess_return")
SIGNAL_COLUMNS = (*FEATURE_COLUMNS, "regime")
# A signal computed from data up to close t is traded at close t + 1. The same
# delay applies to the jump-model rules and to the agent's market observations.
EXECUTION_DELAY = 1


@dataclass(frozen=True, slots=True)
class Split:
    """A chronological span of realization dates, both ends inclusive."""

    name: str
    start: datetime
    end: datetime


# The plan's splits for Bloomberg history from 1989. Train starts at the first
# online regime label (2002-07-01 with this data), not at the nominal 2000.
TRAIN = Split("train", datetime(2000, 1, 1), datetime(2014, 12, 31))
VALIDATION = Split("validation", datetime(2015, 1, 1), datetime(2018, 12, 31))
TEST = Split("test", datetime(2019, 1, 1), datetime(2099, 12, 31))
SPLITS = (TRAIN, VALIDATION, TEST)


DEFAULT_SCHEDULE = RegimeSchedule()


def build_market_frame(daily: pd.DataFrame, schedule: RegimeSchedule = DEFAULT_SCHEDULE) -> pd.DataFrame:
    """Join returns, features and online regimes from the first labelled session on."""
    features = compute_features(daily["excess_return"])
    regimes = online_regimes(features, daily["excess_return"], schedule)
    columns = list(RETURN_COLUMNS)
    return daily[columns].join(features, how="inner").join(regimes[["regime"]], how="inner")


def signals_at_decision(frame: pd.DataFrame, delay: int = EXECUTION_DELAY) -> pd.DataFrame:
    """Signal columns known when trading at close t, i.e. computed at close t - delay."""
    return frame[list(SIGNAL_COLUMNS)].shift(delay)


def decision_dates(frame: pd.DataFrame, split: Split, delay: int = EXECUTION_DELAY) -> pd.DatetimeIndex:
    """Decision dates whose next-session return falls inside `split` and that have a signal."""
    index = pd.DatetimeIndex(frame.index)
    next_session = pd.Series(index, index=index).shift(-1)
    has_signal = pd.Series(range(len(index)), index=index) >= delay
    inside = next_session.ge(split.start) & next_session.le(split.end)
    return index[(inside & has_signal).to_numpy()]
