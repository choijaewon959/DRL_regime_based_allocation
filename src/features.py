"""The paper's three regime features, computed causally from daily excess returns.

Shu, Yu and Mulvey (2024) describe each session by an exponentially weighted
downside deviation (10-session half-life, log scale) and two Sortino ratios
(20- and 60-session half-lives). Each value at date t uses returns up to and
including t, so a feature never sees the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DD_HALFLIFE = 10
SORTINO_HALFLIVES = (20, 60)
DD_LOG = f"dd_log_{DD_HALFLIFE}"
FEATURE_COLUMNS = (DD_LOG, *(f"sortino_{halflife}" for halflife in SORTINO_HALFLIVES))
# Two half-lives of the slowest average: before that the 60-session EWM rests on a
# handful of returns, so those rows are dropped rather than fed to the regime model.
WARMUP_SESSIONS = 2 * max(SORTINO_HALFLIVES)


class FeatureError(ValueError):
    """Features are not finite after warm-up, usually too little or degenerate data."""


def ewm_downside_deviation(excess: pd.Series, halflife: int) -> pd.Series:
    """Square root of the exponentially weighted mean of squared negative returns."""
    downside = excess.clip(upper=0.0)
    return np.sqrt(downside.pow(2).ewm(halflife=halflife).mean())


def compute_features(excess: pd.Series, warmup: int = WARMUP_SESSIONS) -> pd.DataFrame:
    """Return the three features by date, dropping the first `warmup` sessions.

    Raises:
        FeatureError: If any kept value is not finite, for example a window with
            no negative return (zero downside deviation).
    """
    columns = {DD_LOG: np.log(ewm_downside_deviation(excess, DD_HALFLIFE))}
    for halflife in SORTINO_HALFLIVES:
        mean = excess.ewm(halflife=halflife).mean()
        columns[f"sortino_{halflife}"] = mean / ewm_downside_deviation(excess, halflife)
    features = pd.DataFrame(columns).iloc[warmup:]
    if not np.isfinite(features.to_numpy()).all():
        raise FeatureError("Non-finite features after warm-up; check the return series.")
    return features
