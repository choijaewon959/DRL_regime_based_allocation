"""Online two-state regimes from the official `jumpmodels` package.

At each refit date (the first session on or after 1 January and 1 July) the jump
model is refit on the most recent 3,000 feature rows before that date. Clipping and
standardization are fit on the same window. Labels for the sessions up to the next
refit come from `predict_online`, run over the window followed by those sessions:
the label of each session uses only rows up to that session. The package sorts
states by cumulative return in the window, so state 0 is always the bull regime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

JUMP_PENALTY = 50.0  # the plan's fixed lambda; no penalty cross-validation
WINDOW_SESSIONS = 3000  # about 12 years of sessions per fit
REFIT_MONTHS = (1, 7)  # refit every six months
CLIP_STDS = 3.0  # winsorize each feature at 3 window standard deviations, as the package examples do
MODEL_SEED = 0  # k-means++ initialization of the jump model


class Regime(IntEnum):
    """Jump-model state, in the package's cumulative-return order."""

    BULL = 0
    BEAR = 1


@dataclass(frozen=True, slots=True)
class RegimeSchedule:
    """How often and on how much history the jump model is refit."""

    window: int = WINDOW_SESSIONS
    refit_months: tuple[int, ...] = REFIT_MONTHS
    jump_penalty: float = JUMP_PENALTY


def refit_positions(index: pd.DatetimeIndex, schedule: RegimeSchedule) -> list[int]:
    """Row positions of refit dates that have a full window of earlier rows.

    Refit dates depend only on the calendar and the data start, so truncating
    the data later never moves an earlier refit.
    """
    months = pd.Series(index.year * 12 + index.month, index=index)
    first_session = months.ne(months.shift()).to_numpy()
    is_refit = first_session & index.month.isin(schedule.refit_months)
    return [int(pos) for pos in is_refit.nonzero()[0] if pos >= schedule.window]


def online_regimes(
    features: pd.DataFrame,
    excess: pd.Series,
    schedule: RegimeSchedule = RegimeSchedule(),
) -> pd.DataFrame:
    """Label every session after the first refit date with its online regime.

    Args:
        features: Feature rows by date (see `src.features`).
        excess: Excess returns on the same dates; used only to order the states.
        schedule: Window length, refit months and jump penalty.

    Returns:
        Columns `regime` (a `Regime` value) and `fit_date` (the refit the label
        came from), starting at the first refit date.
    """
    excess = excess.reindex(features.index)
    starts = refit_positions(pd.DatetimeIndex(features.index), schedule)
    blocks = []
    for start, stop in zip(starts, [*starts[1:], len(features)]):
        window = features.iloc[start - schedule.window : start]
        block = features.iloc[start:stop]
        clipper = DataClipperStd(mul=CLIP_STDS).fit(window)
        scaler = StandardScalerPD().fit(clipper.transform(window))
        scaled_window = scaler.transform(clipper.transform(window))
        scaled_block = scaler.transform(clipper.transform(block))
        model = JumpModel(n_components=len(Regime), jump_penalty=schedule.jump_penalty, random_state=MODEL_SEED)
        model.fit(scaled_window, ret_ser=excess.iloc[start - schedule.window : start], sort_by="cumret")
        online = model.predict_online(pd.concat([scaled_window, scaled_block]))
        labels = pd.Series(online, index=window.index.append(block.index)).iloc[len(window) :]
        blocks.append(pd.DataFrame({"regime": labels.astype(int), "fit_date": features.index[start]}))
    if not blocks:
        raise ValueError(f"No eligible regime refit after the {schedule.window}-session warm-up.")
    return pd.concat(blocks)
