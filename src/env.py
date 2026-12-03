"""The allocation MDP as a Gymnasium environment.

State: the paper's three features (standardized with training-span statistics),
the online regime label, and, in the full state, the drifted index weight and the
episode's drawdown. Market signals at decision date t are those computed at close
t - delay (`src.market_frame`). Action: an index weight from a fixed grid; the
rest earns the bill rate. Reward, in percent per session:

    100 * (net_return - cash_return - kappa * max(drawdown_after - drawdown_before, 0))

where net_return includes the trading cost (`src.backtest.trade_and_hold`). The
drawdown term charges each loss by how much it deepens the episode's drawdown,
when it happens; a penalty on the drawdown level would keep charging every
session spent under water, including the sessions of a recovery.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
import pandas as pd

from src.backtest import COST_PER_TURNOVER, trade_and_hold
from src.features import FEATURE_COLUMNS
from src.market_frame import EXECUTION_DELAY, Split, decision_dates, signals_at_decision

ACTION_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
REWARD_SCALE = 100.0  # percent units keep per-step rewards near 1 for the Q-network


class StateSet(StrEnum):
    """Which signals the agent observes (the state ablation)."""

    FEATURES = "features"
    LABEL = "label"
    FEATURES_LABEL = "features_label"
    FULL = "full"  # features, label, drifted weight and drawdown


@dataclass(frozen=True, slots=True)
class MdpConfig:
    """Everything about the MDP that an experiment may vary."""

    state: StateSet = StateSet.FULL
    kappa: float = 0.0
    action_levels: tuple[float, ...] = ACTION_LEVELS
    cost: float = COST_PER_TURNOVER


@dataclass(frozen=True, slots=True)
class FeatureScaler:
    """Feature means and standard deviations from the training span only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame, train: Split, delay: int = EXECUTION_DELAY) -> FeatureScaler:
        signals = signals_at_decision(frame, delay).loc[decision_dates(frame, train, delay)]
        features = signals[list(FEATURE_COLUMNS)].to_numpy()
        return cls(mean=features.mean(axis=0), std=features.std(axis=0))


@dataclass(frozen=True, slots=True)
class MarketPath:
    """What an episode steps through.

    `features` and `regime` hold n + 1 rows: the signal at each of the n decision
    dates and at the session after the last one, so the final step still returns
    a valid next observation. Returns hold the n realized sessions.
    """

    dates: pd.DatetimeIndex
    features: np.ndarray
    regime: np.ndarray
    asset_return: np.ndarray
    cash_return: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)


def market_path(
    frame: pd.DataFrame, split: Split, scaler: FeatureScaler, delay: int = EXECUTION_DELAY
) -> MarketPath:
    """Cut the observations and next-session returns for one split."""
    dates = decision_dates(frame, split, delay)
    positions = frame.index.get_indexer(dates)
    with_next = np.append(positions, positions[-1] + 1)
    signals = signals_at_decision(frame, delay).iloc[with_next]
    realized = frame.iloc[positions + 1]
    return MarketPath(
        dates=dates,
        features=((signals[list(FEATURE_COLUMNS)].to_numpy() - scaler.mean) / scaler.std).astype(np.float32),
        regime=signals["regime"].to_numpy(dtype=np.float32),
        asset_return=realized["asset_return"].to_numpy(),
        cash_return=realized["cash_return"].to_numpy(),
    )


class AllocationEnv(gym.Env):
    """Choose tomorrow's index weight each session.

    With `episode_length=None` an episode walks the whole path from its first
    date (evaluation). Otherwise each reset draws a random start and the episode
    is truncated after `episode_length` sessions (training).
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, path: MarketPath, mdp: MdpConfig, episode_length: int | None = None) -> None:
        if episode_length is not None and not 0 < episode_length <= len(path):
            raise ValueError(f"episode_length must be in 1..{len(path)}")
        self.path = path
        self.mdp = mdp
        self.episode_length = episode_length
        size = {
            StateSet.FEATURES: len(FEATURE_COLUMNS),
            StateSet.LABEL: 1,
            StateSet.FEATURES_LABEL: len(FEATURE_COLUMNS) + 1,
            StateSet.FULL: len(FEATURE_COLUMNS) + 3,
        }[mdp.state]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(mdp.action_levels))
        self._t = self._stop = 0
        self._drifted = self._drawdown = 0.0
        self._wealth = self._peak = 1.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if self.episode_length is None:
            self._t, self._stop = 0, len(self.path)
        else:
            self._t = int(self.np_random.integers(0, len(self.path) - self.episode_length + 1))
            self._stop = self._t + self.episode_length
        self._drifted, self._drawdown = 0.0, 0.0
        self._wealth, self._peak = 1.0, 1.0
        return self._observation(), {}

    def step(self, action: int):
        t = self._t
        target = self.mdp.action_levels[int(action)]
        trade = trade_and_hold(
            self._drifted, target, self.path.asset_return[t], self.path.cash_return[t], self.mdp.cost
        )
        self._wealth *= 1.0 + trade.net_return
        self._peak = max(self._peak, self._wealth)
        drawdown = 1.0 - self._wealth / self._peak
        deepening = max(drawdown - self._drawdown, 0.0)
        reward = REWARD_SCALE * (trade.net_return - self.path.cash_return[t] - self.mdp.kappa * deepening)
        self._drifted, self._drawdown = trade.drifted_weight, drawdown
        self._t += 1
        info = {"weight": target, "net_return": trade.net_return, "turnover": trade.turnover}
        return self._observation(), float(reward), False, self._t == self._stop, info

    def _observation(self) -> np.ndarray:
        t = self._t
        parts: list[Sequence[float]] = []
        if self.mdp.state in (StateSet.FEATURES, StateSet.FEATURES_LABEL, StateSet.FULL):
            parts.append(self.path.features[t])
        if self.mdp.state in (StateSet.LABEL, StateSet.FEATURES_LABEL, StateSet.FULL):
            parts.append([self.path.regime[t]])
        if self.mdp.state is StateSet.FULL:
            parts.append([self._drifted, self._drawdown])
        return np.concatenate(parts).astype(np.float32)


class Policy(Protocol):
    """Anything with Stable-Baselines3's `predict` signature."""

    def predict(self, observation: np.ndarray, deterministic: bool = ...) -> tuple[Any, Any]: ...


def rollout(policy: Policy, path: MarketPath, mdp: MdpConfig) -> pd.Series:
    """Target weights chosen by a deterministic policy over a whole path, by decision date."""
    env = AllocationEnv(path, mdp)
    observation, _ = env.reset()
    weights = []
    truncated = False
    while not truncated:
        action, _ = policy.predict(observation, deterministic=True)
        observation, _, _, truncated, info = env.step(int(action))
        weights.append(info["weight"])
    return pd.Series(weights, index=path.dates, name="weight")
