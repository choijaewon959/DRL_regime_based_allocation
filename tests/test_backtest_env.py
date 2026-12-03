"""Accounting worked by hand, baseline timing, and parity between the environment and the backtest."""

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from src.backtest import (
    backtest,
    buy_and_hold,
    compute_metrics,
    fractional_rule,
    jm_binary,
)
from src.env import (
    AllocationEnv,
    FeatureScaler,
    MdpConfig,
    StateSet,
    market_path,
    rollout,
)
from src.market_frame import TRAIN, Split, decision_dates, signals_at_decision
from src.regimes import Regime

DATES = pd.bdate_range("2024-01-01", periods=4)


def test_drift_turnover_and_costs_worked_by_hand():
    returns = pd.DataFrame(
        {"asset_return": [0.0, 0.10, -0.05, 0.02], "cash_return": [0.0, 0.001, 0.001, 0.001]}, index=DATES
    )
    result = backtest(pd.Series([0.5, 0.5, 1.0], index=DATES[:3]), returns, cost=0.001)
    # Day 1: buy 50% from cash (cost 0.0005), gross 0.5*0.10 + 0.5*0.001 = 0.0505.
    # Day 2: drifted weight 0.55/1.0505 = 0.52356; trade back to 0.5.
    # Day 3: drifted 0.5*0.95/(1 - 0.0245) = 0.48693; trade to 1.0.
    assert result["turnover"].to_numpy() == pytest.approx([0.5, 0.55 / 1.0505 - 0.5, 1 - 0.475 / 0.9755], abs=1e-9)
    assert result["net_return"].iloc[0] == pytest.approx(0.9995 * 1.0505 - 1)
    assert result["net_return"].iloc[1] == pytest.approx((1 - 0.001 * 0.02356) * 0.9755 - 1, abs=1e-6)
    assert list(result.index) == list(DATES[1:])


def test_zero_exposure_earns_cash_and_never_trades():
    returns = pd.DataFrame({"asset_return": [0.0, -0.3, 0.2, 0.1], "cash_return": [0.0, 0.001, 0.002, 0.001]}, index=DATES)
    result = backtest(pd.Series(0.0, index=DATES[:3]), returns)
    assert result["net_return"].tolist() == pytest.approx([0.001, 0.002, 0.001])
    assert result["turnover"].sum() == 0
    assert (result["excess_return"] == 0.0).all()
    assert compute_metrics(result).sharpe == 0.0
    assert compute_metrics(result).max_drawdown == 0


def test_metrics_drawdown_counts_from_the_starting_wealth():
    returns = pd.DataFrame({"asset_return": [0.0, -0.10, 0.05, 0.10], "cash_return": 0.0}, index=DATES)
    metrics = compute_metrics(backtest(pd.Series(1.0, index=DATES[:3]), returns, cost=0.0))
    assert metrics.max_drawdown == pytest.approx(0.10)
    assert metrics.total_return == pytest.approx(0.9 * 1.05 * 1.1 - 1)


def test_jump_model_rules_trade_on_the_previous_sessions_label():
    regime = [Regime.BULL] * 12 + [Regime.BEAR] * 3
    frame = pd.DataFrame({"regime": regime, "dd_log_10": 0.0, "sortino_20": 0.0, "sortino_60": 0.0},
                         index=pd.bdate_range("2024-01-01", periods=15))
    signals = signals_at_decision(frame, delay=1)
    binary = jm_binary(signals)
    assert np.isnan(binary.iloc[0])
    assert binary.iloc[12] == 1.0  # the first bear label is traded one session later
    assert binary.iloc[13] == 0.0
    # Trailing 10-session bull share 9/10 and 8/10 snap to 100% and 75%.
    assert fractional_rule(signals).iloc[13:].tolist() == [1.0, 0.75]


@pytest.fixture(scope="module")
def train_path(frame):
    return market_path(frame, TRAIN, FeatureScaler.fit(frame, TRAIN))


class ConstantPolicy:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, observation, deterministic=True):
        return self.action, None


class FollowLabelPolicy:
    """All in when the observed (lagged) label is bull, all out otherwise."""

    def predict(self, observation, deterministic=True):
        return (4 if observation[3] == Regime.BULL else 0), None


@pytest.mark.parametrize("state", list(StateSet), ids=str)
def test_environment_passes_the_gymnasium_checker(train_path, state):
    check_env(AllocationEnv(train_path, MdpConfig(state=state), episode_length=50), skip_render_check=True)


@pytest.mark.parametrize(
    ("policy", "baseline"),
    [(ConstantPolicy(4), "buy_and_hold"), (FollowLabelPolicy(), "jm_binary")],
    ids=["always-100%", "follow-label"],
)
def test_environment_reproduces_the_baseline_backtests(frame, train_path, policy, baseline):
    # Same dates, same delay and same accounting through two separate code paths.
    spec = MdpConfig(state=StateSet.FULL, kappa=0.0)
    env = AllocationEnv(train_path, spec)
    observation, _ = env.reset()
    rewards, truncated = [], False
    while not truncated:
        action, _ = policy.predict(observation)
        observation, reward, _, truncated, _ = env.step(action)
        rewards.append(reward / 100)
    dates = decision_dates(frame, TRAIN)
    signals = signals_at_decision(frame).loc[dates]
    weights = buy_and_hold(dates) if baseline == "buy_and_hold" else jm_binary(signals)
    expected = backtest(weights, frame)
    assert np.allclose(rewards, expected["excess_return"].to_numpy(), atol=1e-12)
    chosen = rollout(policy, train_path, spec)
    assert chosen.index.equals(dates) and np.array_equal(chosen.to_numpy(), weights.to_numpy())


def test_zero_exposure_earns_zero_reward_whatever_kappa(train_path):
    env = AllocationEnv(train_path, MdpConfig(kappa=5.0), episode_length=100)
    env.reset(seed=3)
    rewards = [env.step(0)[1] for _ in range(100)]
    assert rewards == pytest.approx([0.0] * 100, abs=1e-12)


def test_drawdown_penalty_charges_only_the_deepening_worked_by_hand():
    dates = pd.bdate_range("2024-01-01", periods=4)
    frame = pd.DataFrame({"asset_return": [0.0, -0.10, -0.10, 0.05], "cash_return": 0.0,
                          "regime": 0.0, "dd_log_10": [0.0, 1.0, 2.0, 3.0], "sortino_20": 0.0, "sortino_60": 0.0},
                         index=dates)
    split = Split("all", dates[0], dates[-1])
    path = market_path(frame, split, FeatureScaler(np.zeros(3), np.ones(3)), delay=0)
    env = AllocationEnv(path, MdpConfig(kappa=2.0, cost=0.0))
    env.reset()
    rewards = [env.step(4)[1] for _ in range(3)]
    # Drawdown goes 0 -> 10% -> 19% -> 14.95%: penalties 2*0.10 and 2*0.09, none on the recovery.
    assert rewards == pytest.approx([100 * (-0.10 - 0.20), 100 * (-0.10 - 0.18), 100 * 0.05])


def test_scaler_uses_training_rows_only(frame):
    train = Split("train", frame.index[0], frame.index[300])
    altered = frame.copy()
    altered.loc[altered.index > train.end, ["dd_log_10", "sortino_20", "sortino_60"]] = 1e6
    original = FeatureScaler.fit(frame, train)
    shifted = FeatureScaler.fit(altered, train)
    assert np.array_equal(shifted.mean, original.mean) and np.array_equal(shifted.std, original.std)
