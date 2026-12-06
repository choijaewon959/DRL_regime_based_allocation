"""Fractional DQN allocation extending the notebook's walk-forward binary JM.

Two action meanings share one environment, reward and training setup: a target
equity weight, or an adjustment to the delayed JM weight. The JM results and
portfolio accounting are the notebook's own.
"""

from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from stable_baselines3 import DQN

from src import walk_forward as wf

FEATURES = ["downside_10", "sortino_20", "sortino_60"]
REPORT_METRICS = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar"]


class Actions(StrEnum):
    """What the five discrete actions mean."""

    WEIGHT = "weight"  # target equity weight
    JM_ADJUSTMENT = "jm_adjustment"  # change to the delayed JM weight, clipped to [0, 1]


ACTION_LEVELS = {
    Actions.WEIGHT: np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
    Actions.JM_ADJUSTMENT: np.array([-0.5, -0.25, 0.0, 0.25, 0.5]),
}
NETWORK = [32, 32]
LEARNING_RATE = 1e-4
BUFFER_SIZE = 50_000
GAMMA = 0.99


@dataclass(frozen=True)
class DqnConfig:
    """Training budget, reward shaping and action meaning for every semiannual fit.

    The 20,000-step setup this replaced kept Stable-Baselines3's 10,000-step
    target-network interval, so each fit synced its target only twice.
    `training_cost_multiplier` scales the trading cost in the training reward
    only; every backtest charges the real cost.
    """

    lookback_years: int = 8
    total_steps: int = 100_000
    episode_sessions: int = 252
    seed: int = 0
    actions: Actions = Actions.WEIGHT
    training_cost_multiplier: float = 5.0
    target_update_interval: int = 1_000
    learning_starts: int = 1_000
    exploration_fraction: float = 0.25

    def __post_init__(self):
        if min(self.lookback_years, self.total_steps, self.episode_sessions, self.target_update_interval) < 1:
            raise ValueError("Training lengths must be positive.")
        if self.training_cost_multiplier < 0 or not 0 < self.exploration_fraction <= 1:
            raise ValueError("Use a non-negative cost multiplier and an exploration fraction in (0, 1].")


def aligned_inputs(daily, fitted):
    """Date rows by realized return; retain pre-1990 history for DQN training."""
    lag = fitted.settings["config"]["signal_lag"]
    if lag != 2:
        raise ValueError("This extension uses the notebook's one-day delay (two-session shift).")
    frame = daily[["asset_return", "cash_return", "excess_return"]].join(
        fitted.features.reindex(daily.index).shift(lag))
    frame["bull"] = fitted.positions.weight.reindex(frame.index)
    frame["signal_date"] = pd.Series(daily.index, index=daily.index).shift(lag)
    frame.index = frame.index.as_unit(fitted.positions.index.unit)
    return frame


def training_window(frame, fitted, refit_date, config):
    """Use actual past monthly-selected labels; bootstrap only pre-1990 gaps.

    Monthly-selected labels begin in 1990. Earlier training rows use the cached
    online candidate labels for the lambda known at this refit. Once available,
    use the notebook's original monthly-selected labels without relabeling them.
    """
    known = fitted.selections.loc[(fitted.selections.month <= refit_date)
                                  & (fitted.selections.selection_date < refit_date)]
    if known.empty:
        raise ValueError("No past-only monthly lambda selection is available at this refit.")
    penalty = float(known.iloc[-1].penalty)
    lag = fitted.settings["config"]["signal_lag"]
    labels = fitted.signals[penalty].reindex(frame.index).shift(lag)
    history = frame.assign(bull=frame.bull.combine_first(labels))
    history = history.loc[(history.index >= refit_date - pd.DateOffset(years=config.lookback_years))
                          & (history.index < refit_date)].dropna(subset=FEATURES + ["bull"])
    if len(history) < config.episode_sessions:
        raise ValueError("Not enough pre-refit history to train the DQN.")
    return history, penalty


class DqnAllocationEnv(gym.Env):
    """Notebook accounting: additive target-change costs and free initial entry.

    State: three standardized delayed features, delayed bull indicator,
    previous target weight and portfolio drawdown. With scaler=None the input
    feature rows have already been standardized by their applicable past scaler.
    Reward: 100 * (weight * excess return - cost_multiplier * cost * turnover).
    """

    def __init__(self, frame, scaler=None, cost=0.001, episode_sessions=None,
                 actions=Actions.WEIGHT, cost_multiplier=1.0):
        super().__init__()
        if frame.empty or not np.isfinite(frame[FEATURES + ["bull", "asset_return", "cash_return"]]).all().all():
            raise ValueError("The environment needs finite aligned observations and returns.")
        if episode_sessions is not None and not 0 < episode_sessions <= len(frame):
            raise ValueError("Episode length must fit inside the training span.")
        features = scaler.transform(frame[FEATURES]) if scaler is not None else frame[FEATURES].to_numpy()
        self.market = np.column_stack([features, frame.bull]).astype(np.float32)
        self.asset, self.cash = frame.asset_return.to_numpy(), frame.cash_return.to_numpy()
        self.frame, self.cost, self.cost_multiplier = frame, cost, cost_multiplier
        self.episode_sessions = episode_sessions
        self.actions = Actions(actions)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTION_LEVELS[self.actions]))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        length = self.episode_sessions or len(self.frame)
        self.start = int(self.np_random.integers(0, len(self.frame) - length + 1)) if self.episode_sessions else 0
        self.t, self.stop = self.start, self.start + length
        self.weight = self.drawdown = 0.0
        self.wealth = self.peak = 1.0
        return self._observation(), {}

    def _observation(self):
        return np.r_[self.market[min(self.t, len(self.market) - 1)], self.weight, self.drawdown].astype(np.float32)

    def target(self, action):
        level = float(ACTION_LEVELS[self.actions][int(action)])
        if self.actions is Actions.WEIGHT:
            return level
        return float(np.clip(self.market[self.t, 3] + level, 0.0, 1.0))

    def step(self, action):
        return self.trade_to(self.target(action))

    def trade_to(self, target):
        turnover = 0.0 if self.t == self.start else abs(target - self.weight)
        net = self.cash[self.t] + target * (self.asset[self.t] - self.cash[self.t]) - self.cost * turnover
        self.wealth *= 1 + net
        self.peak = max(self.peak, self.wealth)
        drawdown = 1 - self.wealth / self.peak
        gross_excess = target * (self.asset[self.t] - self.cash[self.t])
        reward = 100 * (gross_excess - self.cost_multiplier * self.cost * turnover)
        self.weight, self.drawdown = target, drawdown
        self.t += 1
        terminated = self.t == len(self.frame)
        truncated = self.t == self.stop and not terminated
        return self._observation(), float(reward), terminated, truncated, {
            "weight": target, "net_return": net, "turnover": turnover,
            "gross_excess": gross_excess, "cost": self.cost * turnover,
        }


def refit_schedule(daily, fitted):
    """Activate each fresh DQN with the same two-session delay as its JM refit."""
    lag = fitted.settings["config"]["signal_lag"]
    dates = fitted.positions.index
    rows = []
    for refit in sorted(pd.to_datetime(fitted.refits.predict_start.unique())):
        if refit < dates[0]:
            continue
        position = daily.index.get_loc(refit) + lag
        if position < len(daily) and daily.index[position] <= dates[-1]:
            rows.append({"refit_date": refit, "first_return": daily.index[position]})
    schedule = pd.DataFrame(rows)
    if schedule.empty or schedule.iloc[0].refit_date != dates[0]:
        raise ValueError("Start evaluation at the notebook's initial January JM refit.")
    schedule["last_return"] = schedule.first_return.shift(-1).map(
        lambda date: daily.index[daily.index.get_loc(date) - 1] if pd.notna(date) else dates[-1])
    return schedule


def fit_policy(history, penalty, refit_date, cost, config, folder):
    """Fixed-budget fresh fit on past data; no test-period checkpoint selection."""
    folder.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler().fit(history[FEATURES])
    identity = {
        "config": asdict(config), "cost": cost, "bootstrap_lambda": penalty,
        "action_levels": ACTION_LEVELS[config.actions].tolist(),
        "history_sha256": sha256(pd.util.hash_pandas_object(history, index=True).values.tobytes()).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes() + Path(wf.__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("stable-baselines3", "torch", "gymnasium", "numpy", "pandas", "scikit-learn")},
        "network": NETWORK, "learning_rate": LEARNING_RATE, "gamma": GAMMA, "buffer_size": BUFFER_SIZE,
    }
    summary_path = folder / "fit.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["identity"] != identity or not (folder / "model.zip").exists():
            raise ValueError(f"Changed or incomplete DQN fit at {folder}; use a new output directory.")
    else:
        env = DqnAllocationEnv(history, scaler, cost, config.episode_sessions,
                               config.actions, config.training_cost_multiplier)
        model = DQN("MlpPolicy", env, learning_rate=LEARNING_RATE, buffer_size=BUFFER_SIZE, gamma=GAMMA,
                    target_update_interval=config.target_update_interval,
                    learning_starts=config.learning_starts, exploration_fraction=config.exploration_fraction,
                    policy_kwargs={"net_arch": NETWORK}, seed=config.seed, device="cpu")
        model.learn(total_timesteps=config.total_steps)
        model.save(folder / "model.zip")
        summary = {"identity": identity, "refit_date": str(refit_date.date()),
                   "train_start": str(history.index[0].date()), "train_end": str(history.index[-1].date()),
                   "train_sessions": len(history), "scaler_mean": scaler.mean_.tolist(),
                   "scaler_scale": scaler.scale_.tolist()}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return scaler, summary


def replay_walk_forward(frame, schedule, cost, actions=Actions.WEIGHT, loader=None):
    """Switch frozen policies while carrying holdings, wealth and drawdown continuously.

    Hold Treasury bills until the first policy is deployed.
    """
    loader = loader or (lambda path: DQN.load(path, device="cpu"))
    env = DqnAllocationEnv(frame, cost=cost, actions=actions)
    observation, _ = env.reset()
    deployments = schedule.set_index("first_return").model_path.to_dict()
    policy, weights, returns = None, [], []
    for date in frame.index:
        if date in deployments:
            policy = loader(deployments[date])
        if policy is None:
            observation, _, _, _, info = env.trade_to(0.0)
        else:
            action = int(np.asarray(policy.predict(observation, deterministic=True)[0]).item())
            observation, _, _, _, info = env.step(action)
        weights.append(info["weight"])
        returns.append(info["net_return"])
    backtest = wf.backtest(frame, pd.Series(weights, index=frame.index), cost)
    np.testing.assert_allclose(backtest.net_return, returns, rtol=0, atol=1e-14)
    return backtest


def compare_dqn(daily, fitted, output_dir, config=None):
    """Extend the unchanged JM backtest with causal semiannual DQN sizing."""
    config = config or DqnConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    frame = aligned_inputs(daily, fitted)
    schedule = refit_schedule(daily, fitted)
    test = frame.loc[fitted.positions.index].copy()
    cost = fitted.settings["config"]["cost"]
    audits = []
    for i, row in schedule.iterrows():
        history, penalty = training_window(frame, fitted, row.refit_date, config)
        folder = output / "models" / str(row.refit_date.date())
        scaler, fit = fit_policy(history, penalty, row.refit_date, cost, config, folder)
        interval = test.loc[row.first_return:row.last_return]
        test.loc[interval.index, FEATURES] = scaler.transform(interval[FEATURES])
        schedule.loc[i, "model_path"] = str(folder / "model.zip")
        audits.append({"refit_date": row.refit_date, "train_start": fit["train_start"],
                       "train_end": fit["train_end"], "train_sessions": fit["train_sessions"],
                       "bootstrap_lambda": penalty, "bootstrap_sessions": int(frame.bull.reindex(history.index).isna().sum()),
                       "first_return": row.first_return,
                       "last_return": row.last_return})
        print(f"DQN refit {i + 1}/{len(schedule)}: {row.refit_date.date()}; "
              f"train {fit['train_start']}–{fit['train_end']}", flush=True)
    backtests = {
        "Buy and hold": wf.backtest(test, pd.Series(1.0, index=test.index), cost),
        "JM 0/1": wf.backtest(test, test.bull, cost),
        "DQN": replay_walk_forward(test, schedule, cost, config.actions),
        "US 3-month Treasury": wf.backtest(test, pd.Series(0.0, index=test.index), cost),
    }
    # Reproduce the original notebook's entire period, rather than resetting later.
    for name in ("Buy and hold", "JM 0/1"):
        # Pandas may retain a different timestamp resolution for each original
        # strategy. Verify dates before restoring that strategy's exact index.
        pd.testing.assert_index_equal(backtests[name].index.as_unit("ns"),
                                      fitted.backtests[name].index.as_unit("ns"))
        backtests[name].index = fitted.backtests[name].index.copy()
        pd.testing.assert_frame_equal(backtests[name], fitted.backtests[name])
    metrics = pd.DataFrame({name: wf.performance(bt) for name, bt in backtests.items()}).T
    audit = pd.DataFrame(audits)
    settings = {"config": asdict(config), "test_start": str(test.index[0].date()),
                "test_end": str(test.index[-1].date()), "test_sessions": len(test), "refits": len(audit),
                "jm_source": fitted.settings, "state": FEATURES + ["bull", "previous_weight", "drawdown"],
                "actions": config.actions.value, "action_levels": ACTION_LEVELS[config.actions].tolist(),
                "policy_selection": "Final checkpoint after a fixed training budget; no out-of-sample tuning",
                "training_regimes": "Original monthly-selected JM labels from 1990 onward; pre-1990 gaps use cached online labels for the lambda known at the refit",
                "deployment_regimes": "Unchanged monthly-selected delayed JM bull indicator",
                "strategy_selection": "Training cost multiplier and action meaning chosen on 1990–2006 only",
                "refit_timing": "JM January/July refit dates; train strictly before refit, first return two sessions later",
                "continuity": "Carry wealth, drawdown and target weight across refits; charge turnover at boundaries",
                "reward": "100 * (target equity weight * simple excess return - multiplier * transaction cost)"}
    metrics.to_csv(output / "metrics.csv")
    audit.to_csv(output / "refits.csv", index=False)
    pd.concat(backtests, names=["strategy", "date"]).to_csv(output / "backtest.csv")
    test[FEATURES + ["bull", "signal_date"]].to_csv(output / "observations.csv")
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return {"metrics": metrics, "backtests": backtests, "refits": audit, "settings": settings}
