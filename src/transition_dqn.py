"""Learn equity weights only when a past-fitted JM uncertainty gate is active."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import DQN
import torch

from src import walk_forward as wf
from src import walk_forward_dqn as base


def aligned_transition_inputs(daily, fitted, margins):
    """Align the margin with the same delayed signal and lambda as the JM label."""
    frame = base.aligned_inputs(daily, fitted)
    candidates = margins.reindex(daily.index).shift(fitted.settings['config']['signal_lag'])
    candidates.index = frame.index
    frame['cost_margin'] = np.nan
    penalties = fitted.positions.penalty.reindex(frame.index)
    for penalty in candidates:
        frame[f'margin_lambda_{penalty:g}'] = candidates[penalty]
        mask = penalties.eq(penalty)
        frame.loc[mask, 'cost_margin'] = candidates.loc[mask, penalty]
    startup = frame.index.isin(fitted.positions.index) & penalties.isna()
    frame.loc[startup, 'cost_margin'] = 0.
    if frame.loc[penalties.notna(), 'cost_margin'].isna().any():
        raise ValueError('Missing margin for the selected delayed lambda.')
    return frame


def gated_training_window(frame, fitted, date, config, quantile):
    if not 0 < quantile < 1:
        raise ValueError('The uncertainty quantile must be between zero and one.')
    history, penalty = base.training_window(frame, fitted, date, config)
    history['cost_margin'] = history.cost_margin.combine_first(history[f'margin_lambda_{penalty:g}'])
    history = history.drop(columns=[name for name in history if name.startswith('margin_lambda_')])
    if not np.isfinite(history.cost_margin).all():
        raise ValueError('The full past training window must have finite cost margins.')
    cutoff = float(history.cost_margin.abs().quantile(quantile))
    history['uncertain'] = history.cost_margin.abs().le(cutoff)
    return history, penalty, cutoff


class TransitionEnv(base.DqnAllocationEnv):
    """Stable days force JM; eligible days execute the DQN's selected action.

    All five actions have identical effects on stable days. The gate flag is
    observed, so this is a valid MDP with redundant actions in stable states.
    Rewards and elapsed sessions are retained on every day; no compressed-time
    or uncertain-days-only portfolio accounting is used.
    """

    def __init__(self, frame, scaler=None, cost=.001, episode_sessions=None):
        if not frame.uncertain.isin([False, True]).all() or not frame.bull.isin([0, 1]).all():
            raise ValueError('Gate and JM weights must be binary.')
        self.eligible = frame.uncertain.to_numpy(dtype=bool)
        super().__init__(frame, scaler, cost, episode_sessions)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)

    def _observation(self):
        gate = self.eligible[min(self.t, len(self.eligible) - 1)]
        return np.r_[super()._observation(), float(gate)].astype(np.float32)

    def step(self, action, *, force_cash=False):
        gate = bool(self.eligible[self.t])
        if force_cash:
            action = 0
        elif not gate:
            action = int(self.market[self.t, 3]) * (len(base.ACTIONS) - 1)
        observation, reward, terminal, truncated, info = super().step(action)
        info['uncertain'] = gate
        return observation, reward, terminal, truncated, info


def _fit(history, penalty, cutoff, date, cost, config, quantile, folder):
    folder.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler().fit(history[base.FEATURES])
    code = b''.join(Path(path).read_bytes() for path in (__file__, base.__file__, wf.__file__))
    identity = {'config': asdict(config), 'quantile': quantile, 'cutoff': cutoff,
                'bootstrap_lambda': penalty, 'cost': cost, 'actions': base.ACTIONS.tolist(),
                'history_sha256': sha256(pd.util.hash_pandas_object(history, index=True).values.tobytes()).hexdigest(),
                'code_sha256': sha256(code).hexdigest(),
                'versions': {name: version(name) for name in ('stable-baselines3', 'torch', 'gymnasium', 'numpy', 'pandas', 'scikit-learn')}}
    path = folder / 'fit.json'
    if path.exists():
        summary = json.loads(path.read_text())
        if summary['identity'] != identity or not (folder / 'model.zip').exists():
            raise ValueError(f'Changed or incomplete transition fit at {folder}; use a fresh output directory.')
    else:
        env = TransitionEnv(history, scaler, cost, config.episode_sessions)
        model = DQN('MlpPolicy', env, learning_rate=1e-4, buffer_size=50_000,
                    gamma=.99, policy_kwargs={'net_arch': [32, 32]}, seed=config.seed, device='cpu')
        model.learn(total_timesteps=config.total_steps)
        model.save(folder / 'model.zip')
        summary = {'identity': identity, 'refit_date': str(date.date()),
                   'train_start': str(history.index[0].date()), 'train_end': str(history.index[-1].date()),
                   'train_sessions': len(history), 'train_eligible': int(history.uncertain.sum()),
                   'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist()}
        path.write_text(json.dumps(summary, indent=2) + '\n')
    return scaler, summary


def replay_transition(frame, schedule, cost, loader=None):
    loader = loader or (lambda path: DQN.load(path, device='cpu'))
    env = TransitionEnv(frame, cost=cost)
    observation, _ = env.reset()
    deployments = schedule.set_index('first_return').model_path.to_dict()
    policy, weights = None, []
    realized = []
    for date in frame.index:
        if date in deployments:
            policy = loader(deployments[date])
        gate = bool(frame.loc[date, 'uncertain'])
        action = (int(np.asarray(policy.predict(observation, deterministic=True)[0]).item())
                  if policy is not None and gate else 0)
        observation, _, _, _, info = env.step(action, force_cash=policy is None)
        weights.append(info['weight']); realized.append(info['net_return'])
    backtest = wf.backtest(frame, pd.Series(weights, index=frame.index), cost)
    np.testing.assert_allclose(backtest.net_return, realized, rtol=0, atol=1e-14)
    active = frame.index >= schedule.first_return.iloc[0]
    stable = active & ~frame.uncertain
    np.testing.assert_array_equal(backtest.loc[stable, 'weight'], frame.loc[stable, 'bull'])
    return backtest


def compare_transition_dqn(daily, fitted, daily_dqn, margins, output_dir, config=None, quantile=.2):
    config = config or base.DqnConfig()
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    frame = aligned_transition_inputs(daily, fitted, margins)
    test = frame.loc[fitted.positions.index].copy()
    test['uncertain'] = False
    test['cutoff'] = np.nan
    schedule = base.refit_schedule(daily, fitted)
    cost = fitted.settings['config']['cost']
    audits = []
    for i, row in schedule.iterrows():
        history, penalty, cutoff = gated_training_window(frame, fitted, row.refit_date, config, quantile)
        folder = output / 'models' / str(row.refit_date.date())
        scaler, fit = _fit(history, penalty, cutoff, row.refit_date, cost, config, quantile, folder)
        interval = test.loc[row.first_return:row.last_return]
        test.loc[interval.index, base.FEATURES] = scaler.transform(interval[base.FEATURES])
        test.loc[interval.index, 'uncertain'] = interval.cost_margin.abs().le(cutoff)
        test.loc[interval.index, 'cutoff'] = cutoff
        schedule.loc[i, 'model_path'] = str(folder / 'model.zip')
        audits.append({**{key: fit[key] for key in ('train_start', 'train_end', 'train_sessions', 'train_eligible')},
                       'refit_date': row.refit_date, 'bootstrap_lambda': penalty, 'cutoff': cutoff,
                       'first_return': row.first_return, 'last_return': row.last_return,
                       'test_eligible': int(test.loc[interval.index, 'uncertain'].sum())})
        print(f'Transition DQN refit {i+1}/{len(schedule)}: {row.refit_date.date()}; cutoff={cutoff:.4g}', flush=True)
    backtests = {name: daily_dqn['backtests'][name] for name in ('Buy and hold', 'JM 0/1', 'US 3-month Treasury')}
    for name in ('Buy and hold', 'JM 0/1'):
        pd.testing.assert_frame_equal(backtests[name], fitted.backtests[name])
    backtests['DQN: daily allocation'] = daily_dqn['backtests']['DQN']
    backtests['JM + transition DQN'] = replay_transition(test, schedule, cost)
    metrics = pd.DataFrame({name: wf.performance(bt) for name, bt in backtests.items()}).T
    audit = pd.DataFrame(audits)
    settings = {'config': asdict(config), 'quantile': quantile, 'test_start': str(test.index[0].date()),
                'test_end': str(test.index[-1].date()), 'test_sessions': len(test), 'refits': len(audit),
                'eligible_sessions': int(test.uncertain.sum()), 'state': base.FEATURES + ['bull', 'previous_weight', 'drawdown', 'uncertain'],
                'gate': 'abs(delayed selected-lambda cost margin) <= past eight-year training quantile; cutoff frozen until next refit',
                'control': 'JM on stable days, DQN only on eligible days; Treasury before first policy deployment',
                'reward': 'Same 100 * net simple excess return; all sessions and handoff costs included',
                'selection': f'Fixed {quantile:.0%} training quantile before this exploratory single-seed run'}
    metrics.to_csv(output / 'metrics.csv')
    audit.to_csv(output / 'refits.csv', index=False)
    pd.concat(backtests, names=['strategy', 'date']).to_csv(output / 'backtest.csv')
    test[base.FEATURES + ['bull', 'cost_margin', 'cutoff', 'uncertain', 'signal_date']].to_csv(output / 'observations.csv')
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    return {'metrics': metrics, 'backtests': backtests, 'refits': audit, 'observations': test, 'settings': settings}
