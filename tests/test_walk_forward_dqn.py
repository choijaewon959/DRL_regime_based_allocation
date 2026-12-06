"""Causal refits and continuous accounting for the notebook's DQN extension."""

from types import SimpleNamespace

from gymnasium.utils.env_checker import check_env
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src import walk_forward as wf
from src import walk_forward_dqn as dqn


def baseline_backtests(daily, fitted):
    history = daily.loc[fitted.positions.index]
    return {'Buy and hold': wf.backtest(history, pd.Series(1.0, index=fitted.positions.index)),
            'JM 0/1': wf.backtest(history, fitted.positions.weight)}


@pytest.fixture
def inputs():
    dates = pd.bdate_range('1982-01-04', '1991-12-31', name='date')
    rng = np.random.default_rng(42)
    asset = rng.normal(0.0004, 0.01, len(dates))
    cash = np.full(len(dates), 0.0001)
    daily = pd.DataFrame({'asset_return': asset, 'cash_return': cash,
                          'excess_return': asset - cash}, index=dates)
    features = pd.DataFrame(rng.normal(size=(len(dates), 3)), columns=dqn.FEATURES, index=dates)
    bull = pd.Series((np.arange(len(dates)) // 20 % 2).astype(float), index=dates)
    signals = pd.DataFrame({0.0: bull, 5.0: 1 - bull})
    refits = pd.DataFrame({'predict_start': [dates[(dates >= f'{y}-{m:02d}-01')][0]
                                           for y in (1990, 1991) for m in (1, 7)]})
    selection_dates = [dates[dates < date][-1] for date in refits.predict_start]
    selections = pd.DataFrame({'month': refits.predict_start.dt.to_period('M').dt.to_timestamp(),
                               'selection_date': selection_dates, 'penalty': [5.0, 0.0, 5.0, 0.0]})
    positions = wf.make_positions(signals, selections, 2).loc['1990':]
    fitted = SimpleNamespace(features=features, signals=signals, selections=selections,
                             positions=positions, refits=refits,
                             settings={'config': {'signal_lag': 2, 'cost': 0.001}})
    fitted.backtests = baseline_backtests(daily, fitted)
    return daily, fitted


class ConstantPolicy:
    def __init__(self, action):
        self.action, self.observations = action, []

    def predict(self, observation, deterministic=True):
        self.observations.append(observation.copy())
        return self.action, None


def test_observations_shift_two_sessions_and_training_includes_pre1990(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted)
    pd.testing.assert_frame_equal(frame[dqn.FEATURES], fitted.features.shift(2))
    expected_dates = pd.Series(daily.index, index=daily.index).shift(2)
    pd.testing.assert_series_equal(frame.signal_date, expected_dates, check_names=False)
    config = dqn.DqnConfig()
    cutoff = fitted.refits.predict_start.iloc[0]
    history, penalty = dqn.training_window(frame, fitted, cutoff, config)
    assert history.index[0].year == 1982
    assert history.index[-1].year == 1989
    assert history.index.max() < cutoff
    assert penalty == 5.0
    pd.testing.assert_series_equal(history.bull, fitted.signals[penalty].shift(2).loc[history.index], check_names=False)
    altered = daily.copy()
    altered.loc[cutoff:, ['asset_return', 'excess_return']] = 0.5
    future_changed, _ = dqn.training_window(dqn.aligned_inputs(altered, fitted), fitted, cutoff, config)
    pd.testing.assert_frame_equal(future_changed, history)
    np.testing.assert_array_equal(StandardScaler().fit(history[dqn.FEATURES]).mean_,
                                  StandardScaler().fit(future_changed[dqn.FEATURES]).mean_)


@pytest.mark.parametrize('action', range(5))
def test_environment_matches_notebook_baselines(inputs, action):
    policy = ConstantPolicy(action)
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:50].copy()
    frame.loc[:, dqn.FEATURES] = StandardScaler().fit_transform(frame[dqn.FEATURES])
    schedule = pd.DataFrame({'first_return': [frame.index[0]], 'model_path': ['policy']})
    actual = dqn.replay_walk_forward(frame, schedule, 0.001, loader=lambda path: policy)
    weights = pd.Series(dqn.ACTION_LEVELS[dqn.Actions.WEIGHT][policy.action], index=frame.index)
    pd.testing.assert_frame_equal(actual, wf.backtest(frame, weights, 0.001))
    assert actual.cost.iloc[0] == 0


def test_policy_switch_keeps_weight_wealth_drawdown_and_boundary_cost(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:10].copy()
    frame['asset_return'] = -0.1
    frame['cash_return'] = 0.0
    frame['excess_return'] = -0.1
    first, second = ConstantPolicy(2), ConstantPolicy(1)
    schedule = pd.DataFrame({'first_return': [frame.index[0], frame.index[5]], 'model_path': ['first', 'second']})
    actual = dqn.replay_walk_forward(frame, schedule, 0.001, loader=lambda name: {'first': first, 'second': second}[name])
    expected = wf.backtest(frame, pd.Series([0.5] * 5 + [0.25] * 5, index=frame.index))
    pd.testing.assert_frame_equal(actual, expected)
    assert second.observations[0][-2] == 0.5
    assert second.observations[0][-1] == pytest.approx(-expected.drawdown.iloc[4])
    assert actual.cost.iloc[5] == pytest.approx(0.00025)
    assert actual.equity.iloc[5] < actual.equity.iloc[4] < 1


def test_net_excess_reward_and_gym_contract(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:10].copy()
    scaler = StandardScaler().fit(frame[dqn.FEATURES])
    check_env(dqn.DqnAllocationEnv(frame, scaler), skip_render_check=True)
    frame['asset_return'], frame['cash_return'] = -0.1, 0.0
    env = dqn.DqnAllocationEnv(frame, scaler)
    observation, _ = env.reset(seed=0)
    observation, reward, _, _, info = env.step(4)
    assert reward == pytest.approx(-10.0)
    assert info['net_return'] == -0.1 and info['cost'] == 0
    assert observation[-2:] == pytest.approx([1.0, 0.1])
    _, reward, _, _, info = env.step(0)
    assert reward == pytest.approx(-0.1)
    assert info['cost'] == 0.001 and info['net_return'] == -0.001


def test_full_period_refits_are_past_only_and_cache_ignores_future(inputs, tmp_path, monkeypatch):
    daily, fitted = inputs
    config = dqn.DqnConfig(lookback_years=3, total_steps=128, episode_sessions=32)
    signals_before = fitted.signals.copy(deep=True)
    result = dqn.compare_dqn(daily, fitted, tmp_path, config)
    assert set(result['backtests']) == {'Buy and hold', 'JM 0/1', 'DQN', 'US 3-month Treasury'}
    audit = result['refits']
    assert len(audit) == 4
    assert (pd.to_datetime(audit.train_end) < audit.refit_date).all()
    for _, row in audit.iterrows():
        position = daily.index.get_loc(row.refit_date)
        assert row.first_return == daily.index[position + 2]
    for bt in result['backtests'].values():
        pd.testing.assert_index_equal(bt.index, daily.loc['1990':].index)
    assert result['backtests']['DQN'].weight.isin(dqn.ACTION_LEVELS[dqn.Actions.WEIGHT]).all()
    pd.testing.assert_frame_equal(fitted.signals, signals_before)
    pd.testing.assert_frame_equal(result['backtests']['JM 0/1'], fitted.backtests['JM 0/1'])
    first_summary = (tmp_path / 'models/1990-01-01/fit.json').read_text()
    altered = daily.copy()
    # Change only returns on/after the final refit: no fit uses these observations.
    altered.loc[audit.refit_date.iloc[-1]:, 'asset_return'] *= -2
    altered['excess_return'] = altered.asset_return - altered.cash_return
    def fail_training(*args, **kwargs):
        raise AssertionError('Future returns must not retrain a past policy.')
    monkeypatch.setattr(dqn.DQN, 'learn', fail_training)
    fitted.backtests = baseline_backtests(altered, fitted)
    changed = dqn.compare_dqn(altered, fitted, tmp_path, config)
    assert (tmp_path / 'models/1990-01-01/fit.json').read_text() == first_summary
    earlier = result['backtests']['DQN'].index < audit.refit_date.iloc[-1]
    pd.testing.assert_frame_equal(result['backtests']['DQN'].loc[earlier], changed['backtests']['DQN'].loc[earlier])
    altered.loc['1989-01-02', 'asset_return'] = 0.2
    with pytest.raises(ValueError, match='Changed'):
        dqn.compare_dqn(altered, fitted, tmp_path, config)


def test_regime_indicator_is_observed_and_training_keeps_historical_labels(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted)
    refit_date = fitted.refits.predict_start.iloc[-1]
    history, _ = dqn.training_window(frame, fitted, refit_date, dqn.DqnConfig())
    past = history.loc['1990':]
    pd.testing.assert_series_equal(past.bull, fitted.positions.weight.reindex(past.index), check_names=False)
    sample = frame.loc['1990'].iloc[:10]
    env = dqn.DqnAllocationEnv(sample)
    observation, _ = env.reset()
    assert env.observation_space.shape == (6,)
    assert env.action_space.n == 5
    np.testing.assert_allclose(observation[:3], sample.iloc[0][dqn.FEATURES].to_numpy(dtype=float))
    assert observation[3] == sample.bull.iloc[0]
    assert observation[-2:].tolist() == [0.0, 0.0]
    changed = sample.assign(bull=1 - sample.bull)
    other, _ = dqn.DqnAllocationEnv(changed).reset()
    assert other[3] == 1 - observation[3]
    np.testing.assert_array_equal(other[[0, 1, 2, 4, 5]], observation[[0, 1, 2, 4, 5]])


def test_date_precision_matches_original_jm_backtests(inputs, tmp_path):
    daily, fitted = inputs
    daily.index = daily.index.as_unit('ms')
    fitted.positions.index = fitted.positions.index.as_unit('us')
    fitted.backtests = baseline_backtests(daily, fitted)
    # Real saved input: buy-and-hold retains raw millisecond dates while the
    # JM path retains the signal index's microsecond dates.
    fitted.backtests['Buy and hold'].index = fitted.backtests['Buy and hold'].index.as_unit('ms')
    frame = dqn.aligned_inputs(daily, fitted)
    assert frame.index.unit == fitted.positions.index.unit
    config = dqn.DqnConfig(lookback_years=3, total_steps=16, episode_sessions=16)
    result = dqn.compare_dqn(daily, fitted, tmp_path, config)
    pd.testing.assert_frame_equal(result['backtests']['Buy and hold'], fitted.backtests['Buy and hold'])
    pd.testing.assert_frame_equal(result['backtests']['JM 0/1'], fitted.backtests['JM 0/1'])


def test_training_reward_scales_cost_but_portfolio_pays_real_cost(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:10].copy()
    frame['asset_return'], frame['cash_return'] = 0.0, 0.0
    env = dqn.DqnAllocationEnv(frame, StandardScaler().fit(frame[dqn.FEATURES]), cost_multiplier=5.0)
    env.reset(seed=0)
    env.step(4)
    _, reward, _, _, info = env.step(0)
    assert reward == pytest.approx(-100 * 5 * 0.001)
    assert info['net_return'] == pytest.approx(-0.001) and info['cost'] == pytest.approx(0.001)


def test_jm_adjustment_moves_from_jm_weight_and_holding_still_reproduces_jm(inputs):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:60].copy()
    frame.loc[:, dqn.FEATURES] = StandardScaler().fit_transform(frame[dqn.FEATURES])
    assert set(frame.bull) == {0.0, 1.0}
    env = dqn.DqnAllocationEnv(frame, actions=dqn.Actions.JM_ADJUSTMENT)
    check_env(env, skip_render_check=True)
    env.reset()
    bull, bear = frame.bull.to_numpy().argmax(), frame.bull.to_numpy().argmin()
    env.t = bull
    assert [env.target(a) for a in range(5)] == [0.5, 0.75, 1.0, 1.0, 1.0]
    env.t = bear
    assert [env.target(a) for a in range(5)] == [0.0, 0.0, 0.0, 0.25, 0.5]
    schedule = pd.DataFrame({'first_return': [frame.index[3]], 'model_path': ['policy']})
    actual = dqn.replay_walk_forward(frame, schedule, 0.001, dqn.Actions.JM_ADJUSTMENT,
                                     loader=lambda path: ConstantPolicy(2))
    expected = frame.bull.where(frame.index >= frame.index[3], 0.0)
    pd.testing.assert_frame_equal(actual, wf.backtest(frame, expected, 0.001))


def test_fit_passes_training_settings_to_dqn_and_environment(inputs, tmp_path, monkeypatch):
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted)
    history, penalty = dqn.training_window(frame, fitted, fitted.refits.predict_start.iloc[0], dqn.DqnConfig())
    captured = {}

    class FakeDqn:
        def __init__(self, policy, env, **kwargs):
            captured.update(kwargs, env=env)

        def learn(self, total_timesteps):
            captured['total_timesteps'] = total_timesteps

        def save(self, path):
            path.write_bytes(b'')

    monkeypatch.setattr(dqn, 'DQN', FakeDqn)
    config = dqn.DqnConfig(actions=dqn.Actions.JM_ADJUSTMENT)
    dqn.fit_policy(history, penalty, fitted.refits.predict_start.iloc[0], 0.001, config, tmp_path)
    assert {key: captured[key] for key in ('target_update_interval', 'learning_starts',
                                           'exploration_fraction', 'total_timesteps')} == {
        'target_update_interval': 1_000, 'learning_starts': 1_000,
        'exploration_fraction': 0.25, 'total_timesteps': 100_000}
    assert captured['env'].cost_multiplier == 5.0
    assert captured['env'].actions is dqn.Actions.JM_ADJUSTMENT
