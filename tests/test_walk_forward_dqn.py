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
    weights = pd.Series(dqn.ACTIONS[policy.action], index=frame.index)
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
    assert result['backtests']['DQN'].weight.isin(dqn.ACTIONS).all()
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



@pytest.fixture
def transition_margins(inputs):
    daily, fitted = inputs
    dates = np.arange(len(daily))
    return pd.DataFrame({penalty: np.sin(dates / 9) * (1 + penalty)
                         for penalty in fitted.signals.columns}, index=daily.index)


@pytest.mark.parametrize('action', range(5))
def test_transition_stable_days_follow_jm_for_every_action(inputs, action):
    from src.transition_dqn import TransitionEnv
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:50].assign(uncertain=False)
    env = TransitionEnv(frame)
    env.reset()
    actual = [env.step(action)[-1] for _ in frame.index]
    expected = wf.backtest(frame, frame.bull)
    np.testing.assert_array_equal([info['weight'] for info in actual], expected.weight)
    np.testing.assert_allclose([info['net_return'] for info in actual], expected.net_return, atol=1e-14)


def test_transition_eligible_days_match_daily_env_and_gym_contract(inputs):
    from src.transition_dqn import TransitionEnv
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:16].assign(uncertain=True)
    env, original = TransitionEnv(frame), dqn.DqnAllocationEnv(frame)
    assert env.observation_space.shape == (7,)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=42)
    other, _ = original.reset(seed=42)
    np.testing.assert_array_equal(obs[:6], other)
    assert obs[-1] == 1
    for action in (4, 0, 2, 1, 3):
        left, right = env.step(action), original.step(action)
        np.testing.assert_array_equal(left[0][:6], right[0])
        assert left[1:4] == right[1:4]
        assert left[-1]['net_return'] == right[-1]['net_return']


def test_transition_policy_only_called_inside_gate_and_handoff_costs_continuous(inputs):
    from src.transition_dqn import replay_transition
    daily, fitted = inputs
    frame = dqn.aligned_inputs(daily, fitted).loc['1990'].iloc[:10].copy()
    frame['bull'] = 1.
    frame['uncertain'] = [False, False, True, True, False, False, True, False, True, False]
    frame['asset_return'], frame['cash_return'], frame['excess_return'] = -.1, 0., -.1
    policy = ConstantPolicy(0)
    schedule = pd.DataFrame({'first_return': [frame.index[2]], 'model_path': ['policy']})
    result = replay_transition(frame, schedule, .001, loader=lambda path: policy)
    expected_weights = (~frame.uncertain).astype(float)
    expected_weights.iloc[:2] = 0.
    pd.testing.assert_frame_equal(result, wf.backtest(frame, expected_weights))
    assert len(policy.observations) == int(frame.uncertain.sum())
    assert all(obs[-1] == 1 for obs in policy.observations)
    assert result.cost.iloc[4] == .001
    assert result.equity.iloc[4] < result.equity.iloc[3]
    assert policy.observations[2][-3] == 1.
    assert policy.observations[2][-2] == pytest.approx(-result.drawdown.iloc[5])


def test_transition_cutoff_is_past_only_and_uses_same_delayed_lambda(inputs, transition_margins):
    from src.transition_dqn import aligned_transition_inputs, gated_training_window
    daily, fitted = inputs
    config = dqn.DqnConfig()
    frame = aligned_transition_inputs(daily, fitted, transition_margins)
    date = fitted.refits.predict_start.iloc[0]
    history, penalty, cutoff = gated_training_window(frame, fitted, date, config, .2)
    expected = transition_margins[penalty].shift(2).loc[history.index]
    np.testing.assert_array_equal(history.cost_margin, expected)
    assert cutoff == pytest.approx(expected.abs().quantile(.2))
    assert history.uncertain.equals(history.cost_margin.abs().le(cutoff).rename('uncertain'))
    changed = transition_margins.copy()
    changed.loc[date:] = 1e9
    other, other_penalty, other_cutoff = gated_training_window(aligned_transition_inputs(daily, fitted, changed), fitted, date, config, .2)
    pd.testing.assert_frame_equal(history, other)
    assert cutoff == other_cutoff and penalty == other_penalty


def test_transition_walk_forward_retrains_under_gate_preserves_daily_baselines(inputs, transition_margins, tmp_path, monkeypatch):
    from src.transition_dqn import compare_transition_dqn
    daily, fitted = inputs
    config = dqn.DqnConfig(total_steps=128, episode_sessions=32, lookback_years=3)
    baseline = dqn.compare_dqn(daily, fitted, tmp_path / 'daily', config)
    result = compare_transition_dqn(daily, fitted, baseline, transition_margins, tmp_path / 'transition', config)
    assert len(result['refits']) == 4
    assert result['settings']['state'][-1] == 'uncertain'
    bt = result['backtests']['JM + transition DQN']
    obs = result['observations']
    stable = ~obs.uncertain & (obs.index >= result['refits'].first_return.iloc[0])
    np.testing.assert_array_equal(bt.loc[stable, 'weight'], obs.loc[stable, 'bull'])
    assert len(bt) == len(baseline['backtests']['DQN'])
    pd.testing.assert_frame_equal(result['backtests']['DQN: daily allocation'], baseline['backtests']['DQN'])
    pd.testing.assert_frame_equal(result['backtests']['JM 0/1'], fitted.backtests['JM 0/1'])
    from stable_baselines3 import DQN
    model = DQN.load(tmp_path / 'transition/models/1990-01-01/model.zip')
    assert model.observation_space.shape == (7,) and model.action_space.n == 5
    def no_training(*args, **kwargs): raise AssertionError('Matching gate fits must be cached.')
    monkeypatch.setattr(DQN, 'learn', no_training)
    cached = compare_transition_dqn(daily, fitted, baseline, transition_margins, tmp_path / 'transition', config)
    pd.testing.assert_frame_equal(cached['backtests']['JM + transition DQN'], bt)
    with pytest.raises(ValueError, match='Changed'):
        compare_transition_dqn(daily, fitted, baseline, transition_margins, tmp_path / 'transition', config, quantile=.3)
