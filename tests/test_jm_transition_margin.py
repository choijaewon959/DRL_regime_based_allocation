"""Official DP values, current rolling models and causal margin extraction."""
from dataclasses import asdict
import json
from types import SimpleNamespace

from jumpmodels.jump import do_E_step
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import walk_forward as wf
from src import jm_transition_margin as margin


def inputs():
    dates = pd.bdate_range('1989-11-01', periods=120, name='date')
    rng = np.random.default_rng(42)
    phase = np.where(np.arange(len(dates)) // 12 % 2, 1., -1.)
    features = pd.DataFrame(np.column_stack([phase, -phase, phase]) + rng.normal(0, .15, (len(dates), 3)),
                            columns=['downside_10', 'sortino_20', 'sortino_60'], index=dates)
    returns = pd.Series(phase * .01, index=dates)
    daily = pd.DataFrame({'asset_return': returns + .0001, 'cash_return': .0001, 'excess_return': returns}, index=dates)
    config = wf.WalkForwardConfig(train_window=20, n_init=1, penalties=(0., 5.), validation_years=1)
    signals, audits = [], []
    for penalty in config.penalties:
        signal, audit = wf.online_signals(features, returns, penalty, config)
        signals.append(signal); audits.append(audit)
    signals = pd.concat(signals, axis=1)
    selections = pd.DataFrame({'month': [pd.Timestamp('1990-01-01')],
                               'selection_date': [pd.Timestamp('1989-12-29')], 'penalty': [5.]})
    positions = wf.make_positions(signals, selections, 2).loc['1990':]
    fitted = SimpleNamespace(features=features, signals=signals, refits=pd.concat(audits, ignore_index=True),
                             selections=selections, positions=positions, settings={'config': asdict(config)})
    return daily, fitted


def test_official_cost_difference_sign_and_half_squared_loss():
    values = do_E_step(np.array([[0.], [2.]]), np.array([[0.], [2.]]),
                       np.array([[0., 1.], [1., 0.]]), return_value_mx=True)
    np.testing.assert_array_equal(values, [[0., 2.], [2., 1.]])
    assert values[0, 1] - values[0, 0] > 0
    assert values[-1, 1] - values[-1, 0] == -1


def test_margins_match_each_exact_window_and_causal_prefix(tmp_path):
    daily, fitted = inputs()
    before = fitted.signals.copy(deep=True)
    candidates = margin.collect_cost_margins(daily, fitted, tmp_path / 'full', workers=1)
    pd.testing.assert_frame_equal(before, fitted.signals)
    records = json.loads((tmp_path / 'full/refits.json').read_text())
    for record in records:
        train = fitted.features.loc[record['fit_start']:record['fit_end']]
        scaler = StandardScaler().fit(train)
        np.testing.assert_allclose(record['scaler_mean'], scaler.mean_)
        np.testing.assert_allclose(record['scaler_scale'], scaler.scale_)
        centers = np.asarray(record['centers'])
        penalty = record['penalty']
        for date in candidates.loc[record['predict_start']:record['predict_end'], penalty].dropna().index:
            end = fitted.features.index.get_loc(date) + 1
            window = scaler.transform(fitted.features.iloc[end-20:end])
            values = do_E_step(window, centers, np.array([[0., penalty], [penalty, 0.]]), return_value_mx=True)[-1]
            assert candidates.loc[date, penalty] == values[1] - values[0]
            assert 1 - int(np.argmin(values)) == fitted.signals.loc[date, penalty]
    # Same refit, shorter data prefix: future features cannot affect earlier margins.
    cutoff = fitted.positions.index[10]
    short = SimpleNamespace(**vars(fitted))
    short.features = fitted.features.loc[:cutoff]
    short.signals = fitted.signals.loc[:cutoff]
    short.positions = fitted.positions.loc[:cutoff]
    short.refits = fitted.refits.loc[fitted.refits.predict_start <= cutoff].copy()
    short.refits.loc[short.refits.predict_end > cutoff, 'predict_end'] = cutoff
    prefix = margin.collect_cost_margins(daily.loc[:cutoff], short, tmp_path / 'prefix', workers=1)
    pd.testing.assert_frame_equal(candidates.loc[:cutoff], prefix)
    pd.testing.assert_frame_equal(margin.collect_cost_margins(daily, fitted, tmp_path / 'full', workers=1), candidates, check_freq=False)
