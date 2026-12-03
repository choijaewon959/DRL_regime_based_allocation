"""Reproduce the selected model's COVID signals and expose their timing."""

from pathlib import Path

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel, do_E_step
from sklearn.preprocessing import StandardScaler

from src import walk_forward as wf
from src.feature_experiments import EXPERIMENTS, experiment_inputs


def diagnose_covid(daily, fitted, output_dir):
    """Fresh-fit 2020H1 without writing prediction caches or using future prices."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = wf.WalkForwardConfig(**fitted.settings["config"])
    model_daily, features = experiment_inputs(daily, EXPERIMENTS[fitted.settings["experiment"]], config.warmup)
    pd.testing.assert_frame_equal(features, fitted.features)
    period = features.loc["2020-01-01":"2020-06-30"]
    first, last = period.index[0], period.index[-1]
    np.testing.assert_allclose(daily.asset_return.loc[first:last],
                               daily.adjusted_close.pct_change().loc[first:last], atol=1e-12)
    np.testing.assert_allclose(daily.lagged_treasury_yield_pct.loc[first:last],
                               daily.treasury_yield_pct.shift(1).loc[first:last])
    np.testing.assert_allclose(daily.cash_return.loc[first:last],
                               daily.lagged_treasury_yield_pct.loc[first:last] / (100 * 252))
    left = features.index.get_loc(first) - config.train_window + 1
    context = features.iloc[left:features.index.get_loc(last) + 1]
    march = fitted.selections.loc[fitted.selections.month.eq(pd.Timestamp("2020-03-01"))].iloc[0]
    selected_penalty = float(march.penalty)
    rows = []
    for penalty in config.penalties:
        fresh, audit = wf.online_signals(context, model_daily.excess_return, penalty, config)
        cached = fitted.signals.loc[fresh.index, penalty]
        pd.testing.assert_index_equal(fresh.index.as_unit("ns"), cached.index.as_unit("ns"))
        np.testing.assert_array_equal(fresh.to_numpy(), cached.to_numpy())
        assert len(audit) == 1 and audit.train_sessions.iloc[0] == config.train_window
        candidates = fresh.loc["2020-02-19":"2020-06-30"]
        bear_dates = candidates.index[candidates.eq(0)]
        detection = bear_dates[0] if len(bear_dates) else pd.NaT
        location = daily.index.get_loc(detection) if pd.notna(detection) else None
        rows.append({"Fixed λ": penalty, "First risk-off signal": detection,
                     "Execution close": daily.index[location + 1] if location is not None else pd.NaT,
                     "First Treasury return": daily.index[location + config.signal_lag] if location is not None else pd.NaT,
                     "Selected for March": penalty == selected_penalty,
                     "Fresh/cache matches": bool(fresh.eq(cached).all()), "Verified sessions": len(fresh)})
    timing = pd.DataFrame(rows).set_index("Fixed λ")
    scores = fitted.validation_scores.loc[fitted.validation_scores.month.eq(march.month)].set_index("penalty")
    timing["March validation log Sharpe"] = scores.sharpe
    assert selected_penalty == scores.sharpe.idxmax()
    assert march.validation_end < pd.Timestamp("2020-03-01")

    # Inspect the actual March model. Its January training window is frozen.
    train = context.iloc[:config.train_window]
    scaler = StandardScaler().fit(train)
    model = JumpModel(n_components=2, jump_penalty=selected_penalty, cont=False,
                      n_init=config.n_init, random_state=config.seed)
    model.fit(scaler.transform(train), ret_ser=model_daily.excess_return.loc[train.index].to_numpy(), sort_by="cumret")
    scaled = scaler.transform(context)
    margins, nearest = [], []
    for date in period.index:
        stop = context.index.get_loc(date) + 1
        window = scaled[stop - config.train_window:stop]
        values = do_E_step(window, model.centers_, model.jump_penalty_mx, model.prob_vecs,
                           return_value_mx=True)[-1]
        assert 1 - values.argmin() == fitted.signals.loc[date, selected_penalty]
        margins.append(values[1] - values[0])
        nearest.append(int(((window[-1] - model.centers_) ** 2).sum(axis=1).argmin()))
    trace = features.loc[period.index].copy()
    trace["bear_minus_bull_DP_cost"] = margins
    trace["nearest_centroid_bear"] = np.array(nearest) == 1
    trace["March_lambda_risk_off"] = fitted.signals.loc[period.index, selected_penalty].eq(0)
    trace["selected_lambda_at_close"] = fitted.positions.penalty_at_close.reindex(period.index)
    trace["selected_risk_off_at_close"] = fitted.positions.target_at_close.reindex(period.index).eq(0)
    trace["held_treasury_for_return"] = fitted.positions.weight.reindex(period.index).eq(0)
    trace["SPXT_price"] = daily.adjusted_close.reindex(period.index)
    trace["SPXT_from_Feb19_peak"] = trace.SPXT_price / daily.loc["2020-02-19", "adjusted_close"] - 1
    centroids = pd.DataFrame(scaler.inverse_transform(model.centers_), index=["Bull", "Bear"], columns=features.columns)
    timing.to_csv(output_dir / "covid_timing.csv")
    trace.to_csv(output_dir / "covid_trace.csv")
    centroids.to_csv(output_dir / "covid_centroids.csv")
    return timing, trace, centroids
