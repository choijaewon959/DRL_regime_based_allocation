"""Extract causal JM cost differences using the official package's DP routine."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

from jumpmodels.jump import JumpModel, do_E_step
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import walk_forward as wf


def model_excess_returns(daily, fitted):
    if fitted.settings.get("specification", {}).get("returns") == "log":
        return np.log1p(daily.asset_return) - np.log1p(daily.cash_return)
    return daily.excess_return


def _candidate_margin(args):
    features, returns, signals, audits, requested, penalty, config = args
    margin = pd.Series(np.nan, index=signals.index, name=float(penalty))
    records = []
    for row in audits.itertuples(index=False):
        dates = requested[(requested >= row.predict_start) & (requested <= row.predict_end)]
        if dates.empty:
            continue
        train = features.loc[row.fit_start:row.fit_end]
        if len(train) != config.train_window:
            raise ValueError("A margin refit must use the original full JM training window.")
        scaler = StandardScaler().fit(train)
        model = JumpModel(n_components=2, jump_penalty=float(penalty), cont=False,
                          n_init=config.n_init, random_state=config.seed)
        model.fit(scaler.transform(train), ret_ser=returns.reindex(train.index).to_numpy(), sort_by="cumret")
        left = features.index.get_loc(row.fit_start)
        right = features.index.get_loc(row.predict_end) + 1
        scaled = scaler.transform(features.iloc[left:right])
        for date in dates:
            stop = features.index.get_loc(date) - left + 1
            window = scaled[stop - config.train_window:stop]
            checked = model.check_X_predict_func(window)
            values = do_E_step(checked, model.centers_, model.jump_penalty_mx,
                               model.prob_vecs, return_value_mx=True)[-1]
            # fit(sort_by='cumret') orders bull=0, bear=1. Argmin is the
            # official online regime, including its tie-breaking convention.
            bull = 1 - int(np.argmin(values))
            if bull != int(signals.loc[date, penalty]):
                raise AssertionError(f"Margin refit changed cached JM signal: lambda={penalty}, date={date}")
            margin.loc[date] = values[1] - values[0]
        records.append({"penalty": float(penalty), "fit_start": str(train.index[0].date()),
                        "fit_end": str(train.index[-1].date()), "train_sessions": len(train),
                        "predict_start": str(row.predict_start.date()), "predict_end": str(row.predict_end.date()),
                        "computed_sessions": len(dates), "scaler_mean": scaler.mean_.tolist(),
                        "scaler_scale": scaler.scale_.tolist(), "centers": model.centers_.tolist()})
        print(f"JM margin lambda={penalty:g}: {dates[0].date()}–{dates[-1].date()}", flush=True)
    if margin.reindex(requested).isna().any():
        raise AssertionError("Missing requested DP margins.")
    return margin, records


def collect_cost_margins(daily, fitted, output_dir, workers=3):
    """Recreate current models, never alter cached regime labels or lambda choices.

    Compute every candidate before testing for the pre-1990 training bootstrap.
    During testing, only the lambda actually selected at each signal close is
    needed. Each endpoint uses its exact trailing 3,000-row window, transformed
    with the current refit's scaler and evaluated at the current centroids.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = wf.WalkForwardConfig(**fitted.settings["config"])
    returns = model_excess_returns(daily, fitted)
    identity = sha256(Path(__file__).read_bytes() + Path(wf.__file__).read_bytes())
    for frame in (fitted.features, returns, fitted.signals, fitted.selections):
        identity.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    identity.update(json.dumps(fitted.settings, sort_keys=True).encode())
    fingerprint = identity.hexdigest()
    path, meta_path = output / "candidate_margins.parquet", output / "settings.json"
    if path.exists() or meta_path.exists():
        if not (path.exists() and meta_path.exists()) or json.loads(meta_path.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Changed or incomplete JM-margin inputs; use a fresh output directory.")
        cached = pd.read_parquet(path)
        if not np.isfinite(cached.stack().dropna().to_numpy()).all():
            raise ValueError("Nonfinite cached cost margin.")
        return cached
    decision = fitted.selections.set_index("selection_date").penalty.reindex(fitted.signals.index).ffill()
    prior = fitted.signals.index < fitted.positions.index[0]
    jobs = []
    for penalty in fitted.signals.columns:
        requested = fitted.signals.index[prior | decision.eq(penalty)]
        audits = fitted.refits.loc[fitted.refits.penalty.eq(penalty)]
        jobs.append((fitted.features, returns, fitted.signals, audits, requested, float(penalty), config))
    if workers == 1:
        results = list(map(_candidate_margin, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_candidate_margin, jobs))
    candidates = pd.concat([margin for margin, _ in results], axis=1)
    if not np.isfinite(candidates.stack().dropna().to_numpy()).all():
        raise ValueError("Nonfinite JM cost margin.")
    candidates.to_parquet(path)
    records = [record for _, audit in results for record in audit]
    (output / "refits.json").write_text(json.dumps(records, indent=2) + "\n")
    meta_path.write_text(json.dumps({"fingerprint": fingerprint, "jm_fingerprint": fitted.settings.get("fingerprint"),
        "definition": "V(bear=1) - V(bull=0), official jumpmodels do_E_step(return_value_mx=True)",
        "window": config.train_window, "state_order": ["bull", "bear"],
        "comparison": "Every computed DP argmin verified against the original cached online signal",
        "sessions_per_candidate": {str(key): int(candidates[key].notna().sum()) for key in candidates},
        "computed_refits": len(records)}, indent=2) + "\n")
    return candidates
