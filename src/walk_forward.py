"""Paper-style rolling jump-model selection and 0/1 allocation.

See Shu et al. (2024), Sections 3.1 and 3.4:
https://arxiv.org/html/2402.05272
Only the official jumpmodels package estimates models and infers regimes.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class WalkForwardConfig:
    train_window: int = 3000
    validation_years: int = 8
    validation_start: str | None = None
    refit_months: int = 6
    warmup: int = 1
    # User-specified grid; the paper does not publish its exact CV grid.
    penalties: tuple = (0.0, 5.0, 15.0, 35.0, 70.0, 150.0)
    signal_lag: int = 2  # Paper's one-day execution delay: close-t signal earns t+2.
    cost: float = 0.001
    seed: int = 42
    n_init: int = 10

    def __post_init__(self):
        if min(self.train_window, self.validation_years, self.warmup, self.n_init) < 1:
            raise ValueError("Training, validation, warm-up and initialization counts must be positive.")
        if self.refit_months < 1 or 12 % self.refit_months:
            raise ValueError("Refit months must divide 12.")
        if self.signal_lag < 1 or self.cost < 0:
            raise ValueError("Signal lag must be positive and cost nonnegative.")
        if not self.penalties or len(set(self.penalties)) != len(self.penalties):
            raise ValueError("Provide distinct candidate penalties.")
        if not np.isfinite(self.penalties).all() or min(self.penalties) < 0:
            raise ValueError("Penalties must be finite and nonnegative.")


@dataclass
class WalkForwardResult:
    features: pd.DataFrame
    signals: pd.DataFrame
    selections: pd.DataFrame
    validation_scores: pd.DataFrame
    refits: pd.DataFrame
    positions: pd.DataFrame
    backtests: dict
    metrics: pd.DataFrame
    settings: dict


def make_features(
    excess_returns: pd.Series,
    warmup: int = 1
) -> pd.DataFrame:

    negative_squared = excess_returns.clip(upper=0).pow(2)

    def ewm(series, hl):
        return series.ewm(
            halflife=hl,
            min_periods=warmup,
            adjust=True
        ).mean()

    def downside(hl):
        return ewm(negative_squared, hl)

    features = pd.DataFrame({
        "downside_10": downside(10),
        "sortino_20": (
            ewm(excess_returns, 20)
            / downside(20).replace(0, np.nan)
        ),
        "sortino_60": (
            ewm(excess_returns, 60)
            / downside(60).replace(0, np.nan)
        ),
    })

    return features.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()


def backtest(daily: pd.DataFrame, weights: pd.Series, cost: float = 0.001) -> pd.DataFrame:
    """Account for returns and allocation changes; initial establishment is free."""
    if not weights.index.equals(daily.index) or not weights.between(0, 1).all():
        raise ValueError("Weights must align with returns and lie in [0, 1].")
    weights = weights.astype(float)
    turnover = weights.diff().abs().fillna(0.0)
    costs = cost * turnover
    net_return = daily.cash_return + weights * daily.excess_return - costs
    equity = (1 + net_return).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    return pd.DataFrame({
        "weight": weights, "turnover": turnover, "cost": costs,
        "net_return": net_return, "excess_return": net_return - daily.cash_return,
        "equity": equity, "drawdown": equity / peak - 1,
    })


def performance(result: pd.DataFrame) -> pd.Series:
    """Annualize with 252 sessions; reported turnover excludes initial establishment."""
    volatility = result.net_return.std(ddof=1)
    max_drawdown = result.drawdown.min()
    tail = result.net_return[result.net_return <= result.net_return.quantile(0.05)]
    annual_traded = result.turnover.sum() * 252 / len(result)
    return pd.Series({
        "Cumulative return": result.equity.iloc[-1] - 1,
        "CAGR": result.equity.iloc[-1] ** (252 / len(result)) - 1,
        "Volatility": volatility * np.sqrt(252),
        "Sharpe": np.sqrt(252) * result.excess_return.mean() / volatility if volatility > 0 else np.nan,
        "Max drawdown": max_drawdown,
        "Calmar": 252 * result.excess_return.mean() / abs(max_drawdown) if max_drawdown < 0 else np.nan,
        "Daily ES (5%)": tail.mean(),
        "Annual traded notional": annual_traded,
        "Annual turnover (paper convention)": annual_traded / 2,
        "Mean equity weight": result.weight.mean(),
    })


def online_signals(features, excess_returns, penalty, config, progress=False):
    """Fit on exactly train_window known sessions; infer over a trailing window.

    The first fit uses all required history. Subsequent fits occur at calendar
    refit boundaries. No shortened initial training windows are permitted.
    """
    if len(features) < config.train_window:
        raise ValueError("Insufficient history for one full training window.")
    prediction_dates = features.index[config.train_window - 1:]
    periods_per_year = 12 // config.refit_months
    periods = prediction_dates.year * periods_per_year + (prediction_dates.month - 1) // config.refit_months
    signals = pd.Series(index=prediction_dates, dtype=float, name=float(penalty))
    audits = []
    for period in np.unique(periods):
        dates = prediction_dates[periods == period]
        left, right = features.index.get_loc(dates[0]), features.index.get_loc(dates[-1]) + 1
        # A fit at close t may include x_t; the paper's baseline first earns t+2.
        train = features.iloc[left - config.train_window + 1:left + 1]
        scaler = StandardScaler().fit(train)
        model = JumpModel(n_components=2, jump_penalty=float(penalty), cont=False,
                          n_init=config.n_init, random_state=config.seed)
        model.fit(scaler.transform(train), ret_ser=excess_returns.reindex(train.index).to_numpy(),
                  sort_by="cumret")
        context_left = left - config.train_window + 1
        scaled = scaler.transform(features.iloc[context_left:right])
        targets = []
        for stop in range(left - context_left + 1, right - context_left + 1):
            window = scaled[stop - config.train_window:stop]
            targets.append(1 - int(model.predict_online(window)[-1]))
        signals.loc[dates] = targets
        train_labels = np.asarray(model.labels_)
        train_returns = excess_returns.reindex(train.index).to_numpy()
        audits.append({"penalty": float(penalty), "model_jump_penalty": float(penalty),
                       "fit_start": train.index[0],
                       "fit_end": train.index[-1], "train_sessions": len(train),
                       "predict_start": dates[0], "predict_end": dates[-1],
                       "bull_cumulative_excess": train_returns[train_labels == 0].sum(),
                       "bear_cumulative_excess": train_returns[train_labels == 1].sum(),
                       "bull_sessions": int((train_labels == 0).sum()),
                       "bear_sessions": int((train_labels == 1).sum())})
        if progress:
            print(f"lambda={penalty:g}: online {dates[0].date()} to {dates[-1].date()}", flush=True)
    return signals.astype(int), pd.DataFrame(audits)


def monthly_selection(daily, signals, config):
    """Choose the highest past Sharpe monthly, including delay and trading costs."""
    history = daily.loc[signals.index]
    weights = signals.shift(config.signal_lag).fillna(0.0)
    turnover = weights.diff().abs().fillna(0.0)
    net_returns = (weights.mul(history.excess_return, axis=0)
                   .add(history.cash_return, axis=0) - config.cost * turnover)
    events, score_rows = [], []
    for month in signals.index.to_period("M").unique():
        month_start = month.start_time
        validation_start = month_start - pd.DateOffset(years=config.validation_years)
        if validation_start < signals.index[0]:
            continue
        if config.validation_start is not None and validation_start < pd.Timestamp(config.validation_start):
            continue
        window = net_returns.loc[(net_returns.index >= validation_start) &
                                 (net_returns.index < month_start)]
        selection_date = window.index[-1]
        excess = window.sub(history.cash_return.loc[window.index], axis=0)
        scores = np.sqrt(252) * excess.mean() / window.std().replace(0, np.nan)
        if not scores.notna().any():
            raise ValueError(f"All validation Sharpe ratios are undefined for {month}.")
        selected = float(scores.idxmax())
        dates = {"month": month_start, "selection_date": selection_date,
                 "validation_start": validation_start, "validation_end": selection_date}
        events.append({**dates, "penalty": selected, "validation_sharpe": scores[selected]})
        score_rows.extend({**dates, "penalty": penalty, "sessions": len(window), "sharpe": score}
                          for penalty, score in scores.items())
    if not events:
        raise ValueError("Insufficient history for a full training window plus the rolling validation years.")
    return pd.DataFrame(events), pd.DataFrame(score_rows)


def _fit_candidates(daily, features, config, cache_dir, progress):
    """Keep cache bookkeeping separate from the walk-forward experiment."""
    versions = {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "jumpmodels"]}
    digest = sha256(Path(__file__).read_bytes())
    digest.update(pd.util.hash_pandas_object(features, index=True).values.tobytes())
    returns = daily[["asset_return", "cash_return", "excess_return"]]
    digest.update(pd.util.hash_pandas_object(returns, index=True).values.tobytes())
    digest.update(json.dumps({"config": asdict(config), "versions": versions}, sort_keys=True).encode())
    fingerprint = digest.hexdigest()
    signals, audits = [], []
    for penalty in config.penalties:
        prefix = Path(cache_dir) / f"{fingerprint[:20]}_{penalty:g}" if cache_dir else None
        signal_path = Path(f"{prefix}_signals.csv") if prefix else None
        audit_path = Path(f"{prefix}_refits.csv") if prefix else None
        if prefix and signal_path.exists() and audit_path.exists():
            signal = pd.read_csv(signal_path, index_col=0, parse_dates=True).iloc[:, 0]
            signal.name = float(penalty)
            audit = pd.read_csv(audit_path, parse_dates=["fit_start", "fit_end", "predict_start", "predict_end"])
            if progress:
                print(f"lambda={penalty:g}: loaded verified-input signal cache", flush=True)
        else:
            signal, audit = online_signals(features, daily.excess_return, penalty, config, progress)
            if prefix:
                prefix.parent.mkdir(parents=True, exist_ok=True)
                signal.to_csv(signal_path)
                audit.to_csv(audit_path, index=False)
        signals.append(signal)
        audits.append(audit)
    metadata = {"config": asdict(config), "versions": versions, "fingerprint": fingerprint,
                "penalty_parameterization": "jump_penalty = lambda"}
    return pd.concat(signals, axis=1), pd.concat(audits, ignore_index=True), metadata


def make_positions(signals, selections, signal_lag):
    """Select each close's target, then delay both its signal and chosen penalty."""
    event_penalties = selections.set_index("selection_date").penalty
    decision_penalty = event_penalties.reindex(signals.index).ffill()
    decision_selection = (event_penalties.index.to_series().astype("datetime64[ns]")
                          .reindex(signals.index).ffill())
    selected_signal = pd.Series(np.nan, index=signals.index)
    for penalty in signals.columns:
        mask = decision_penalty.eq(penalty)
        selected_signal.loc[mask] = signals.loc[mask, penalty]
    positions = pd.DataFrame({"weight": selected_signal, "penalty": decision_penalty,
                              "signal_date": signals.index,
                              "selection_date": decision_selection}).shift(signal_lag)
    positions["weight"] = positions.weight.fillna(0.0)
    positions["target_at_close"] = selected_signal
    positions["penalty_at_close"] = decision_penalty
    return positions.loc[positions.index >= selections.month.iloc[0]]


def run_walk_forward(daily, config=None, cache_dir=None, progress=False, test_start=None):
    """Build features → fit candidates → select monthly → delay trades → evaluate."""
    config = config or WalkForwardConfig()
    required = ["asset_return", "cash_return", "excess_return"]
    if daily.empty or not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("Daily data must have sorted, unique dates and at least one row.")
    if not np.isfinite(daily[required].to_numpy()).all():
        raise ValueError("Input returns must be finite and present.")
    np.testing.assert_allclose(daily.excess_return, daily.asset_return - daily.cash_return)
    features = make_features(daily.excess_return, config.warmup)
    if len(features) < config.train_window:
        raise ValueError("Insufficient history for a full training window.")
    earliest_forecast = features.index[config.train_window - 1]
    if earliest_forecast + pd.DateOffset(years=config.validation_years) >= daily.index[-1]:
        raise ValueError("Insufficient history for full training and validation; use an earlier source or later end.")

    signals, refits, settings = _fit_candidates(daily, features, config, cache_dir, progress)
    selections, scores = monthly_selection(daily, signals, config)
    positions = make_positions(signals, selections, config.signal_lag)
    if test_start is not None:
        requested_dates = daily.index[daily.index >= pd.Timestamp(test_start)]
        if requested_dates.empty or requested_dates[0] < positions.index[0]:
            raise ValueError(f"Requested test start is unavailable; first eligible session is {positions.index[0].date()}.")
        # Keep pre-test decisions for the trading delay, then reset evaluation wealth.
        positions = positions.loc[requested_dates[0]:]
    history = daily.loc[positions.index]
    backtests = {
        "Buy and hold": backtest(history, pd.Series(1.0, index=history.index), config.cost),
        "JM 0/1": backtest(history, positions.weight, config.cost),
        "Cash": backtest(history, pd.Series(0.0, index=history.index), config.cost),
    }
    metrics = pd.DataFrame({name: performance(result) for name, result in backtests.items()}).T
    settings.update({"data_start": str(daily.index[0].date()), "data_end": str(daily.index[-1].date()),
                "first_online_forecast": str(earliest_forecast.date()),
                "test_start": str(history.index[0].date()), "test_end": str(history.index[-1].date()),
                "treasury_mode": "pit" if "cash_yield_vintage_date" in daily else "snapshot",
                "paper": "https://arxiv.org/html/2402.05272",
                "turnover_note": "Half of risky notional traded; initial establishment excluded from turnover and costs",
                "cost_note": "Initial portfolio establishment is free; subsequent equity weight changes cost 10 bp per unit"})
    return WalkForwardResult(features, signals, selections, scores, refits, positions, backtests, metrics, settings)


def compare_delays(daily, fitted, delays=(1, 5, 10), performance_start=None):
    """Evaluate each delay; optionally hold Treasury before validated signals exist."""
    if not delays or any(type(d) is not int or d < 1 for d in delays):
        raise ValueError("Trading delays must be positive integer session counts.")
    dates = fitted.positions.index
    if performance_start is not None:
        start = pd.Timestamp(performance_start)
        if start < daily.index[0] or start > daily.index[-1]:
            raise ValueError("Performance start must lie within the available return history.")
        dates = daily.index[daily.index >= start]
    history = daily.loc[dates]
    results = {}
    for delay in delays:
        config = replace(WalkForwardConfig(**fitted.settings["config"]), signal_lag=delay + 1)
        selections, scores = monthly_selection(daily, fitted.signals, config)
        positions = make_positions(fitted.signals, selections, config.signal_lag).reindex(dates)
        positions["weight"] = positions.weight.fillna(0.0)
        backtests = {
            "Buy and hold": backtest(history, pd.Series(1.0, index=dates), config.cost),
            "JM 0/1": backtest(history, positions.weight, config.cost),
            "Cash": backtest(history, pd.Series(0.0, index=dates), config.cost),
        }
        metrics = pd.DataFrame({name: performance(bt) for name, bt in backtests.items()}).T
        settings = {**fitted.settings, "config": asdict(config), "trading_delay": delay,
                    "test_start": str(dates[0].date()), "test_end": str(dates[-1].date()),
                    "validated_strategy_start": str(selections.month.iloc[0].date()),
                    "startup_policy": "100% Treasury until the first validated delayed allocation is available",
                    "delay_convention": "Close-t signal executes at close t+d and earns t+d+1 (trading sessions)",
                    "penalty_grid_note": "Predeclared replication grid; exact paper CV grid is unpublished"}
        results[delay] = replace(fitted, selections=selections, validation_scores=scores,
                                 positions=positions, backtests=backtests, metrics=metrics, settings=settings)
    return results


def save_delay_results(results, output_dir):
    """Keep all delay runs in the same four output files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat({delay: run.metrics for delay, run in results.items()},
              names=["Trading delay", "Strategy"]).to_csv(output_dir / "metrics.csv")
    daily_frames, audits = {}, []
    for delay, run in results.items():
        frame = pd.concat(run.backtests, axis=1)
        frame.columns = [f"{name} | {column}" for name, column in frame.columns]
        daily_frames[delay] = frame.join(run.positions)
        audits.extend([run.selections.assign(record_type="selection", trading_delay=delay),
                       run.validation_scores.assign(record_type="validation", trading_delay=delay)])
    returns = pd.concat(daily_frames, axis=1)
    returns.columns = [f"delay={delay} | {column}" for delay, column in returns.columns]
    returns.to_csv(output_dir / "backtest.csv")
    audits.insert(0, next(iter(results.values())).refits.assign(record_type="refit"))
    pd.concat(audits, ignore_index=True, sort=False).to_csv(output_dir / "audit.csv", index=False)
    settings = {"runs": {str(d): run.settings for d, run in results.items()}}
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def save_results(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_dir / "metrics.csv")
    returns = pd.concat(result.backtests, axis=1)
    returns.columns = [f"{strategy} | {column}" for strategy, column in returns.columns]
    returns = returns.join(result.positions)
    returns.to_csv(output_dir / "backtest.csv")
    # One auditable file replaces separate signal, selection and refit tables.
    audit = pd.concat([
        result.refits.assign(record_type="refit"),
        result.selections.assign(record_type="selection"),
        result.validation_scores.assign(record_type="validation"),
    ], ignore_index=True, sort=False)
    audit.to_csv(output_dir / "audit.csv", index=False)
    (output_dir / "settings.json").write_text(json.dumps(result.settings, indent=2) + "\n")
