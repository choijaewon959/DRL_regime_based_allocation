"""Compare six feature/return specifications using the existing walk-forward JM."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src import walk_forward as wf
from src.international_data import MARKETS, Market, load_market
from src.market_data import PROJECT_ROOT, metadata_path


@dataclass(frozen=True)
class Experiment:
    downside: str
    denominator: str
    returns: str


EXPERIMENTS = {
    "A": Experiment("sqrt", "sqrt", "simple"),
    "B": Experiment("none", "none", "simple"),
    "C": Experiment("log", "sqrt", "simple"),
    "D": Experiment("sqrt", "sqrt", "log"),
    "E": Experiment("none", "none", "log"),
    "F": Experiment("log", "sqrt", "log"),
}
METRICS = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar"]
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "feature_experiments"


def experiment_inputs(daily, experiment, warmup=1):
    """EWM is continuous; log downside means log(sqrt(EWM(negative return²)))."""
    model_daily = daily[["asset_return", "cash_return", "excess_return"]].copy()
    if experiment.returns == "log":
        if model_daily[["asset_return", "cash_return"]].le(-1).any().any():
            raise ValueError("Log returns require asset and cash returns greater than -1.")
        model_daily[["asset_return", "cash_return"]] = np.log1p(model_daily[["asset_return", "cash_return"]])
        model_daily["excess_return"] = model_daily.asset_return - model_daily.cash_return
    returns = model_daily.excess_return

    def ewm(series, half_life):
        return series.ewm(halflife=half_life, min_periods=warmup, adjust=True).mean()

    moments = {h: ewm(returns.clip(upper=0).pow(2), h) for h in (10, 20, 60)}
    downside = moments[10] if experiment.downside == "none" else np.sqrt(moments[10])
    if experiment.downside == "log":
        downside = np.log(downside.replace(0, np.nan))
    features = {"downside_10": downside}
    for h in (20, 60):
        denominator = moments[h] if experiment.denominator == "none" else np.sqrt(moments[h])
        features[f"sortino_{h}"] = ewm(returns, h) / denominator.replace(0, np.nan)
    features = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).dropna()
    return model_daily, features


def select_lambda(daily, signals, config, return_type):
    """Reuse the existing monthly boundaries; log selection accounts for costs first."""
    selections, scores = wf.monthly_selection(daily, signals, config)
    if return_type == "simple":
        return selections, scores
    history = daily.loc[signals.index]
    weights = signals.shift(config.signal_lag).fillna(0.0)
    costs = config.cost * weights.diff().abs().fillna(0.0)
    net = weights.mul(history.excess_return, axis=0).add(history.cash_return, axis=0) - costs
    if net.le(-1).any().any():
        raise ValueError("Net returns must exceed -1 before taking logs.")
    log_net, log_cash = np.log1p(net), np.log1p(history.cash_return)
    for index, row in selections.iterrows():
        window = log_net.loc[row.validation_start:row.validation_end]
        excess = window.sub(log_cash.loc[window.index], axis=0)
        sharpe = np.sqrt(252) * excess.mean() / window.std().replace(0, np.nan)
        if not sharpe.notna().any():
            raise ValueError("All log validation Sharpe ratios are undefined.")
        penalty = float(sharpe.idxmax())
        selections.loc[index, ["penalty", "validation_sharpe"]] = [penalty, sharpe[penalty]]
        mask = scores.month.eq(row.month)
        scores.loc[mask, "sharpe"] = scores.loc[mask, "penalty"].map(sharpe)
    return selections, scores


def run_experiment(daily, name, output_dir=DEFAULT_OUTPUT, cache_dir=None, config=None,
                   test_start="1990-01-01", progress=False):
    experiment = EXPERIMENTS[name]
    config = config or wf.WalkForwardConfig(validation_start="1982-01-01")
    cache_dir = cache_dir or PROJECT_ROOT / ".cache" / "walk_forward"
    model_daily, features = experiment_inputs(daily, experiment, config.warmup)
    signals, refits, settings = wf._fit_candidates(model_daily, features, config, cache_dir, progress)
    selections, scores = select_lambda(daily, signals, config, experiment.returns)
    positions = wf.make_positions(signals, selections, config.signal_lag).loc[test_start:]
    history = daily.loc[positions.index]
    backtests = {
        "Buy and hold": wf.backtest(history, pd.Series(1.0, index=history.index), config.cost),
        "JM 0/1": wf.backtest(history, positions.weight, config.cost),
        "Cash": wf.backtest(history, pd.Series(0.0, index=history.index), config.cost),
    }
    # Report identical simple-return metrics for every experiment.
    metrics = pd.DataFrame({key: wf.performance(bt) for key, bt in backtests.items()}).T[METRICS]
    settings.update({
        "experiment": name, "specification": asdict(experiment), "metrics_returns": "simple",
        "validation_returns": experiment.returns, "trading_delay": config.signal_lag - 1,
        "test_start": str(history.index[0].date()), "test_end": str(history.index[-1].date()),
        "data_start": str(daily.index[0].date()), "data_end": str(daily.index[-1].date()),
        "log_downside_definition": "natural log of sqrt(EWM(min(excess, 0)^2))",
        "preprocessing": "Continuous EWM; no clipping; train-only StandardScaler; frozen scaler and centroids for every 3000-row inference window",
        "cost_note": "Initial establishment free; subsequent absolute equity-weight changes cost 10 bp",
        "delay_convention": "Close-t signal executes at close t+1 and first earns t+2",
    })
    source = MARKETS[Market.US].parquet_path(PROJECT_ROOT / "data" / "bloomberg")
    settings["source_sha256"] = {str(p.relative_to(PROJECT_ROOT)): sha256(p.read_bytes()).hexdigest()
                                 for p in (source, metadata_path(source))}
    result = wf.WalkForwardResult(features, signals, selections, scores, refits, positions, backtests, metrics, settings)
    wf.save_results(result, Path(output_dir) / name)
    return result


def compare_experiment_delays(daily, fitted, delays=(1, 5, 10)):
    """Reselect λ for each delay using the selected experiment's validation returns."""
    if not delays or any(type(delay) is not int or delay < 1 for delay in delays):
        raise ValueError("Trading delays must be positive integer session counts.")
    results = {}
    for delay in delays:
        config = replace(wf.WalkForwardConfig(**fitted.settings["config"]), signal_lag=delay + 1)
        selections, scores = select_lambda(daily, fitted.signals, config, fitted.settings["validation_returns"])
        positions = wf.make_positions(fitted.signals, selections, config.signal_lag).reindex(fitted.positions.index)
        positions["weight"] = positions.weight.fillna(0.0)
        history = daily.loc[positions.index]
        backtests = {
            "Buy and hold": wf.backtest(history, pd.Series(1.0, index=history.index), config.cost),
            "JM 0/1": wf.backtest(history, positions.weight, config.cost),
            "Cash": wf.backtest(history, pd.Series(0.0, index=history.index), config.cost),
        }
        metrics = pd.DataFrame({key: wf.performance(bt) for key, bt in backtests.items()}).T[METRICS]
        settings = {**fitted.settings, "config": asdict(config), "trading_delay": delay,
                    "delay_convention": f"Close-t signal executes at close t+{delay} and first earns t+{delay + 1}"}
        results[delay] = replace(fitted, selections=selections, validation_scores=scores, positions=positions,
                                 backtests=backtests, metrics=metrics, settings=settings)
    return results


def _worker(arguments):
    daily, name, output_dir, cache_dir, config, test_start, progress = arguments
    folder = Path(output_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "progress.log").open("w") as log, redirect_stdout(log):
        result = run_experiment(daily, name, output_dir, cache_dir, config, test_start, progress)
    return name, result.metrics.loc["JM 0/1"].to_dict()


def run_experiments(daily, output_dir=DEFAULT_OUTPUT, cache_dir=None, workers=1, config=None,
                    test_start="1990-01-01", progress=False):
    """Run A–F; workers affect execution only, never seeds or experiment settings."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arguments = [(daily, name, output_dir, cache_dir, config, test_start, progress) for name in EXPERIMENTS]
    if workers == 1:
        rows = list(map(_worker, arguments))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker, arguments))
    table = pd.DataFrame({name: metrics for name, metrics in rows}).T[METRICS].rename_axis("Experiment")
    table.to_csv(output_dir / "metrics.csv")
    return table


if __name__ == "__main__":
    daily = load_market(MARKETS[Market.US]).loc["1970":"2023"]
    print(run_experiments(daily, workers=6, progress=True).to_string())
