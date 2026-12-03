"""Figures for the results notebook and the slides, drawn from `src.evaluate` outputs.

Every function takes the evaluation tables and returns a matplotlib Figure, so the
notebook shows them and `src.report` saves them. Colours follow one fixed
assignment: the DQN agent is blue, the jump-model 0/1 rule orange, the fractional
rule aqua and buy-and-hold grey, in every chart. Bear regimes are a light grey band.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import COST_PER_TURNOVER
from src.features import DD_LOG, FEATURE_COLUMNS, SORTINO_HALFLIVES
from src.market_frame import signals_at_decision
from src.regimes import Regime

INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BEAR_BAND = "#efefef"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STRATEGY_COLOURS = {"dqn": BLUE, "jm_binary": ORANGE, "fractional_rule": AQUA, "buy_and_hold": SECONDARY_INK}
STRATEGY_LABELS = {
    "dqn": "DQN agent",
    "jm_binary": "JM 0/1 rule",
    "fractional_rule": "Fractional rule",
    "buy_and_hold": "Buy and hold",
}
SPLIT_COLOURS = {"validation": BLUE, "test": ORANGE, "train": SECONDARY_INK}
# Sequential blue, light to dark, for weights from 0 to 1.
WEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "weight", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
LINE_WIDTH = 1.5
SEED_LINE_WIDTH = 0.8
HEATMAP_BINS = 5
SORTINO, SORTINO_HALFLIFE = FEATURE_COLUMNS[1], SORTINO_HALFLIVES[0]  # the faster Sortino ratio
BASIS_POINTS = 10_000
COST_TEXT = f"{COST_PER_TURNOVER * BASIS_POINTS:g} bp"


def apply_style() -> None:
    """Recessive axes and grid, system sans, thin lines."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": SECONDARY_INK,
            "axes.edgecolor": AXIS,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": SECONDARY_INK,
            "ytick.color": SECONDARY_INK,
            "legend.frameon": False,
            "lines.linewidth": LINE_WIDTH,
        }
    )


def shade_bear(ax: plt.Axes, regime: pd.Series) -> None:
    """Grey bands over sessions labelled bear."""
    bear = regime.eq(Regime.BEAR)
    starts = bear & ~bear.shift(fill_value=False)
    ends = bear & ~bear.shift(-1, fill_value=False)
    for start, end in zip(bear.index[starts], bear.index[ends]):
        ax.axvspan(start, end, color=BEAR_BAND, linewidth=0, zorder=0)


def label_line_end(ax: plt.Axes, series: pd.Series, text: str, colour: str) -> None:
    """Name a line at its last point instead of in a legend."""
    ax.annotate(text, (series.index[-1], series.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                color=colour, fontsize=9, va="center")


def regime_overview(frame: pd.DataFrame) -> Figure:
    """Index wealth on a log scale with the online bear regimes shaded."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    shade_bear(ax, frame["regime"])
    wealth = (1 + frame["asset_return"]).cumprod()
    ax.plot(wealth.index, wealth, color=INK, linewidth=1.0)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_title("Total-return index with online jump-model bear regimes (grey)", loc="left")
    return fig


def strategy_paths(paths: pd.DataFrame, split: str, experiment: str) -> pd.DataFrame:
    """The baselines and one experiment's DQN seeds on one split."""
    keep = paths["split"].eq(split) & (paths["strategy"].ne("dqn") | paths["experiment"].eq(experiment))
    return paths.loc[keep]


def equity_curves(paths: pd.DataFrame, split: str, experiment: str) -> Figure:
    """Wealth of each strategy; one thin line per DQN seed and a bold seed median."""
    data = strategy_paths(paths, split, experiment)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for strategy in ("buy_and_hold", "fractional_rule", "jm_binary"):
        wealth = data.loc[data["strategy"].eq(strategy)].set_index("date")["wealth"]
        ax.plot(wealth.index, wealth, color=STRATEGY_COLOURS[strategy], label=STRATEGY_LABELS[strategy])
        label_line_end(ax, wealth, STRATEGY_LABELS[strategy], STRATEGY_COLOURS[strategy])
    agent = data.loc[data["strategy"].eq("dqn")].pivot(index="date", columns="seed", values="wealth")
    for seed in agent.columns:
        ax.plot(agent.index, agent[seed], color=BLUE, linewidth=SEED_LINE_WIDTH, alpha=0.45)
    median = agent.median(axis=1)
    seeds = agent.shape[1]
    ax.plot(median.index, median, color=BLUE, label=f"DQN agent (median of {seeds} seeds)" if seeds > 1 else "DQN agent")
    label_line_end(ax, median, "DQN agent", BLUE)
    ax.set_ylabel("Growth of 1")
    ax.set_title(f"Equity curves, {split} split, net of {COST_TEXT} costs", loc="left")
    ax.legend(loc="upper left")
    return fig


def allocation_paths(paths: pd.DataFrame, frame: pd.DataFrame, split: str, experiment: str) -> Figure:
    """Index weight of the JM 0/1 rule and the DQN seed-average, with bear regimes shaded."""
    data = strategy_paths(paths, split, experiment)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    dates = data["date"].unique()
    shade_bear(ax, frame["regime"].reindex(dates))
    rule = data.loc[data["strategy"].eq("jm_binary")].set_index("date")["weight"]
    agent = data.loc[data["strategy"].eq("dqn")].groupby("date")["weight"].mean()
    ax.step(rule.index, rule, where="pre", color=ORANGE, label=STRATEGY_LABELS["jm_binary"])
    ax.step(agent.index, agent, where="pre", color=BLUE, label="DQN agent (mean over seeds)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Index weight")
    ax.set_title(f"Allocations, {split} split", loc="left")
    ax.legend(loc="lower left", ncols=2)
    return fig


def training_curves(curves: pd.DataFrame, experiment: str) -> Figure:
    """Train and validation Sharpe at each checkpoint: thin per seed, bold median."""
    data = curves.loc[curves["experiment"].eq(experiment)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for split, colour in (("train", ORANGE), ("validation", BLUE)):
        wide = data.pivot(index="step", columns="seed", values=f"{split}_sharpe")
        for seed in wide.columns:
            ax.plot(wide.index, wide[seed], color=colour, linewidth=SEED_LINE_WIDTH, alpha=0.4)
        ax.plot(wide.index, wide.median(axis=1), color=colour, label=f"{split.capitalize()} (median)")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Sharpe ratio (greedy policy)")
    ax.set_title(f"Training diagnostics, {experiment}", loc="left")
    ax.legend(loc="lower right")
    return fig


def experiment_dots(
    metrics: pd.DataFrame,
    experiments: list[str],
    labels: list[str] | None = None,
    splits: tuple[str, ...] = ("validation", "test"),
) -> Figure:
    """Sharpe and maximum drawdown of each experiment: one dot per seed, a bar at the median."""
    data = metrics.loc[metrics["strategy"].eq("dqn") & metrics["experiment"].isin(experiments)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    offsets = np.linspace(-0.15, 0.15, len(splits))
    for ax, metric, title in zip(axes, ("sharpe", "max_drawdown"), ("Sharpe ratio", "Maximum drawdown")):
        for offset, split in zip(offsets, splits):
            for position, experiment in enumerate(experiments):
                values = data.loc[data["experiment"].eq(experiment) & data["split"].eq(split), metric]
                ax.scatter(np.full(len(values), position + offset), values, s=22, color=SPLIT_COLOURS[split],
                           label=split.capitalize() if position == 0 else None, zorder=3)
                ax.hlines(values.median(), position + offset - 0.08, position + offset + 0.08,
                          color=SPLIT_COLOURS[split], linewidth=2)
        ax.set_xticks(range(len(experiments)), labels or experiments)
        ax.set_xlim(-0.5, len(experiments) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend(loc="best")
    return fig


def decision_signals(paths: pd.DataFrame, frame: pd.DataFrame, split: str, experiment: str) -> pd.DataFrame:
    """DQN weights joined to the signals the agent saw at each decision date."""
    agent = paths.loc[paths["strategy"].eq("dqn") & paths["experiment"].eq(experiment) & paths["split"].eq(split)]
    signals = signals_at_decision(frame)
    return agent.join(signals, on="decision_date")


def policy_heatmap(paths: pd.DataFrame, frame: pd.DataFrame, split: str, experiment: str) -> Figure:
    """Mean chosen weight by downside-deviation and Sortino quintile, bull and bear panels."""
    data = decision_signals(paths, frame, split, experiment)
    data = data.assign(
        dd_bin=pd.qcut(data[DD_LOG], HEATMAP_BINS, labels=False),
        sortino_bin=pd.qcut(data[SORTINO], HEATMAP_BINS, labels=False),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, regime in zip(axes, Regime):
        subset = data.loc[data["regime"].eq(regime)]
        grid = subset.pivot_table(index="sortino_bin", columns="dd_bin", values="weight", aggfunc="mean")
        grid = grid.reindex(index=range(HEATMAP_BINS), columns=range(HEATMAP_BINS))
        image = ax.imshow(grid, origin="lower", cmap=WEIGHT_CMAP, vmin=0, vmax=1, aspect="auto")
        for (row, column), value in np.ndenumerate(grid.to_numpy()):
            if np.isfinite(value):
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if value > 0.55 else INK)
        ax.set_title(f"{regime.name.capitalize()} regime ({len(subset):,} decisions)", loc="left")
        ax.set_xlabel("Downside deviation quintile (low to high)")
        ax.grid(False)
    axes[0].set_ylabel(f"Sortino-{SORTINO_HALFLIFE} quintile (low to high)")
    fig.colorbar(image, ax=axes, label="Mean index weight")
    return fig


def action_histogram(paths: pd.DataFrame, frame: pd.DataFrame, split: str, experiment: str) -> Figure:
    """Share of decisions at each weight level, by regime."""
    data = decision_signals(paths, frame, split, experiment)
    shares = data.groupby("regime")["weight"].value_counts(normalize=True).unstack(fill_value=0.0)
    levels = sorted(shares.columns)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.38
    for offset, regime, colour in ((-width / 2, Regime.BULL, BLUE), (width / 2, Regime.BEAR, ORANGE)):
        heights = shares.reindex(columns=levels).loc[regime] if regime in shares.index else np.zeros(len(levels))
        ax.bar(np.arange(len(levels)) + offset, heights, width=width - 0.04, color=colour,
               label=f"{regime.name.capitalize()} regime")
    ax.set_xticks(range(len(levels)), [f"{level:.0%}" for level in levels])
    ax.set_xlabel("Chosen index weight")
    ax.set_ylabel("Share of decisions")
    ax.set_title(f"Action frequencies by regime, {split} split", loc="left")
    ax.legend()
    return fig


def crash_window(paths: pd.DataFrame, frame: pd.DataFrame, experiment: str, start: str, end: str) -> Figure:
    """Index path and the two allocations through a stress window, on stacked axes."""
    window = paths.loc[paths["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    data = strategy_paths(window, "test", experiment)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, height_ratios=(1.2, 1))
    regime = frame["regime"].loc[start:end]
    index_level = (1 + frame["asset_return"].loc[start:end]).cumprod()
    for ax in (top, bottom):
        shade_bear(ax, regime)
    top.plot(index_level.index, index_level, color=INK, linewidth=1.0)
    top.set_ylabel("Index, growth of 1")
    top.set_title(f"{start} to {end}: index and allocations (bear regime grey)", loc="left")
    rule = data.loc[data["strategy"].eq("jm_binary")].set_index("date")["weight"]
    bottom.step(rule.index, rule, where="pre", color=ORANGE, label=STRATEGY_LABELS["jm_binary"])
    agent = data.loc[data["strategy"].eq("dqn")].pivot(index="date", columns="seed", values="weight")
    for position, seed in enumerate(agent.columns):
        bottom.step(agent.index, agent[seed], where="pre", color=BLUE, linewidth=SEED_LINE_WIDTH, alpha=0.6,
                    label="DQN agent seeds" if position == 0 else None)
    bottom.set_ylim(-0.05, 1.05)
    bottom.set_ylabel("Index weight")
    bottom.legend(loc="lower right")
    return fig
