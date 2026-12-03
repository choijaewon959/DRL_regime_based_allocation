"""Render the 10-minute slide deck from the local evaluation outputs.

    uv run python -m src.report [--extra-metrics results/international/de/metrics.csv ...]

Reads `results/selection.json` and `results/evaluation/`, draws the figures with
`src.plots`, and writes one self-contained HTML file (figures embedded) to
`results/report/presentation.html`. Nothing here holds a result or restates a
setting: numbers and comparison sentences come from the user's own runs, and method
details come from the constants the pipeline uses, so the deck works for one seed or
five. Open it in a browser; arrow keys move between slides and printing gives one
slide per page.

`--extra-metrics` adds markets evaluated elsewhere. Each CSV needs the columns of
`results/evaluation/metrics.csv` plus `market`.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src import plots
from src.env import ACTION_LEVELS, REWARD_SCALE
from src.evaluate import EVALUATION_DIR, load_selection
from src.features import DD_HALFLIFE, SORTINO_HALFLIVES
from src.market_data import TRADING_DAYS
from src.market_frame import EXECUTION_DELAY, SPLITS
from src.regimes import JUMP_PENALTY, REFIT_MONTHS, WINDOW_SESSIONS
from src.settings import Settings
from src.train import DQN_PARAMS, EPISODE_SESSIONS, EVAL_EVERY, NET_ARCH

REPORT_DIR = "report"
CRASH_WINDOW = ("2020-01-15", "2020-06-30")  # the COVID crash: interpretation only, never a training target
STRATEGY_ORDER = ("buy_and_hold", "jm_binary", "fractional_rule", "dqn")
PERCENT_COLUMNS = ("total_return", "annual_return", "annual_volatility", "max_drawdown", "average_weight")
COLUMN_TITLES = {
    "total_return": "Total return",
    "annual_return": "Annual return",
    "annual_volatility": "Volatility",
    "sharpe": "Sharpe",
    "max_drawdown": "Max drawdown",
    "annual_turnover": "Turnover / yr",
    "average_weight": "Avg weight",
}
EXTRA_COLUMNS = frozenset({"market", "strategy", "split", "sharpe", "max_drawdown", "annual_turnover"})
EXTRA_STRATEGY_NAMES = {"fractional": "fractional_rule"}  # Also accept earlier local reports that used the shorter strategy name.
COST_TEXT = f"{plots.COST_TEXT} per unit of turnover"


@dataclass(frozen=True, slots=True)
class Results:
    """The local evaluation outputs one deck is built from."""

    selection: dict[str, Any]
    metrics: pd.DataFrame
    paths: pd.DataFrame
    curves: pd.DataFrame
    frame: pd.DataFrame

    @classmethod
    def load(cls, results_dir: Path) -> Results:
        """Read the selection and the `src.evaluate` outputs under `results_dir`."""
        folder = results_dir / EVALUATION_DIR
        return cls(
            selection=load_selection(results_dir),
            metrics=pd.read_csv(folder / "metrics.csv"),
            paths=pd.read_parquet(folder / "paths.parquet"),
            curves=pd.read_csv(folder / "curves.csv"),
            frame=pd.read_parquet(folder / "market_frame.parquet"),
        )

    @property
    def base(self) -> str:
        return self.selection["base_experiment"]


def format_value(column: str, value: float) -> str:
    """Percent for returns, risk and exposure; two decimals for ratios and turnover."""
    return f"{value:.1%}" if column in PERCENT_COLUMNS else f"{value:.2f}"


def summary_table(metrics: pd.DataFrame, split: str, experiment: str) -> pd.DataFrame:
    """Baselines and one DQN experiment on one split; DQN as seed median [min, max]."""
    data = metrics.loc[metrics["split"].eq(split)]
    table = {}
    for strategy in STRATEGY_ORDER:
        rows = data.loc[data["strategy"].eq(strategy)]
        if strategy == "dqn":
            rows = rows.loc[rows["experiment"].eq(experiment)]
        cells = {}
        for column, title in COLUMN_TITLES.items():
            values = rows[column]
            text = format_value(column, values.median())
            if len(values) > 1:
                text += f" [{format_value(column, values.min())}, {format_value(column, values.max())}]"
            cells[title] = text
        label = plots.STRATEGY_LABELS[strategy]
        table[f"{label} ({len(rows)} seeds)" if strategy == "dqn" and len(rows) > 1 else label] = cells
    return pd.DataFrame(table).T


def compare(agent: pd.Series, rule: float, higher_is_better: bool = True) -> str:
    """Say whether the seeds beat a single baseline value: all, none or some of them."""
    better = agent > rule if higher_is_better else agent < rule
    if better.all():
        return "every seed beats it" if len(agent) > 1 else "the agent beats it"
    if not better.any():
        return "no seed beats it" if len(agent) > 1 else "the agent does not beat it"
    return f"{int(better.sum())} of {len(agent)} seeds beat it; the ordering varies with the training seed"


def findings(results: Results, split: str = "test") -> list[str]:
    """Plain comparison sentences computed from the metrics."""
    data = results.metrics.loc[results.metrics["split"].eq(split)]
    agent = data.loc[data["strategy"].eq("dqn") & data["experiment"].eq(results.base)]
    lines = []
    for baseline, name in (("jm_binary", "the JM 0/1 rule"), ("buy_and_hold", "buy-and-hold")):
        rule = data.loc[data["strategy"].eq(baseline)].iloc[0]
        lines.append(
            f"Sharpe: agent median {agent['sharpe'].median():.2f} against {rule['sharpe']:.2f} for "
            f"{name}; {compare(agent['sharpe'], rule['sharpe'])}."
        )
        lines.append(
            f"Maximum drawdown: agent median {agent['max_drawdown'].median():.1%} against "
            f"{rule['max_drawdown']:.1%} for {name}; "
            f"{compare(agent['max_drawdown'], rule['max_drawdown'], higher_is_better=False)}."
        )
    rule = data.loc[data["strategy"].eq("jm_binary")].iloc[0]
    # Sharpe ignores how much risk is taken, so exposure and turnover belong next to it.
    lines.append(
        f"Exposure and trading: the agent holds {agent['average_weight'].median():.0%} in the index on "
        f"average and turns over {agent['annual_turnover'].median():.1f}x a year; the JM 0/1 rule holds "
        f"{rule['average_weight']:.0%} and turns over {rule['annual_turnover']:.1f}x."
    )
    return lines


def crash_covered(results: Results) -> bool:
    """Whether the test split reaches into the crash window, so its figure has data."""
    test_dates = results.paths.loc[results.paths["split"].eq("test"), "date"]
    return bool(test_dates.between(pd.Timestamp(CRASH_WINDOW[0]), pd.Timestamp(CRASH_WINDOW[1])).any())


def regime_facts(frame: pd.DataFrame) -> str:
    """How many regime shifts the online labels contain, over how many years."""
    shifts = int(frame["regime"].ne(frame["regime"].shift()).sum()) - 1
    years = (frame.index[-1] - frame.index[0]).days / 365.25
    return f"{shifts} regime shifts in {years:.0f} years of online labels."


def figure_tag(fig: Figure, path: Path) -> str:
    """Save a figure next to the deck and embed the same PNG in it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    path.write_bytes(buffer.getvalue())
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{encoded}">'


def bullet_list(items: list[str]) -> str:
    """An HTML list with every item escaped."""
    return "<ul>" + "".join(f"<li>{html.escape(item)}</li>" for item in items) + "</ul>"


def split_dates(results: Results) -> list[str]:
    """First and last realized session of each split, from the evaluated paths."""
    spans = results.paths.loc[results.paths["strategy"].eq("buy_and_hold")].groupby("split")["date"]
    first, last = spans.min(), spans.max()
    return [f"{split.name.capitalize()}: {first[split.name]:%Y-%m-%d} to {last[split.name]:%Y-%m-%d}" for split in SPLITS]


def read_extra_metrics(paths: list[Path]) -> pd.DataFrame | None:
    """Load other markets' metrics, refusing files without the needed columns.

    Files from `src.international` hold one DQN design and no `experiment` column;
    files from `src.evaluate` plus a `market` column hold every experiment.
    """
    if not paths:
        return None
    frames = []
    for path in paths:
        extra = pd.read_csv(path)
        if missing := sorted(EXTRA_COLUMNS - set(extra.columns)):
            raise ValueError(f"{path} is missing columns {missing}")
        frames.append(extra.assign(strategy=extra["strategy"].replace(EXTRA_STRATEGY_NAMES)))
    return pd.concat(frames, ignore_index=True)


def other_markets_slide(extra: pd.DataFrame | None, base: str) -> str:
    """Test-split medians for markets evaluated outside this pipeline, or how to add them."""
    if extra is None or extra.empty:
        return bullet_list(
            [
                ("Germany (DAX) and Japan (Nikkei 225) rerun the frozen U.S. design on local "
                "total-return indices and local 3-month bills."),
                "No other markets were passed to this build. Run them, then rebuild with --extra-metrics.",
            ]
        )
    data = extra.loc[extra["split"].eq("test")]
    if "experiment" in data.columns:
        data = data.loc[data["strategy"].ne("dqn") | data["experiment"].eq(base)]
    columns = ["sharpe", "max_drawdown", "annual_turnover"]
    table = data.groupby(["market", "strategy"])[columns].median().reset_index()
    table["strategy"] = table["strategy"].map(lambda name: plots.STRATEGY_LABELS.get(name, name))
    for column in columns:
        table[column] = table[column].map(lambda value, column=column: format_value(column, value))
    table = table.set_index(["market", "strategy"]).rename(columns=COLUMN_TITLES)
    return "<p>Test split, DQN as seed median.</p>" + table.to_html(classes="metrics")


def method_bullets() -> tuple[list[str], list[str]]:
    """The signal and the MDP, written from the constants the pipeline runs on."""
    months = 12 // len(REFIT_MONTHS)
    sortino = " and ".join(str(halflife) for halflife in SORTINO_HALFLIVES)
    signal = [
        f"Features: EWM downside deviation (log, {DD_HALFLIFE}-day half-life), Sortino ratios ({sortino}-day).",
        (f"Official jumpmodels package, lambda {JUMP_PENALTY:g}, refit every {months} months on "
        f"{WINDOW_SESSIONS:,} sessions, online labels."),
    ]
    levels = ", ".join(f"{level:.0%}" for level in ACTION_LEVELS)
    mdp = [
        "State: three standardized features, regime label, drifted index weight, episode drawdown.",
        f"Action: index weight in {{{levels}}}; the rest earns the bill rate.",
        f"Reward: {REWARD_SCALE:g} x (net return - bill return - kappa x drawdown deepening).",
        f"Costs {COST_TEXT}. Signals act with a {EXECUTION_DELAY}-session delay.",
        f"Episodes: {EPISODE_SESSIONS} sessions from a random start in the training span.",
    ]
    return signal, mdp


def training_text(selection: dict[str, Any]) -> str:
    """Network and optimizer settings as trained."""
    return (
        f"DQN {list(NET_ARCH)}, lr {DQN_PARAMS['learning_rate']:g}, buffer {DQN_PARAMS['buffer_size']:,}, "
        f"gamma {DQN_PARAMS['gamma']:g}, {selection['total_steps']:,} steps, seeds {selection['seeds']}."
    )


def slides(results: Results, figures: Path, extra: pd.DataFrame | None) -> list[tuple[str, str, str]]:
    """(title, minutes, body) for each slide; the minutes add up to ten."""
    base, kappa, selection = results.base, results.selection["kappa"], results.selection

    def tag(fig: Figure, name: str) -> str:
        return figure_tag(fig, figures / f"{name}.png")

    experiments = selection["experiments"]
    kappa_names = [name for name in experiments if name.startswith("kappa_")]
    kappa_labels = [f"kappa = {name.removeprefix('kappa_')}" for name in kappa_names]
    state_names = [name for name in experiments if name.startswith("state_")] + [base]
    state_labels = [name.removeprefix("state_").replace("_", " + ") for name in state_names[:-1]] + ["full"]
    signal, mdp = method_bullets()
    crash = (
        tag(plots.crash_window(results.paths, results.frame, base, *CRASH_WINDOW), "crash_window")
        if crash_covered(results)
        else ""
    )
    return [
        ("Learning fractional allocations on jump-model regimes", "0.5", bullet_list([
            "Shu, Yu and Mulvey (2024) switch between an equity index and T-bills on a two-state jump model.",
            f"We replace the 0/1 switch with a DQN agent that picks one of {len(ACTION_LEVELS)} exposure levels.",
            f"The U.S. study selects the design. Germany and Japan test it with local equity and cash returns. Each market uses {len(selection['seeds'])} training seed(s).",
        ])),
        ("The paper's signal", "1",
         bullet_list([*signal, regime_facts(results.frame)]) + tag(plots.regime_overview(results.frame), "regime_overview")),
        ("The allocation problem as an MDP", "1", bullet_list(mdp)),
        ("How DQN assigns a value to each exposure", "0.75",
         '<p class="equation">Continuing transition: target = reward + γ × max<sub>a</sub> Q<sub>target</sub>(next state, a)</p>'
         + bullet_list([
             "Five outputs estimate discounted rewards for five target weights. Evaluation takes the largest output.",
             "Epsilon-greedy exploration varies training trades. Replay minibatches reuse transitions, and a separate target network stabilizes the learning target.",
             "The drawdown penalty changes the training reward. The equity curve always compounds the portfolio’s actual net returns.",
         ])),
        ("Experimental design", "0.5", bullet_list([
            *split_dates(results),
            training_text(selection),
            (f"Every {EVAL_EVERY:,} steps the greedy policy is scored; each run keeps its best validation-Sharpe "
            "checkpoint, and kappa is chosen on validation only."),
            "Holdout comparisons begin after the penalty and checkpoints are frozen on validation data.",
        ])),
        ("Training diagnostics", "0.75", tag(plots.training_curves(results.curves, base), "training_curves")),
        ("Reward design: the drawdown penalty", "0.75",
         f"<p>Validation selects kappa = {kappa:g}. Dots are seeds; bars are medians.</p>"
         + tag(plots.experiment_dots(results.metrics, kappa_names, kappa_labels), "kappa")),
        ("State ablation: does the agent need the label and its own position?", "0.75",
         tag(plots.experiment_dots(results.metrics, state_names, state_labels), "state_ablation")),
        ("Test split: strategy comparison", "1.5",
         summary_table(results.metrics, "test", base).to_html(classes="metrics")
         + tag(plots.equity_curves(results.paths, "test", base), "equity_test")),
        ("What the agent does", "0.75",
         tag(plots.allocation_paths(results.paths, results.frame, "test", base), "allocations_test") + crash),
        ("Policy by market state", "0.5",
         tag(plots.policy_heatmap(results.paths, results.frame, "test", base), "policy_heatmap")
         + tag(plots.action_histogram(results.paths, results.frame, "test", base), "action_histogram")),
        ("Other markets", "0.5", other_markets_slide(extra, base)),
        ("Findings and limits", "0.5", bullet_list(findings(results)) + bullet_list([
            "Each country contributes one realized path. Variation across seeds measures training variability on that history.",
            "The markets share global shocks. Quantifying uncertainty in their performance differences would require paired time-series inference.",
            f"Costs are a flat {COST_TEXT}; the cash leg is the lagged bill yield / (100 x {TRADING_DAYS}).",
        ])),
        ("Further work", "0.25", bullet_list([
            "Continuous weights (PPO, SAC) and distributional or CVaR objectives.",
            "Jump-model probabilities and macro signals in the state; walk-forward retraining.",
            "Block-bootstrap training paths to reduce overfitting to one history.",
        ])),
    ]


STYLE = """
* { box-sizing: border-box; }
body { margin: 0; color: #172b3d; background: #e4e9e8; font-family: "Segoe UI", Arial, sans-serif; }
.slide { position: relative; width: min(1280px, 100%); min-height: 720px; margin: 28px auto;
         padding: 35px 48px 40px; background: #fff; border-top: 7px solid #126f72; break-after: page; }
h1 { color: #14324b; font-size: clamp(26px, 3vw, 38px); line-height: 1.12; margin: 0 90px 22px 0; }
.minutes { float: right; font-size: 14px; color: #48615f; font-variant-numeric: tabular-nums; }
ul { max-width: 1080px; padding-left: 1.3em; }
li { font-size: 22px; line-height: 1.4; margin: 9px 0; } p { font-size: 20px; line-height: 1.35; }
.equation { border-left: 5px solid #137377; padding: 18px; background: #eaf4f1; font-size: 30px; }
.slide:first-child { color: #ebf6f4; background: #15344b; display: flow-root; padding-top: 80px; }
.slide:first-child h1 { font-size: clamp(38px, 5vw, 64px); color: #fff; max-width: 1000px; }
.slide:first-child .minutes { color: #b7d1cd; }
img { display: block; object-fit: contain; width: auto; max-width: 100%; max-height: 495px; margin: 12px auto; }
.slide:has(img + img) img { display: inline-block; width: 49%; height: 390px; vertical-align: middle; }
.slide:has(table) img { max-height: 330px; }
.slide:has(ul) img { max-height: 385px; }
table { border-collapse: collapse; font-size: 16px; font-variant-numeric: tabular-nums; margin: 8px 0; }
th, td { padding: 5px 8px; border-bottom: 1px solid #d9e3e1; text-align: right; }
th { color: #174f57; } .slide table { max-width: 100%; }
@media (max-width: 820px) { .slide { padding: 22px; min-height: 0; overflow-x: auto; } li { font-size: 18px; } }
@page { size: 13.333in 7.5in; margin: 0; }
@media print { body { background: #fff; } .slide { width: 13.333in; height: 7.5in; min-height: 0; margin: 0;
             print-color-adjust: exact; -webkit-print-color-adjust: exact; } .slide:last-child { break-after: auto; } }
"""
SCRIPT = """
document.addEventListener('keydown', (event) => {
  const slides = [...document.querySelectorAll('.slide')];
  const current = slides.reduce((closest, slide, i) =>
    Math.abs(slide.getBoundingClientRect().top) < Math.abs(slides[closest].getBoundingClientRect().top) ? i : closest, 0);
  const step = {ArrowRight: 1, ArrowDown: 1, PageDown: 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1}[event.key];
  if (step === undefined) return;
  event.preventDefault();
  const target = slides[Math.min(Math.max(current + step, 0), slides.length - 1)];
  target.scrollIntoView({behavior: 'smooth'});
});
"""


def render(results: Results, out_dir: Path, extra: pd.DataFrame | None) -> Path:
    """Write the figures and the deck; return the deck's path."""
    plt.switch_backend("Agg")  # files only, never a window
    plots.apply_style()
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sections = "".join(
        f'<section class="slide"><span class="minutes">{minutes} min</span><h1>{html.escape(title)}</h1>{body}</section>'
        for title, minutes, body in slides(results, figures, extra)
    )
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>DRL regime allocation</title>'
        f"<style>{STYLE}</style></head><body>{sections}<script>{SCRIPT}</script></body></html>"
    )
    path = out_dir / "presentation.html"
    path.write_text(page, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra-metrics", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    settings = Settings.from_env()
    path = render(Results.load(settings.results_dir), settings.results_dir / REPORT_DIR, read_extra_metrics(args.extra_metrics))
    print(f"Slides: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
