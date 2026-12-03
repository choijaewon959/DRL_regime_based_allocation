"""Holdout evaluation replays the frozen runs exactly, and a one-seed study renders a complete deck."""

import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    BASELINES,
    EVALUATION_DIR,
    EvaluationError,
    evaluate,
    evaluate_baselines,
    load_selection,
    save,
)
from src.market_frame import TRAIN, VALIDATION, decision_dates
from src.report import Results, read_extra_metrics, render
from src.train import SUMMARY_FILE, run_dir
from tests.synthetic_runs import (
    SEED,
    long_daily,
    long_frame,
    tiny_config,
    train_one_seed,
)

STRATEGIES = 4  # three baselines and the agent
SPLIT_COUNT = 3


@pytest.fixture(scope="module")
def frame():
    return long_frame(long_daily())


@pytest.fixture(scope="module")
def trained(frame, tmp_path_factory):
    return train_one_seed(frame, tmp_path_factory.mktemp("results"))


@pytest.fixture(scope="module")
def evaluated(frame, trained):
    evaluation = evaluate(frame, load_selection(trained), trained)
    save(evaluation, frame, trained / EVALUATION_DIR)
    return evaluation


def test_evaluation_scores_every_strategy_once_per_split(evaluated):
    counts = evaluated.metrics.groupby(["strategy", "split"]).size()
    assert len(counts) == STRATEGIES * SPLIT_COUNT
    assert set(counts) == {1}
    assert evaluated.metrics.drop(columns="seed").notna().all().all()


def test_a_rule_warming_up_in_training_holds_cash(frame, monkeypatch):
    training = decision_dates(frame, TRAIN)
    always_full = BASELINES["buy_and_hold"]
    monkeypatch.setitem(
        BASELINES, "fractional_rule", lambda signals: always_full(signals).where(~signals.index.isin(training))
    )
    _, paths = evaluate_baselines(frame)
    rule = pd.concat(paths).query("strategy == 'fractional_rule'").groupby("split")["weight"]
    assert rule.max()[TRAIN.name] == 0.0
    assert rule.min()[VALIDATION.name] > 0.0


def test_a_rule_without_weights_after_training_stops_the_evaluation(frame, monkeypatch):
    monkeypatch.setitem(BASELINES, "fractional_rule", lambda signals: pd.Series(np.nan, index=signals.index))
    with pytest.raises(EvaluationError, match="validation"):
        evaluate_baselines(frame)


def international_style(metrics: pd.DataFrame, market: str) -> pd.DataFrame:
    """The layout `src.international` writes: a market column, no experiment column."""
    renamed = metrics.assign(market=market, strategy=metrics["strategy"].replace({"fractional_rule": "fractional"}))
    return renamed.drop(columns="experiment")


def test_a_one_seed_deck_renders_every_figure_and_other_markets(trained, evaluated, tmp_path):
    path = tmp_path / "metrics.csv"
    international_style(evaluated.metrics, "Germany").to_csv(path, index=False)
    out = trained / "report"
    deck = render(Results.load(trained), out, extra=read_extra_metrics([path])).read_text(encoding="utf-8")
    text = re.sub(r"data:image/png;base64,[^\"]+", "", deck)
    assert not re.search(r"\bnan\b", text, re.IGNORECASE)
    assert "Germany" in text
    assert "Fractional rule" in text.split("Other markets")[1]
    embedded = deck.count("data:image/png;base64,")
    assert embedded == len(list((out / "figures").glob("*.png")))


def test_other_market_files_need_a_market_column(evaluated, tmp_path):
    path = tmp_path / "metrics.csv"
    evaluated.metrics.to_csv(path, index=False)
    with pytest.raises(ValueError, match="market"):
        read_extra_metrics([path])


def test_a_changed_training_record_fails_the_replay_check(frame, trained, tmp_path):
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True)
    summary_path = run_dir(tmp_path, tiny_config().name, SEED) / SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["validation"]["sharpe"] += 0.01
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(EvaluationError):
        evaluate(frame, load_selection(tmp_path), tmp_path)


def test_evaluation_refuses_to_run_without_a_frozen_selection(tmp_path):
    with pytest.raises(EvaluationError):
        load_selection(tmp_path)
