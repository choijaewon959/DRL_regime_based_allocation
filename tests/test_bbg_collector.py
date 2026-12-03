"""Bloomberg reshaping, the raw-adjustment request and the USE_BBG switch, without a Terminal."""

from datetime import date
import json
import sys
import types

import pandas as pd
import pytest

from src.bbg_collector import BBG_RAW, build_daily, collect_bloomberg, series_from_long
from src.market_data import load_daily
from src.settings import Settings, SettingsError


def long_frame() -> pd.DataFrame:
    """Mimic xbbg's long format: string values, rows out of date order."""
    rows = [
        ("SPXT Index", "2024-01-09", "PX_LAST", "101.0"),
        ("SPXT Index", "2024-01-05", "PX_LAST", "100.0"),
        ("SPXT Index", "2024-01-08", "PX_LAST", "102.0"),
        ("USGG3M Index", "2024-01-05", "PX_LAST", "5.0"),
        ("USGG3M Index", "2024-01-08", "PX_LAST", "6.0"),
        ("USGG3M Index", "2024-01-09", "PX_LAST", "7.0"),
    ]
    return pd.DataFrame(rows, columns=["ticker", "date", "field", "value"])


def test_returns_use_sorted_levels_and_the_previous_session_yield():
    daily = build_daily(long_frame())
    assert list(daily.index) == list(pd.to_datetime(["2024-01-08", "2024-01-09"]))
    assert daily["asset_return"].tolist() == pytest.approx([0.02, 101 / 102 - 1])
    assert daily["cash_return"].tolist() == pytest.approx([5 / 25200, 6 / 25200])


def test_missing_ticker_is_an_error():
    with pytest.raises(RuntimeError):
        series_from_long(long_frame(), "DAX Index")


def test_pull_requests_raw_spxt_and_saves_a_loadable_parquet(tmp_path, monkeypatch):
    # Terminal defaults (DPDF) could adjust an already total-return level a second time.
    calls = []

    def fake_bdh(tickers, field, **kwargs):
        calls.append((tickers, field, kwargs))
        return long_frame()

    fake_xbbg = types.ModuleType("xbbg")
    fake_xbbg.blp = types.SimpleNamespace(bdh=fake_bdh)
    monkeypatch.setitem(sys.modules, "xbbg", fake_xbbg)
    monkeypatch.setattr("src.bbg_collector.version", lambda name: "test")

    path = collect_bloomberg(tmp_path / "spxt_index_daily.parquet", date(2024, 1, 1), date(2024, 1, 9))

    (tickers, _, kwargs), = calls
    assert tickers == ["SPXT Index", "USGG3M Index"]
    assert {key: kwargs[key] for key in BBG_RAW} == BBG_RAW
    assert (kwargs["start_date"], kwargs["end_date"]) == ("2024-01-01", "2024-01-09")
    assert len(load_daily(path)) == 2
    metadata = json.loads((tmp_path / "spxt_index_metadata.json").read_text(encoding="utf-8"))
    assert metadata["ticker"] == "SPXT Index"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("false", False), ("TRUE", True), ("1", True)],
    ids=["unset", "false", "true-uppercase", "one"],
)
def test_use_bbg_defaults_to_offline(raw, expected):
    env = {} if raw is None else {"USE_BBG": raw}
    assert Settings.from_env(env).use_bbg is expected


def test_use_bbg_typo_is_an_error_not_a_silent_choice():
    with pytest.raises(SettingsError):
        Settings.from_env({"USE_BBG": "ture"})
