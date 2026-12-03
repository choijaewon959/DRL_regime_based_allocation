"""Bloomberg reshaping, the raw-adjustment request and the USE_BBG switch, without a Terminal."""

import sys
import types
from datetime import date

import pandas as pd
import pytest

from src.international_data import RefreshError, bloomberg_history, main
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


def test_us_refresh_and_offline_read_use_the_configured_file(tmp_path, monkeypatch):
    calls = []

    def fake_bdh(ticker, field, **kwargs):
        calls.append((ticker, field, kwargs))
        return long_frame()

    sdk = types.ModuleType("xbbg")
    sdk.blp = types.SimpleNamespace(bdh=fake_bdh)
    monkeypatch.setitem(sys.modules, "xbbg", sdk)
    path = tmp_path / "custom_daily.parquet"
    monkeypatch.setenv("BBG_PARQUET", str(path))
    monkeypatch.setenv("USE_BBG", "true")
    monkeypatch.setattr(sys, "argv", ["international_data", "--markets", "us", "--start", "2024-01-01", "--end", "2024-01-09"])
    assert main() == 0
    assert [(ticker, field) for ticker, field, _ in calls] == [("SPXT Index", "PX_LAST"), ("USGG3M Index", "PX_LAST")]
    for _, _, kwargs in calls:
        assert (kwargs["start_date"], kwargs["end_date"]) == ("2024-01-01", "2024-01-09")
        assert all(kwargs[key] is False for key in ("CshAdjNormal", "CshAdjAbnormal", "CapChg"))
    daily = load_daily(path)
    assert list(daily.index) == list(pd.to_datetime(["2024-01-08", "2024-01-09"]))
    assert daily["asset_return"].tolist() == pytest.approx([0.02, 101 / 102 - 1])
    assert daily["cash_return"].tolist() == pytest.approx([5 / 25200, 6 / 25200])
    monkeypatch.setenv("USE_BBG", "false")
    assert main() == 0
    assert len(calls) == 2


def test_history_rejects_an_absent_ticker(monkeypatch):
    sdk = types.ModuleType("xbbg")
    sdk.blp = types.SimpleNamespace(bdh=lambda *args, **kwargs: long_frame())
    monkeypatch.setitem(sys.modules, "xbbg", sdk)
    with pytest.raises(RefreshError, match="no PX_LAST history"):
        bloomberg_history("DAX Index", "PX_LAST", date(2024, 1, 1), date(2024, 1, 9))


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
