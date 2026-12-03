"""Bloomberg reshaping, the raw-adjustment request and the USE_BBG switch, without a Terminal."""

import sys
import types
from datetime import date

import pandas as pd
import pytest

from src.international_data import MARKETS, Market, RefreshError, bloomberg_history, main, refresh_market
from src.market_data import SPXT_FIRST_CLOSE, TOTAL_RETURN_TICKER, US_HISTORY_FIELD, US_HISTORY_TICKER, load_daily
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


@pytest.mark.parametrize("end", [date(1989, 9, 8), date(1989, 9, 12)], ids=["historical-only", "crosses-splice"])
def test_us_history_preserves_first_and_splice_returns(tmp_path, end):
    us = MARKETS[Market.US]
    dates = pd.to_datetime(["1989-09-06", "1989-09-07", "1989-09-08", "1989-09-11", "1989-09-12"])
    fields = {
        (US_HISTORY_TICKER, US_HISTORY_FIELD): pd.Series([100, 101, 103, 104], index=dates[:4]),
        (TOTAL_RETURN_TICKER, "PX_LAST"): pd.Series([52, 53], index=dates[3:]),
        (us.yield_ticker, us.yield_field): pd.Series([4, 5, 6, 7, 8], index=dates),
    }

    def history(ticker, field, start, stop):
        return fields[ticker, field].loc[str(start):str(stop)]

    refresh_market(us, tmp_path, date(1989, 9, 7), end, history)
    daily = load_daily(us.parquet_path(tmp_path))
    expected = [101 / 100 - 1, 103 / 101 - 1, 104 / 103 - 1, 53 / 52 - 1]
    requested = dates[(dates >= "1989-09-07") & (dates <= pd.Timestamp(end))]
    assert daily.index.equals(requested)
    assert daily.asset_return.tolist() == pytest.approx(expected[:len(requested)])
    assert daily.cash_return.iloc[0] == pytest.approx(4 / 25200)
    if end > SPXT_FIRST_CLOSE:
        assert daily.adjusted_close.loc["1989-09-11"] == 52


def test_us_cash_lag_skips_september_2001_closure(tmp_path):
    us = MARKETS[Market.US]
    dates = pd.bdate_range("2001-09-07", "2001-09-17")
    levels = pd.Series([99, 100, 100, 100, 100, 100, 95], index=dates)
    yields = pd.Series([3, 4, 3.9, 3.8, 3.7, 3.6, 3.5], index=dates)
    daily = refresh_market(us, tmp_path, dates[0].date(), dates[-1].date(),
                           lambda ticker, field, start, end: levels if ticker == us.index_ticker else yields)
    assert daily.index.equals(dates[[1, -1]])
    assert daily.asset_return.iloc[-1] == pytest.approx(-0.05)
    assert daily.cash_return.iloc[-1] == pytest.approx(4 / 25200)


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
