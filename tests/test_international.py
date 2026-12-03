"""International markets: registry guards, the USE_BBG refresh and offline equality."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.bbg_collector import BBG_RAW
from src.international_data import (
    MARKETS,
    PRICE_FIELD,
    Market,
    RefreshError,
    bloomberg_history,
    load_market,
    refresh_market,
)
from src.market_data import DEFAULT_DATA_DIR, DatasetError, load_daily, metadata_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DE = MARKETS[Market.DE]
SESSIONS = pd.bdate_range("2024-01-08", periods=4)
END = date(2024, 1, 11)


def fake_history(levels: list[float], yields: list[float], level_dates=SESSIONS, yield_dates=SESSIONS):
    """A Bloomberg stand-in that only answers the DAX level and the German bill yield."""
    answers = {
        (DE.index_ticker, PRICE_FIELD): pd.Series(levels, index=level_dates),
        (DE.yield_ticker, DE.yield_field): pd.Series(yields, index=yield_dates),
    }

    def history(ticker: str, field: str, start: date, end: date) -> pd.Series:
        return answers[(ticker, field)]

    return history


def saved_bytes(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}


@pytest.fixture
def saved_dax(tmp_path: Path) -> Path:
    refresh_market(DE, tmp_path, date(2024, 1, 1), END, fake_history([100, 101, 99.99, 102], [-0.5, -0.5, -0.4, -0.4]))
    return tmp_path


def test_refresh_saves_what_the_offline_loader_reads(saved_dax):
    # Catches asking Bloomberg for the bill's price instead of its yield (the fake has
    # no answer for it), a sign slip on negative yields, and an offline read that
    # differs from the pull.
    daily = load_market(DE, saved_dax)
    assert daily["asset_return"].iloc[0] == pytest.approx(0.01)
    assert daily["cash_return"].iloc[0] == pytest.approx(-0.5 / 25200)
    assert daily["excess_return"].iloc[0] == pytest.approx(0.01 + 0.5 / 25200)
    metadata = json.loads(metadata_path(DE.parquet_path(saved_dax)).read_text(encoding="utf-8"))
    assert (metadata["ticker"], metadata["yield_field"], metadata["currency"]) == ("DAX Index", "YLD_YTM_MID", "EUR")


@pytest.mark.parametrize(
    ("key", "wrong"),
    [("ticker", "DAXK Index"), ("yield_field", PRICE_FIELD), ("rows", 99)],
    ids=["price-only-dax", "bill-price-not-yield", "interrupted-refresh"],
)
def test_mislabelled_dataset_is_rejected(saved_dax, key, wrong):
    # DAXK drops dividends; a bill's PX_LAST can be a price near 100; a sidecar whose
    # coverage disagrees with the parquet means the pair was not replaced together.
    sidecar = metadata_path(DE.parquet_path(saved_dax))
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    sidecar.write_text(json.dumps(metadata | {key: wrong}), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_market(DE, saved_dax)


@pytest.mark.parametrize(
    ("history", "end", "error"),
    [
        (fake_history([100, 101, 102, 103], [3.0] * 4), date(2024, 3, 1), RefreshError),
        (fake_history([100, 101, 102, 103], [3.0], yield_dates=pd.DatetimeIndex(["2023-12-01"])), END, RefreshError),
        (fake_history([101, 102, 103], [3.0] * 3, SESSIONS[1:], SESSIONS[1:]), END, RefreshError),
        (fake_history([100, 101, 102], [3.0] * 3, SESSIONS[:3], SESSIONS[:3]), date(2024, 1, 10), RefreshError),
        (fake_history([100, 101, 102, 103], [3.0] * 4, SESSIONS[[0, 0, 2, 3]]), END, RefreshError),
        (fake_history([100, 101, 102, 103], [99.9] * 4), END, DatasetError),
    ],
    ids=["index-feed-stale", "bill-feed-stale", "starts-later", "ends-earlier", "duplicate-dates", "bill-price-as-yield"],
)
def test_rejected_refresh_leaves_saved_files_untouched(saved_dax, history, end, error):
    # A dead bill feed would be forward-filled into a frozen cash return, and a pull
    # that lost sessions would shorten every training window. Either way the saved
    # pair must survive byte for byte, with no staged files left behind.
    before = saved_bytes(saved_dax)
    with pytest.raises(error):
        refresh_market(DE, saved_dax, date(2024, 1, 1), end, history)
    assert saved_bytes(saved_dax) == before


def test_longer_refresh_replaces_the_saved_pair(saved_dax):
    # Catches a shrink check that also refuses growth, and a replace that fails over an
    # existing file (Windows).
    sessions = pd.bdate_range("2024-01-08", periods=5)
    longer = fake_history([100, 101, 99.99, 102, 103], [-0.5] * 5, sessions, sessions)
    refresh_market(DE, saved_dax, date(2024, 1, 1), date(2024, 1, 12), longer)
    assert load_market(DE, saved_dax).index[-1] == sessions[-1]
    assert sorted(path.name for path in saved_dax.iterdir()) == ["dax_index_daily.parquet", "dax_index_metadata.json"]


def test_bloomberg_request_is_raw_and_reads_any_field_case(monkeypatch):
    # Terminal defaults (DPDF) could adjust a level a second time, and xbbg may echo
    # the field in another case than requested, which would look like "no history".
    calls = []

    def fake_bdh(ticker, field, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame(
            [(DE.yield_ticker, "2024-01-09", "yld_ytm_mid", "-0.4"), (DE.yield_ticker, "2024-01-08", "yld_ytm_mid", "-0.5")],
            columns=["ticker", "date", "field", "value"],
        )

    fake_xbbg = types.ModuleType("xbbg")
    fake_xbbg.blp = types.SimpleNamespace(bdh=fake_bdh)  # ty: ignore[missing-attribute]
    monkeypatch.setitem(sys.modules, "xbbg", fake_xbbg)

    yields = bloomberg_history(DE.yield_ticker, DE.yield_field, date(2024, 1, 1), END)

    assert yields.tolist() == [-0.5, -0.4]
    (kwargs,) = calls
    assert {key: kwargs[key] for key in BBG_RAW} == BBG_RAW
    assert (kwargs["start_date"], kwargs["end_date"]) == ("2024-01-01", "2024-01-11")


def test_offline_path_imports_neither_bloomberg_nor_yahoo():
    # USE_BBG=false must run on a machine without a Terminal and never reach Yahoo.
    probe = "import sys, src.international_data; print(sorted({'xbbg', 'blpapi', 'yfinance'} & set(sys.modules)))"
    result = subprocess.run([sys.executable, "-c", probe], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


SAVED = DEFAULT_DATA_DIR / "bloomberg"


@pytest.mark.parametrize("market", list(Market))
def test_saved_snapshots_match_the_registry(market):
    # The committed snapshots (licensed, local to this repository) must pass the guarded
    # reader, and for the U.S. it must agree exactly with the U.S. pipeline's loader.
    source = MARKETS[market]
    if not source.parquet_path(SAVED).exists():
        pytest.skip(f"{source.parquet_path(SAVED).name} not present")
    daily = load_market(source, SAVED)
    if market is Market.US:
        pd.testing.assert_frame_equal(daily, load_daily(source.parquet_path(SAVED)))
