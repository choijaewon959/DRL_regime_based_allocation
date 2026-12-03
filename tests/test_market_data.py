"""Return timing, missing-yield handling and the guarded loader, without network access."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.market_data import DatasetError, load_daily, prepare_daily_data


def test_yields_are_lagged_and_forward_filled():
    # Monday's missing yield carries Friday's. Tuesday's higher yield cannot
    # affect Tuesday's cash return.
    dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])
    prices = pd.DataFrame({"adjusted_close": [100, 102, 101, 103]}, index=dates)
    yields = pd.Series([5.0, float("nan"), 6.0, 7.0], index=dates)
    daily = prepare_daily_data(prices, yields)
    assert list(daily["lagged_treasury_yield_pct"]) == [5.0, 5.0, 6.0]
    assert daily.iloc[0]["asset_return"] == pytest.approx(0.02)
    assert daily.iloc[0]["cash_return"] == pytest.approx(5 / 25200)
    assert daily.iloc[0]["excess_return"] == pytest.approx(0.02 - 5 / 25200)


def test_missing_initial_yield_is_never_backfilled():
    dates = pd.date_range("2024-01-08", periods=4, freq="B")
    prices = pd.DataFrame({"adjusted_close": [100, 101, 102, 103]}, index=dates)
    yields = pd.Series([5.0, 6.0], index=dates[2:])
    daily = prepare_daily_data(prices, yields)
    assert list(daily.index) == [dates[3]]
    assert daily.iloc[0]["cash_return"] == pytest.approx(5 / 25200)


def test_yield_observed_on_an_equity_holiday_is_retained():
    dates = pd.to_datetime(["2024-03-28", "2024-04-01", "2024-04-02"])
    prices = pd.DataFrame({"adjusted_close": [100, 101, 102]}, index=dates)
    yields = pd.Series([5.0, 5.5], index=pd.to_datetime(["2024-03-28", "2024-03-29"]))
    daily = prepare_daily_data(prices, yields)
    assert list(daily["lagged_treasury_yield_pct"]) == [5.0, 5.5]


@pytest.mark.parametrize("invalid_price", [0, -1, float("nan")], ids=["zero", "negative", "missing"])
def test_invalid_prices_are_rejected(invalid_price):
    date = pd.Timestamp("2024-01-08")
    with pytest.raises(ValueError):
        prepare_daily_data(
            pd.DataFrame({"adjusted_close": [invalid_price]}, index=[date]),
            pd.Series([5.0], index=[date]),
        )


def test_duplicate_dates_are_rejected():
    date = pd.Timestamp("2024-01-08")
    duplicate = pd.DataFrame({"adjusted_close": [100, 101]}, index=[date, date])
    with pytest.raises(ValueError):
        prepare_daily_data(duplicate, pd.Series([5.0], index=[date]))


def save_dataset(folder: Path, ticker: str) -> Path:
    dates = pd.date_range("2024-01-08", periods=3, freq="B")
    prices = pd.DataFrame({"adjusted_close": [100.0, 101.0, 102.0]}, index=dates)
    daily = prepare_daily_data(prices, pd.Series([5.0, 5.0, 5.0], index=dates))
    path = folder / "index_daily.parquet"
    daily.to_parquet(path)
    metadata = {"ticker": ticker, "yield_ticker": "USGG3M Index"}
    (folder / "index_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def test_loader_round_trips_a_total_return_dataset(tmp_path):
    path = save_dataset(tmp_path, "SPXT Index")
    assert load_daily(path)["asset_return"].tolist() == pytest.approx([0.01, 1 / 101])


def test_price_only_spx_cannot_stand_in_for_spxt(tmp_path):
    # SPX omits dividends; a silent swap would understate every return by ~2%/yr.
    path = save_dataset(tmp_path, "SPX Index")
    with pytest.raises(DatasetError):
        load_daily(path)


def test_dataset_without_metadata_is_rejected(tmp_path):
    path = save_dataset(tmp_path, "SPXT Index")
    (tmp_path / "index_metadata.json").unlink()
    with pytest.raises(DatasetError):
        load_daily(path)
