"""Refresh the Bloomberg parquet: SPXT and the 3-month bill yield.

Only `src.prepare_data` calls this, when USE_BBG=true, on a machine with a
logged-in Terminal. Everything downstream reads the saved parquet through
`src.market_data.load_daily`, so no Terminal is needed after the pull.

SPXT is the S&P 500 total-return index. S&P DJI reinvests every constituent's
dividends across the index on the ex-date, and constituent corporate actions do
not move the level: a split changes shares and price together, and other actions
go through the index divisor (S&P U.S. Indices and Index Mathematics
methodologies). The level is therefore already the adjusted price. The request
asks Bloomberg for raw values so nothing is adjusted twice.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.market_data import (
    BILL_YIELD_TICKER,
    TOTAL_RETURN_TICKER,
    metadata_path,
    prepare_daily_data,
)
from src.market_data import (
    load_daily as load_daily,  # noqa: PLC0414 - retain the original public import path
)

FIELD = "PX_LAST"
# Raw history: no cash-dividend or capital-change adjustment from the Terminal, whose
# defaults (DPDF) differ between users. SPXT already includes dividends.
BBG_RAW = {"CshAdjNormal": False, "CshAdjAbnormal": False, "CapChg": False}


def series_from_long(long: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract one ticker's PX_LAST history from xbbg's long-format result."""
    rows = long.loc[(long["ticker"] == ticker) & (long["field"] == FIELD)]
    if rows.empty:
        raise RuntimeError(f"Bloomberg returned no {FIELD} history for {ticker}.")
    values = pd.to_numeric(rows["value"], errors="raise")
    values.index = pd.DatetimeIndex(pd.to_datetime(rows["date"])).normalize()
    values.index.name = "date"
    return values.sort_index().dropna().astype(float)


def build_daily(long: pd.DataFrame) -> pd.DataFrame:
    """Turn the long-format pull into the project's daily return schema."""
    prices = series_from_long(long, TOTAL_RETURN_TICKER).to_frame("adjusted_close")
    yields = series_from_long(long, BILL_YIELD_TICKER)
    return prepare_daily_data(prices, yields)


def collect_bloomberg(path: Path, start: date, end: date) -> Path:
    """Download both series, save the parquet and its metadata, return the path.

    Args:
        path: Target `<stem>_daily.parquet`; the metadata JSON goes beside it.
        start: First requested date.
        end: Last requested date, inclusive. Use a completed session so the
            last level is a close, not an intraday price.
    """
    from xbbg import blp

    if start >= end:
        raise ValueError("Start must be earlier than the end date.")
    long = blp.bdh(
        [TOTAL_RETURN_TICKER, BILL_YIELD_TICKER],
        FIELD,
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        backend="pandas",
        CshAdjNormal=BBG_RAW["CshAdjNormal"],
        CshAdjAbnormal=BBG_RAW["CshAdjAbnormal"],
        CapChg=BBG_RAW["CapChg"],
    )
    daily = build_daily(long)

    path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(path)
    metadata = {
        "ticker": TOTAL_RETURN_TICKER,
        "yield_ticker": BILL_YIELD_TICKER,
        "field": FIELD,
        "adjustment": "raw: " + ", ".join(f"{key}={value}" for key, value in BBG_RAW.items()),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "first_date": pd.DatetimeIndex(daily.index)[0].date().isoformat(),
        "last_date": pd.DatetimeIndex(daily.index)[-1].date().isoformat(),
        "rows": len(daily),
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "versions": {name: version(name) for name in ("pandas", "xbbg", "blpapi")},
        "cash_return_formula": "previous equity-session yield / (100 * 252)",
    }
    metadata_path(path).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path
