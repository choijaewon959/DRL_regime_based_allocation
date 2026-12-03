"""Daily return schema and the one loader every research step uses.

`prepare_daily_data` turns a total-return level and a bill yield into
next-session-aligned returns for the Bloomberg refresh. U.S. research code
reads the saved Bloomberg parquet only through `load_daily`, which refuses any file
whose metadata does not name the S&P 500 total-return index and the 3-month bill.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
TRADING_DAYS = 252  # sessions per year, the project's annualization and cash convention

# SPXT is S&P DJI's total-return S&P 500. SPX (price only) drops dividends, roughly
# 2% a year, so it must never stand in for SPXT.
TOTAL_RETURN_TICKER = "SPXT Index"
BILL_YIELD_TICKER = "USGG3M Index"
PARQUET_SUFFIX = "_daily.parquet"
METADATA_SUFFIX = "_metadata.json"
DAILY_COLUMNS = (
    "adjusted_close",
    "treasury_yield_pct",
    "lagged_treasury_yield_pct",
    "asset_return",
    "cash_return",
    "excess_return",
)


class DatasetError(ValueError):
    """A saved dataset is missing, mislabelled or malformed."""


def prepare_daily_data(prices: pd.DataFrame, yields: pd.Series) -> pd.DataFrame:
    """Build close-to-close returns indexed by their realization date.

    Yields are annualized percentages. Forward-fill on the union of source dates
    before aligning to equity sessions, then lag by one equity session. Never
    backfill yields or prices. An action at close t must use the return at t+1.

    Args:
        prices: Must hold a positive `adjusted_close` column (a total-return level).
        yields: Annualized bill yield in percent.

    Returns:
        One row per equity session with a previous price and a usable lagged yield.

    Raises:
        ValueError: On duplicate dates, empty inputs or invalid prices.
    """
    prices = prices.sort_index().copy()
    yields = yields.sort_index()
    if prices.index.has_duplicates or yields.index.has_duplicates:
        raise ValueError("Source dates must be unique.")
    if prices.empty or yields.dropna().empty:
        raise ValueError("Prices and Treasury yields must contain observations.")
    if prices["adjusted_close"].isna().any() or (prices["adjusted_close"] <= 0).any():
        raise ValueError("Adjusted prices must be present and positive.")

    calendar = prices.index.union(yields.index).sort_values()
    daily_yield = yields.reindex(calendar).ffill().reindex(prices.index)
    prices["treasury_yield_pct"] = daily_yield
    prices["lagged_treasury_yield_pct"] = daily_yield.shift(1)
    prices["asset_return"] = prices["adjusted_close"].pct_change(fill_method=None)
    prices["cash_return"] = prices["lagged_treasury_yield_pct"] / (100 * TRADING_DAYS)
    prices["excess_return"] = prices["asset_return"] - prices["cash_return"]
    return prices.dropna(subset=["asset_return", "cash_return"])


def metadata_path(parquet_path: Path) -> Path:
    """Sidecar metadata file for a `<stem>_daily.parquet` dataset."""
    if not parquet_path.name.endswith(PARQUET_SUFFIX):
        raise DatasetError(f"{parquet_path.name} must end with {PARQUET_SUFFIX}")
    stem = parquet_path.name.removesuffix(PARQUET_SUFFIX)
    return parquet_path.with_name(stem + METADATA_SUFFIX)


def load_daily(path: str | Path) -> pd.DataFrame:
    """Read the saved Bloomberg daily dataset. The only data entry point downstream.

    Raises:
        DatasetError: If the parquet or its metadata is missing, the metadata names
            another index or yield (for example price-only `SPX Index`), or the
            frame lacks the daily schema or has unordered dates.
    """
    path = Path(path)
    sidecar = metadata_path(path)
    if not path.exists() or not sidecar.exists():
        raise DatasetError(
            f"Need {path} and {sidecar.name}. Run `uv run python -m src.prepare_data` "
            "with USE_BBG=true on a Terminal machine, or copy the files in."
        )
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    tickers = (metadata.get("ticker"), metadata.get("yield_ticker"))
    if tickers != (TOTAL_RETURN_TICKER, BILL_YIELD_TICKER):
        raise DatasetError(
            f"{sidecar.name} names {tickers}; research needs "
            f"({TOTAL_RETURN_TICKER!r}, {BILL_YIELD_TICKER!r})."
        )
    daily = pd.read_parquet(path)
    if missing := sorted(set(DAILY_COLUMNS) - set(daily.columns)):
        raise DatasetError(f"{path.name} is missing columns {missing}")
    if not daily.index.is_monotonic_increasing or daily.index.has_duplicates:
        raise DatasetError(f"{path.name} must have unique, increasing dates.")
    return daily
