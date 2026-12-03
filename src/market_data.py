"""Build aligned daily equity and cash returns and validate saved market snapshots."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
TRADING_DAYS = 252  # sessions per year, the project's annualization and cash convention

# SPX's PX_LAST drops dividends. Its gross-dividend field supplies earlier history.
TOTAL_RETURN_TICKER = "SPXT Index"
US_HISTORY_TICKER = "SPX Index"
US_HISTORY_FIELD = "TOT_RETURN_INDEX_GROSS_DVDS"
SPXT_FIRST_CLOSE = date(1989, 9, 11)
BILL_YIELD_TICKER = "USGG3M Index"
# 3-month bill yields in these markets have stayed far inside this since 1970. A bill
# price (near 100) saved under a yield field fails it.
MAX_ABS_YIELD_PCT = 25.0
PRICE_FIELD = "PX_LAST"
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


def validate_daily(daily: pd.DataFrame, label: str) -> None:
    """Check the daily schema and value ranges at a file or Bloomberg boundary.

    Raises:
        DatasetError: On missing columns, unordered dates, non-finite values,
            non-positive levels or a yield outside +/-MAX_ABS_YIELD_PCT.
    """
    if daily.empty or not isinstance(daily.index, pd.DatetimeIndex) or daily.index.hasnans:
        raise DatasetError(f"{label} must have observations with valid session dates.")
    if missing := sorted(set(DAILY_COLUMNS) - set(daily.columns)):
        raise DatasetError(f"{label} is missing columns {missing}")
    if not daily.index.is_monotonic_increasing or daily.index.has_duplicates:
        raise DatasetError(f"{label} must have unique, increasing dates.")
    values = daily.loc[:, list(DAILY_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DatasetError(f"{label} has missing or infinite values.")
    if (daily["adjusted_close"] <= 0).any():
        raise DatasetError(f"{label} has a non-positive index level.")
    if (daily["treasury_yield_pct"].abs() > MAX_ABS_YIELD_PCT).any():
        raise DatasetError(f"{label} has a bill yield beyond {MAX_ABS_YIELD_PCT}%; is it a price?")


def load_daily(
    path: str | Path,
    *,
    index_ticker: str = TOTAL_RETURN_TICKER,
    yield_ticker: str = BILL_YIELD_TICKER,
    yield_field: str = PRICE_FIELD,
    require_coverage: bool = False,
) -> pd.DataFrame:
    """Read and validate a market snapshot offline. Defaults to the U.S. series.

    All registry snapshots record coverage. The original U.S. loader also
    accepted sidecars containing only the tickers. When present, coverage
    must match the parquet even when reading through that interface.
    """
    path = Path(path)
    sidecar = metadata_path(path)
    if not path.is_file() or not sidecar.is_file():
        raise DatasetError(
            f"Need {path} and {sidecar.name}. Run `uv run --env-file .env python -m src.international_data` "
            "with USE_BBG=true on a Terminal machine."
        )
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    equity = metadata.get("ticker")
    field = metadata.get("field", PRICE_FIELD)
    historic_only = index_ticker == TOTAL_RETURN_TICKER and equity == US_HISTORY_TICKER
    expected_equity = (US_HISTORY_TICKER, US_HISTORY_FIELD) if historic_only else (index_ticker, PRICE_FIELD)
    named = (equity, field, metadata.get("yield_ticker"), metadata.get("yield_field", PRICE_FIELD))
    expected = (*expected_equity, yield_ticker, yield_field)
    if named != expected:
        raise DatasetError(f"{sidecar.name} names {named}; expected {expected}.")

    daily = pd.read_parquet(path)
    validate_daily(daily, path.name)
    if index_ticker == TOTAL_RETURN_TICKER and (daily.index[0].date() < SPXT_FIRST_CLOSE or historic_only):
        historical = metadata.get("historical_equity_source") or {}
        if (historical.get("ticker"), historical.get("field")) != (US_HISTORY_TICKER, US_HISTORY_FIELD):
            raise DatasetError(f"{sidecar.name} must identify the historical gross-dividend field.")
        if historic_only != (daily.index[-1].date() < SPXT_FIRST_CLOSE):
            raise DatasetError(f"{sidecar.name} names the wrong equity source for the final close.")
        if not historic_only and historical.get("anchor_date") != SPXT_FIRST_CLOSE.isoformat():
            raise DatasetError(f"{sidecar.name} must identify the SPXT splice date.")
    fields = ("rows", "first_date", "last_date")
    if require_coverage or any(field in metadata for field in fields):
        recorded = tuple(metadata.get(field) for field in fields)
        actual = (len(daily), daily.index[0].date().isoformat(), daily.index[-1].date().isoformat())
        if recorded != actual:
            raise DatasetError(f"{path.name} holds {actual} but {sidecar.name} records {recorded}.")
    return daily
