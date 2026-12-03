"""Pull a total-return index and a bill yield from Bloomberg into one parquet file.

Run once on a machine with a logged-in Bloomberg Terminal:

    uv run python -m src.bbg_collector --ticker "SPXT Index" --start 1970-01-01

Everything downstream reads the parquet through `load_daily`, so no Terminal is
needed after the pull.
"""

import argparse
from datetime import date, datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import re

import pandas as pd

from src.data_collector import DEFAULT_DATA_DIR, prepare_daily_data


DEFAULT_TICKER = "SPXT Index"
DEFAULT_YIELD_TICKER = "USGG3M Index"
DEFAULT_START = "1970-01-01"
FIELD = "PX_LAST"


def series_from_long(long: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract one ticker's PX_LAST history from xbbg's long-format result."""
    rows = long.loc[(long["ticker"] == ticker) & (long["field"] == FIELD)]
    if rows.empty:
        raise RuntimeError(f"Bloomberg returned no {FIELD} history for {ticker}.")
    values = pd.to_numeric(rows["value"], errors="raise")
    values.index = pd.DatetimeIndex(pd.to_datetime(rows["date"])).normalize()
    values.index.name = "date"
    return values.sort_index().dropna().astype(float)


def build_daily(long: pd.DataFrame, ticker: str, yield_ticker: str) -> pd.DataFrame:
    """Turn the long-format pull into the project's daily return schema.

    The index level must be a total-return level, so it fills `adjusted_close`.
    The yield must be an annualized percentage.
    """
    prices = series_from_long(long, ticker).to_frame("adjusted_close")
    yields = series_from_long(long, yield_ticker)
    return prepare_daily_data(prices, yields)


def collect_bloomberg(
    ticker: str = DEFAULT_TICKER,
    yield_ticker: str = DEFAULT_YIELD_TICKER,
    start: str = DEFAULT_START,
    end: str | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> Path:
    """Download both series, save the parquet and its metadata, return the path."""
    from xbbg import blp

    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end) if end else date.today()
    if start_date >= end_date:
        raise ValueError("Start must be earlier than the end date.")

    long = blp.bdh(
        [ticker, yield_ticker],
        FIELD,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        backend="pandas",
    )
    daily = build_daily(long, ticker, yield_ticker)

    out_dir = Path(data_dir) / "bloomberg"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^a-z0-9]+", "_", ticker.lower()).strip("_")
    path = out_dir / f"{stem}_daily.parquet"
    daily.to_parquet(path)
    metadata = {
        "ticker": ticker,
        "yield_ticker": yield_ticker,
        "field": FIELD,
        "requested_start": start_date.isoformat(),
        "requested_end": end_date.isoformat(),
        "first_date": daily.index.min().date().isoformat(),
        "last_date": daily.index.max().date().isoformat(),
        "rows": len(daily),
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {name: version(name) for name in ("pandas", "xbbg", "blpapi")},
        "cash_return_formula": "previous equity-session yield / (100 * 252)",
    }
    path.with_name(f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_daily(path: str | Path) -> pd.DataFrame:
    """Read a saved daily dataset. This is the only data entry point downstream."""
    daily = pd.read_parquet(path)
    if not daily.index.is_monotonic_increasing or daily.index.has_duplicates:
        raise ValueError(f"{path} must have unique, increasing dates.")
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Total-return index")
    parser.add_argument("--yield-ticker", default=DEFAULT_YIELD_TICKER)
    parser.add_argument("--start", default=DEFAULT_START, help="YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD; default: today")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    path = collect_bloomberg(
        args.ticker, args.yield_ticker, args.start, args.end, args.data_dir
    )
    daily = load_daily(path)
    print(f"Saved {len(daily):,} rows for {args.ticker}: "
          f"{daily.index.min().date()} to {daily.index.max().date()}")
    print(f"Parquet: {path.resolve()}")


if __name__ == "__main__":
    main()
