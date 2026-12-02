"""Collect adjusted equity prices and Treasury yields for daily allocation research."""

import argparse
from datetime import date, datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_START = "1993-01-29"
FRED_SERIES = "DGS3MO"
TRADING_DAYS = 252


def prepare_daily_data(prices: pd.DataFrame, yields: pd.Series) -> pd.DataFrame:
    """Build close-to-close returns indexed by their realization date.

    Yields are annualized percentages. Forward-fill on the union of source dates
    before aligning to equity sessions, then lag by one equity session. Never
    backfill yields or prices. An action at close t must use the return at t+1.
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


def collect_data(
    ticker: str = "SPY",
    start: str = DEFAULT_START,
    end: str | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Download sources, save CSV snapshots and metadata, and return daily data.

    Start is inclusive and end is exclusive; end defaults to today to exclude an
    incomplete current session. Fetch 14 extra calendar days for return/yield
    initialization. Public sources can revise their history; retain snapshots.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    start_date = pd.Timestamp(date.fromisoformat(start))
    end_date = pd.Timestamp(date.fromisoformat(end) if end else date.today())
    if start_date >= end_date:
        raise ValueError("Start must be earlier than the exclusive end date.")
    download_start = start_date - pd.Timedelta(days=14)
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Keep yfinance's timezone/cookie cache inside the project data directory.
    yf.set_tz_cache_location(str(data_dir / ".cache" / "yfinance"))

    history = yf.download(
        ticker,
        start=download_start.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        progress=False,
        threads=False,
        timeout=30,
    )
    if history is None or history.empty:
        raise RuntimeError(f"Yahoo Finance returned no prices for {ticker}.")
    prices = history[["Close", "Adj Close"]].rename(
        columns={"Close": "close", "Adj Close": "adjusted_close"}
    )
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index()
    prices.index.name = "date"

    query = urlencode({
        "id": FRED_SERIES,
        "cosd": download_start.strftime("%Y-%m-%d"),
        "coed": (end_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    })
    fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?{query}"
    # The public FRED CSV endpoint needs no API key.
    with urlopen(fred_url, timeout=30) as response:
        fred = pd.read_csv(response, index_col=0, parse_dates=True, na_values=".")
    yields = pd.to_numeric(fred[FRED_SERIES], errors="raise").sort_index()
    yields.index.name = "date"
    daily = prepare_daily_data(prices, yields)
    daily = daily.loc[(daily.index >= start_date) & (daily.index < end_date)]
    if daily.empty:
        raise RuntimeError("No usable dates remain after aligning prices and yields.")

    stem = re.sub(r"[^a-z0-9_-]+", "_", ticker.lower()).strip("_") or "asset"
    prices.to_csv(raw_dir / f"{stem}_prices.csv")
    yields.to_csv(raw_dir / "dgs3mo.csv")
    daily.to_csv(processed_dir / f"{stem}_daily.csv")
    metadata = {
        "ticker": ticker,
        "start_inclusive": start_date.date().isoformat(),
        "end_exclusive": end_date.date().isoformat(),
        "download_start": download_start.date().isoformat(),
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "first_date": daily.index.min().date().isoformat(),
        "last_date": daily.index.max().date().isoformat(),
        "rows": len(daily),
        "sources": {"prices": "Yahoo Finance via yfinance", "yields": fred_url},
        "versions": {name: version(name) for name in ("pandas", "yfinance")},
        "cash_return_formula": "previous equity-session yield / (100 * 252)",
    }
    (processed_dir / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default=DEFAULT_START, help="Inclusive YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Exclusive YYYY-MM-DD; default: today")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    daily = collect_data(args.ticker, args.start, args.end, args.data_dir)
    print(f"Saved {len(daily):,} rows for {args.ticker.upper()}: "
          f"{daily.index.min().date()} to {daily.index.max().date()}")
    print(f"Data directory: {args.data_dir.resolve()}")


if __name__ == "__main__":
    main()
