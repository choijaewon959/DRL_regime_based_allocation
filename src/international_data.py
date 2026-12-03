"""The three markets' Bloomberg series, their saved parquet, and the USE_BBG refresh.

Shu, Yu and Mulvey (2024, section 2) test the regime rule separately on the S&P 500,
DAX and Nikkei 225, each in local currency with its own country's 3-month bill. The
registry below names the Bloomberg series for each market. `load_market` reads a
saved parquet and refuses one whose metadata names any other series, so a price-only
index (SPX, DAXK, NKY) or a bill price can never stand in. With USE_BBG=true the
command refreshes the parquet from a logged-in Terminal first:

    uv run python -m src.international_data                       # offline check
    $env:USE_BBG = "true"; uv run python -m src.international_data --markets de jp

Return timing comes from `src.market_data.prepare_daily_data`, so every market has
the U.S. schema: the cash return on date t is the bill yield known at t-1 over
(100 * 252), and excess return is the index return minus that cash return.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from src.bbg_collector import BBG_RAW
from src.market_data import (
    BILL_YIELD_TICKER,
    DAILY_COLUMNS,
    DEFAULT_DATA_DIR,
    PARQUET_SUFFIX,
    TOTAL_RETURN_TICKER,
    DatasetError,
    metadata_path,
    prepare_daily_data,
)
from src.settings import Settings

PRICE_FIELD = "PX_LAST"
BLOOMBERG_DIR = DEFAULT_DATA_DIR / "bloomberg"
DEFAULT_START = date(1970, 1, 1)  # earlier than every series; Bloomberg returns what exists
# The longest exchange closure in these markets is Japan's ten-day Golden Week of 2019.
# A series whose last value is older than this is a dead feed, not a holiday.
STALE_AFTER = timedelta(days=14)
# 3-month bill yields in these markets have stayed far inside this since 1970. A bill
# price (near 100) saved under a yield field fails it.
MAX_ABS_YIELD_PCT = 25.0
TMP_SUFFIX = ".tmp"
CASH_RETURN_FORMULA = "previous equity-session yield / (100 * 252)"

History = Callable[[str, str, date, date], pd.Series]


class RefreshError(RuntimeError):
    """Bloomberg's history is missing or stale. The saved files were not touched."""


class Market(StrEnum):
    """Markets the pipeline runs on, one at a time. Values appear on the CLI and in paths."""

    US = "us"
    DE = "de"
    JP = "jp"


@dataclass(frozen=True, slots=True)
class MarketSource:
    """The Bloomberg series behind one market's saved dataset."""

    name: str
    index_ticker: str  # gross total-return level in local currency
    yield_ticker: str  # local 3-month bill, annualized percent
    yield_field: str
    currency: str
    stem: str

    def parquet_path(self, folder: Path) -> Path:
        """Where this market's `<stem>_daily.parquet` lives in `folder`."""
        return folder / f"{self.stem}{PARQUET_SUFFIX}"


MARKETS: dict[Market, MarketSource] = {
    Market.US: MarketSource(
        name="S&P 500",
        index_ticker=TOTAL_RETURN_TICKER,
        yield_ticker=BILL_YIELD_TICKER,
        yield_field=PRICE_FIELD,
        currency="USD",
        stem="spxt_index",
    ),
    # DAX is Deutsche Boerse's performance index: dividends are reinvested in the level.
    # GTDEM3M is a generic bill, whose PX_LAST can be a price, so the mid yield is used.
    # The data owner verified this ticker and field against the saved snapshot. It
    # names no @BGN/@BVAL source on purpose: a refresh must reproduce that snapshot.
    Market.DE: MarketSource(
        name="DAX",
        index_ticker="DAX Index",
        yield_ticker="GTDEM3M Govt",
        yield_field="YLD_YTM_MID",
        currency="EUR",
        stem="dax_index",
    ),
    # NKYTR is Nikkei's gross total-return index; NKY is price only. GJGB3M's last
    # price is already a yield in percent.
    Market.JP: MarketSource(
        name="Nikkei 225",
        index_ticker="NKYTR Index",
        yield_ticker="GJGB3M Index",
        yield_field=PRICE_FIELD,
        currency="JPY",
        stem="nkytr_index",
    ),
}


def validate_daily(daily: pd.DataFrame, label: str) -> None:
    """Check the daily schema and value ranges at a file or Bloomberg boundary.

    Raises:
        DatasetError: On missing columns, unordered dates, non-finite values,
            non-positive levels or a yield outside +/-MAX_ABS_YIELD_PCT.
    """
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


def load_market(source: MarketSource, folder: Path = BLOOMBERG_DIR) -> pd.DataFrame:
    """Read one market's saved daily dataset. Never touches the network.

    Raises:
        DatasetError: If the parquet or its metadata is missing, the metadata names
            other series, the coverage it records differs from the file (an
            interrupted refresh), or the frame fails `validate_daily`.
    """
    path = source.parquet_path(folder)
    sidecar = metadata_path(path)
    if not path.exists() or not sidecar.exists():
        raise DatasetError(
            f"Need {path} and {sidecar.name}. Run `uv run python -m src.international_data` "
            "with USE_BBG=true on a Terminal machine, or copy the files in."
        )
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    # Sidecars written before `yield_field` existed (the U.S. one) pulled the bill's PX_LAST.
    named = (metadata.get("ticker"), metadata.get("yield_ticker"), metadata.get("yield_field", PRICE_FIELD))
    expected = (source.index_ticker, source.yield_ticker, source.yield_field)
    if named != expected:
        raise DatasetError(f"{sidecar.name} names {named}; {source.name} needs {expected}.")
    daily = pd.read_parquet(path)
    validate_daily(daily, path.name)
    recorded = (metadata.get("rows"), metadata.get("first_date"), metadata.get("last_date"))
    actual = (len(daily), daily.index[0].date().isoformat(), daily.index[-1].date().isoformat())
    if recorded != actual:
        raise DatasetError(f"{path.name} holds {actual} but {sidecar.name} records {recorded}.")
    return daily


def bloomberg_history(ticker: str, field: str, start: date, end: date) -> pd.Series:
    """One field's raw daily history from a logged-in Terminal, by date."""
    from xbbg import blp  # only a USE_BBG=true run needs the Terminal libraries

    long = blp.bdh(
        ticker,
        field,
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        backend="pandas",
        # bdh passes these through as request options; ty matches a spread dict
        # against bdh's own named parameters instead.
        **BBG_RAW,  # ty: ignore[invalid-argument-type]
    )
    # xbbg echoes the field name, but not always in the case it was requested in.
    rows = long.loc[(long["ticker"] == ticker) & (long["field"].str.upper() == field.upper())]
    rows = rows.dropna(subset=["value"])
    if rows.empty:
        raise RefreshError(f"Bloomberg returned no {field} history for {ticker}.")
    dates = pd.DatetimeIndex(pd.to_datetime(rows["date"])).normalize().rename("date")
    return pd.Series(pd.to_numeric(rows["value"], errors="raise").to_numpy(dtype=float), index=dates).sort_index()


def check_fresh(source: MarketSource, levels: pd.Series, yields: pd.Series, end: date) -> None:
    """Refuse a pull whose index or bill series stopped updating.

    Forward-filling a dead bill feed would freeze the cash return silently, so the
    bill's last value must be as recent as the index's.

    Raises:
        RefreshError: If either series ends more than STALE_AFTER before it should.
    """
    last_level = levels.index[-1]
    if pd.Timestamp(end) - last_level > STALE_AFTER:
        raise RefreshError(f"{source.index_ticker} ends {last_level.date()}, long before the requested end {end}.")
    if last_level - yields.index[-1] > STALE_AFTER:
        raise RefreshError(
            f"{source.yield_ticker} {source.yield_field} ends {yields.index[-1].date()}, "
            f"long before the index's last close {last_level.date()}."
        )


def check_not_shrinking(path: Path, daily: pd.DataFrame) -> None:
    """Refuse to replace a saved dataset with one covering fewer dates.

    Raises:
        RefreshError: If the pull starts later or ends earlier than the saved file.
    """
    if not path.exists():
        return
    saved = pd.read_parquet(path, columns=["adjusted_close"]).index
    if daily.index[0] > saved[0] or daily.index[-1] < saved[-1]:
        raise RefreshError(
            f"The pull covers {daily.index[0].date()} to {daily.index[-1].date()}, less than the "
            f"saved {saved[0].date()} to {saved[-1].date()} in {path.name}. Move the old file "
            "aside if the shorter history is intended."
        )


def installed_version(package: str) -> str:
    """A package's version for provenance; tests refresh with a fake Bloomberg and no Terminal libraries."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def dataset_metadata(source: MarketSource, daily: pd.DataFrame, start: date, end: date) -> dict[str, object]:
    """Provenance recorded beside the parquet and checked by `load_market`."""
    return {
        "ticker": source.index_ticker,
        "yield_ticker": source.yield_ticker,
        "field": PRICE_FIELD,
        "yield_field": source.yield_field,
        "currency": source.currency,
        "adjustment": "raw: " + ", ".join(f"{key}={value}" for key, value in BBG_RAW.items()),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "first_date": daily.index[0].date().isoformat(),
        "last_date": daily.index[-1].date().isoformat(),
        "rows": len(daily),
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "versions": {name: installed_version(name) for name in ("pandas", "xbbg", "blpapi")},
        "cash_return_formula": CASH_RETURN_FORMULA,
    }


def write_dataset(daily: pd.DataFrame, metadata: dict[str, object], path: Path) -> None:
    """Replace the parquet and its sidecar only after both are fully written.

    Raises:
        RefreshError: If the written parquet does not read back identical to `daily`.
    """
    sidecar = metadata_path(path)
    staged_parquet = path.with_name(path.name + TMP_SUFFIX)
    staged_sidecar = sidecar.with_name(sidecar.name + TMP_SUFFIX)
    try:
        daily.to_parquet(staged_parquet)
        # USE_BBG=false must see exactly what was pulled; a parquet round trip can
        # change dtypes or the date resolution without raising.
        if not pd.read_parquet(staged_parquet).equals(daily):
            raise RefreshError(f"{staged_parquet.name} does not read back as written.")
        staged_sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(staged_parquet, path)
        os.replace(staged_sidecar, sidecar)
    finally:
        staged_parquet.unlink(missing_ok=True)
        staged_sidecar.unlink(missing_ok=True)


def refresh_market(
    source: MarketSource,
    folder: Path,
    start: date,
    end: date,
    history: History = bloomberg_history,
) -> pd.DataFrame:
    """Pull one market from Bloomberg and replace its saved dataset.

    Args:
        source: The market's series.
        folder: Directory holding the parquet and its metadata.
        start: First requested date.
        end: Last requested date, inclusive. Use a completed session.
        history: Fetches one field's history; Bloomberg by default.

    Returns:
        The saved frame, identical to what `load_market` reads back.

    Raises:
        RefreshError: If a series is missing, stale or malformed (duplicate dates,
            non-positive levels), or the pull covers fewer dates than the saved
            file. The saved files are left untouched.
        DatasetError: If the pulled data fails `validate_daily`.
    """
    if start >= end:
        raise ValueError("Start must be earlier than the end date.")
    levels = history(source.index_ticker, PRICE_FIELD, start, end)
    yields = history(source.yield_ticker, source.yield_field, start, end)
    check_fresh(source, levels, yields, end)
    try:
        daily = prepare_daily_data(levels.to_frame("adjusted_close"), yields)
    except ValueError as exc:
        raise RefreshError(f"{source.name} pull is malformed: {exc}") from exc
    path = source.parquet_path(folder)
    validate_daily(daily, f"{source.name} pull")
    check_not_shrinking(path, daily)
    folder.mkdir(parents=True, exist_ok=True)
    write_dataset(daily, dataset_metadata(source, daily, start, end), path)
    return daily


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--markets", nargs="+", type=Market, choices=list(Market), default=list(Market))
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        help="Inclusive YYYY-MM-DD. Defaults to yesterday or the last already-saved session, whichever is later.",
    )
    parser.add_argument("--data-dir", type=Path, help="Default: the folder of BBG_PARQUET.")
    args = parser.parse_args()
    settings = Settings.from_env()
    # One folder for all three markets, the one the U.S. pipeline reads, so a refresh
    # here never writes a copy that `src.prepare_data` would not see.
    folder = args.data_dir or settings.parquet_path.parent
    for market in args.markets:
        source = MARKETS[market]
        try:
            if settings.use_bbg:
                end = args.end
                if end is None:
                    end = date.today() - timedelta(days=1)
                    saved = source.parquet_path(folder)
                    if saved.exists():
                        end = max(end, pd.read_parquet(saved, columns=[]).index[-1].date())
                refresh_market(source, folder, args.start, end)
            daily = load_market(source, folder)
        except (RefreshError, DatasetError) as exc:
            print(f"{source.name}: {exc}")
            return 1
        origin = "Bloomberg pull" if settings.use_bbg else "saved parquet"
        print(
            f"{source.name} ({source.index_ticker}, {source.currency}; cash {source.yield_ticker} "
            f"{source.yield_field}) from {origin}: {len(daily):,} sessions, "
            f"{daily.index[0].date()} to {daily.index[-1].date()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
