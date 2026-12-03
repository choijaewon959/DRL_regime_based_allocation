"""Data preparation entry point: refresh the Bloomberg parquet or check the saved one.

    uv run python -m src.prepare_data                     # USE_BBG unset/false: offline
    $env:USE_BBG = "true"; uv run python -m src.prepare_data   # pull, then check

With USE_BBG=true the script pulls SPXT and USGG3M from a logged-in Terminal and
overwrites the parquet. Either way it then loads the parquet through `load_daily`
and prints its coverage.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import pandas as pd

from src.market_data import load_daily
from src.settings import Settings

DEFAULT_START = date(1970, 1, 1)  # earlier than either series; Bloomberg returns what exists


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date.today() - timedelta(days=1),
        help="Inclusive YYYY-MM-DD (default: yesterday, the last completed session).",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    if settings.use_bbg:
        from src.bbg_collector import collect_bloomberg

        collect_bloomberg(settings.parquet_path, args.start, args.end)
    daily = load_daily(settings.parquet_path)
    source = "Bloomberg pull" if settings.use_bbg else "saved parquet (offline)"
    print(
        f"{source}: {len(daily):,} sessions, "
        f"{pd.DatetimeIndex(daily.index)[0].date()} to {pd.DatetimeIndex(daily.index)[-1].date()}\n"
        f"Parquet: {settings.parquet_path.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
