"""Align supplied equity returns with Treasury quotes and save daily inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def prepare_daily_data(index_data, yields):
    """Use DlyTotRet directly and lag the filled Treasury quote one equity session."""
    dates = pd.DatetimeIndex(pd.to_datetime(index_data["DlyCalDt"], errors="raise"), name="date")
    returns = pd.to_numeric(index_data["DlyTotRet"], errors="raise").to_numpy()
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Index dates must be present, unique and sorted.")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Index returns must be finite decimal returns greater than -1.")
    if "INDNO" in index_data and index_data.INDNO.nunique(dropna=False) != 1:
        raise ValueError("The input must contain exactly one index.")
    if "YYYYMMDD" in index_data:
        alternate = pd.to_datetime(index_data.YYYYMMDD.astype(str), format="%Y%m%d")
        if not (alternate.to_numpy() == dates.to_numpy()).all():
            raise ValueError("The two index date columns disagree.")
    yields = pd.to_numeric(yields, errors="raise")
    if (not isinstance(yields.index, pd.DatetimeIndex) or yields.index.hasnans
            or yields.index.has_duplicates or not yields.index.is_monotonic_increasing
            or yields.dropna().empty or not np.isfinite(yields.dropna()).all()):
        raise ValueError("Treasury quotes must have unique, sorted dates and finite observations.")

    daily = pd.DataFrame({"asset_return": returns}, index=dates)
    # Keep quotes on equity holidays before aligning; never backfill missing history.
    calendar = dates.union(yields.index).sort_values()
    daily["treasury_yield_pct"] = yields.reindex(calendar).ffill().reindex(dates)
    daily["lagged_treasury_yield_pct"] = daily.treasury_yield_pct.shift(1)
    prior = yields.loc[yields.index < dates[0]].dropna()
    if not prior.empty:
        daily.iloc[0, daily.columns.get_loc("lagged_treasury_yield_pct")] = prior.iloc[-1]
    daily["cash_return"] = daily.lagged_treasury_yield_pct / (100 * 252)
    daily["excess_return"] = daily.asset_return - daily.cash_return
    daily = daily.dropna(subset=["cash_return"])
    if daily.empty:
        raise ValueError("No equity sessions have a previously observed Treasury quote.")
    return daily


def preprocess(index_path=DATA_DIR / "raw/spy_500_index.csv",
               treasury_path=DATA_DIR / "raw/dtb3.csv",
               output_dir=DATA_DIR / "treasury", end="2024-01-01"):
    """Read the two local sources; write daily.csv and its provenance. No downloads."""
    index_path, treasury_path, output_dir = Path(index_path), Path(treasury_path), Path(output_dir)
    index_data = pd.read_csv(index_path)
    index_data = index_data.loc[pd.to_datetime(index_data.DlyCalDt) < pd.Timestamp(end)]
    treasury = pd.read_csv(treasury_path, index_col=0, parse_dates=True, na_values=".")
    daily = prepare_daily_data(index_data, treasury["DTB3"])
    output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_dir / "daily.csv")
    metadata = {
        "equity_source": str(index_path), "equity_sha256": sha256(index_path.read_bytes()).hexdigest(),
        "return_column": "DlyTotRet; decimal daily total return used directly",
        "index_identifier": str(index_data.INDNO.iloc[0]) if "INDNO" in index_data else None,
        "treasury_source": str(treasury_path), "treasury_sha256": sha256(treasury_path.read_bytes()).hexdigest(),
        "treasury_series": "DTB3", "yield_basis": "discount basis", "treasury_mode": "snapshot",
        "cash_return_formula": "previous equity-session yield / (100 * 252)",
        "cash_return_note": "Yield approximation; no bill-price return or discount-basis conversion",
        "first_date": str(daily.index[0].date()), "last_date": str(daily.index[-1].date()),
        "rows": len(daily), "end_exclusive": end,
    }
    (output_dir / "sources.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Return the saved representation so notebook reruns use identical float parsing.
    return pd.read_csv(output_dir / "daily.csv", index_col="date", parse_dates=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", type=Path, default=DATA_DIR / "raw/spy_500_index.csv")
    parser.add_argument("--treasury-path", type=Path, default=DATA_DIR / "raw/dtb3.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "treasury")
    parser.add_argument("--end", default="2024-01-01", help="Exclusive YYYY-MM-DD")
    args = parser.parse_args()
    daily = preprocess(args.index_path, args.treasury_path, args.output_dir, args.end)
    print(f"Saved {len(daily):,} daily rows to {args.output_dir / 'daily.csv'}")
