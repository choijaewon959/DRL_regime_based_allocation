"""WRDS equity through 1989, Bloomberg equity from 1990, and causal bill income."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.international_data import MARKETS, Market, load_market
from src.market_data import PROJECT_ROOT, metadata_path

DATA = PROJECT_ROOT / "data"
DEFAULT_WRDS = DATA / "wrds" / "spx_500_returns.csv"
DEFAULT_FRED = DATA / "fred" / "dtb3.csv"
DEFAULT_BLOOMBERG = MARKETS[Market.US].parquet_path(DATA / "bloomberg")
DEFAULT_OUTPUT = DATA / "processed" / "us_wrds_bloomberg_daily.parquet"


def splice_us_history(wrds, bloomberg, treasury, start="1970-01-01", split="1990-01-01", end="2024-01-01"):
    """Splice decimal returns, never price levels; lag the combined yield series."""
    if not pd.Timestamp(start) < pd.Timestamp(split) < pd.Timestamp(end):
        raise ValueError("Require start < split < end.")
    if not {"DlyCalDt", "DlyTotRet"}.issubset(wrds.columns):
        raise ValueError("WRDS needs DlyCalDt and decimal DlyTotRet; dates alone are insufficient.")
    wrds = wrds.copy()
    wrds["DlyCalDt"] = pd.to_datetime(wrds.DlyCalDt)
    wrds = wrds.set_index("DlyCalDt").sort_index()
    wrds = wrds.loc[(wrds.index >= start) & (wrds.index < split)]
    if "INDNO" in wrds and wrds.INDNO.nunique() != 1:
        raise ValueError("WRDS must contain one index.")
    treasury = treasury.sort_index().dropna()
    post = bloomberg.loc[(bloomberg.index >= split) & (bloomberg.index < end)]
    for name, frame in [("WRDS", wrds), ("Bloomberg", post), ("Treasury", treasury)]:
        if frame.empty or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f"{name} needs nonempty, unique, valid dates.")
    if not post.index.is_monotonic_increasing:
        raise ValueError("Bloomberg dates must increase.")
    prior_quotes = treasury.loc[treasury.index < wrds.index[0]]
    if prior_quotes.empty:
        raise ValueError("Need an observed Treasury quote before the first WRDS session.")
    calendar = treasury.index.union(wrds.index).sort_values()
    pre = pd.DataFrame({
        "asset_return": pd.to_numeric(wrds.DlyTotRet, errors="raise"),
        "treasury_yield_pct": treasury.reindex(calendar).ffill().reindex(wrds.index),
        "equity_source": "WRDS CRSP 1000500", "treasury_source": "FRED DTB3",
    })
    post = post[["asset_return", "treasury_yield_pct"]].copy()
    post["equity_source"], post["treasury_source"] = "Bloomberg SPXT Index", "Bloomberg USGG3M Index"
    daily = pd.concat([pre, post]).sort_index()
    daily.index = daily.index.rename("date")
    daily["lagged_treasury_yield_pct"] = daily.treasury_yield_pct.shift(1)
    daily.iloc[0, daily.columns.get_loc("lagged_treasury_yield_pct")] = prior_quotes.iloc[-1]
    daily["cash_return"] = daily.lagged_treasury_yield_pct / (100 * 252)
    daily["excess_return"] = daily.asset_return - daily.cash_return
    values = daily[["asset_return", "treasury_yield_pct", "cash_return", "excess_return"]]
    if daily.index.has_duplicates or not np.isfinite(values.to_numpy()).all() or daily.asset_return.le(-1).any():
        raise ValueError("Merged history needs unique dates and finite valid returns and yields.")
    return daily


def prepare_us_history(wrds_path=DEFAULT_WRDS, bloomberg_path=DEFAULT_BLOOMBERG,
                       treasury_path=DEFAULT_FRED, output_path=DEFAULT_OUTPUT, end="2024-01-01"):
    """Read local sources, save the merged parquet and record their provenance."""
    wrds_path, bloomberg_path, treasury_path = map(Path, (wrds_path, bloomberg_path, treasury_path))
    wrds = pd.read_csv(wrds_path)
    bloomberg = load_market(MARKETS[Market.US], bloomberg_path.parent)
    treasury = pd.read_csv(treasury_path, index_col="observation_date", parse_dates=True, na_values=".").DTB3
    daily = splice_us_history(wrds, bloomberg, treasury, end=end)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output)
    sources = [wrds_path, bloomberg_path, metadata_path(bloomberg_path), treasury_path]
    for path in [wrds_path.with_name("spx_500_returns_metadata.json"), treasury_path.with_name("treasury_source.json")]:
        if path.exists():
            sources.append(path)
    provenance = {
        "equity_splice": "WRDS decimal DlyTotRet before 1990-01-01; saved Bloomberg SPXT asset_return from 1990-01-01",
        "cash_formula": "previous merged equity-session treasury_yield_pct / (100 * 252)",
        "treasury_splice": "FRED DTB3 discount-basis quote through 1989; Bloomberg USGG3M quote from 1990",
        "boundary_note": "First 1990 cash return uses the last observed 1989 FRED quote; no yield backfill or price-level splice",
        "first_date": str(daily.index[0].date()), "last_date": str(daily.index[-1].date()), "rows": len(daily),
        "source_sha256": {str(p.relative_to(PROJECT_ROOT) if p.is_relative_to(PROJECT_ROOT) else p): sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    output.with_name(output.stem + "_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return pd.read_parquet(output)


if __name__ == "__main__":
    result = prepare_us_history()
    print(f"Saved {len(result):,} sessions: {result.index[0].date()} to {result.index[-1].date()}")
