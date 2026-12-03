"""Download raw daily US 3-month Treasury bill quotes from FRED."""

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def collect_treasury(start="1969-12-19", end="2024-01-01", raw_dir=RAW_DIR, refresh=False):
    """Save the unmodified DTB3 CSV; start is inclusive and end exclusive.

    Reuse a local download covering the requested dates unless refresh=True.
    Include quotes before the first equity date so its return can use a past yield.
    """
    start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
    if start_date >= end_date:
        raise ValueError("Start must precede the exclusive end date.")
    raw_dir = Path(raw_dir)
    path, source_path = raw_dir / "dtb3.csv", raw_dir / "treasury_source.json"
    if not refresh and path.exists() and source_path.exists():
        source = json.loads(source_path.read_text())
        if (source["start_inclusive"] <= start and source["end_exclusive"] >= end
                and source["sha256"] == sha256(path.read_bytes()).hexdigest()):
            return path

    query = urlencode({"id": "DTB3", "cosd": start,
                       "coed": str(end_date - pd.Timedelta(days=1))})
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?{query}"
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    frame = pd.read_csv(BytesIO(raw), index_col=0, parse_dates=True, na_values=".")
    yields = pd.to_numeric(frame["DTB3"], errors="raise")
    if (frame.empty or frame.index.hasnans or frame.index.has_duplicates
            or not frame.index.is_monotonic_increasing or yields.dropna().empty
            or not np.isfinite(yields.dropna()).all()):
        raise ValueError("FRED must return unique, sorted dates and finite Treasury quotes.")

    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    source_path.write_text(json.dumps({
        "series": "DTB3", "source": url, "quote_basis": "discount basis",
        "units": "annualized percent", "treasury_mode": "historical snapshot, not PIT",
        "start_inclusive": start, "end_exclusive": end,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256(raw).hexdigest(),
    }, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="1969-12-19", help="Inclusive YYYY-MM-DD")
    parser.add_argument("--end", default="2024-01-01", help="Exclusive YYYY-MM-DD")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    print(collect_treasury(args.start, args.end, args.raw_dir, args.refresh))
