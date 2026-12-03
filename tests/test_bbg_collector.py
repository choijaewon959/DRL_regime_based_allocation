"""Check the Bloomberg reshaping and parquet round trip without a Terminal."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.bbg_collector import build_daily, load_daily, series_from_long


def long_frame() -> pd.DataFrame:
    """Mimic xbbg's long format: string values, rows out of date order."""
    rows = [
        ("SPXT Index", "2024-01-09", "PX_LAST", "101.0"),
        ("SPXT Index", "2024-01-05", "PX_LAST", "100.0"),
        ("SPXT Index", "2024-01-08", "PX_LAST", "102.0"),
        ("USGG3M Index", "2024-01-05", "PX_LAST", "5.0"),
        ("USGG3M Index", "2024-01-08", "PX_LAST", "6.0"),
        ("USGG3M Index", "2024-01-09", "PX_LAST", "7.0"),
    ]
    return pd.DataFrame(rows, columns=["ticker", "date", "field", "value"])


class BloombergReshapeTests(unittest.TestCase):
    def test_returns_use_sorted_levels_and_the_previous_session_yield(self):
        daily = build_daily(long_frame(), "SPXT Index", "USGG3M Index")
        self.assertEqual(list(daily.index), list(pd.to_datetime(["2024-01-08", "2024-01-09"])))
        self.assertAlmostEqual(daily.iloc[0]["asset_return"], 0.02)
        self.assertAlmostEqual(daily.iloc[0]["cash_return"], 5 / 25200)
        self.assertAlmostEqual(daily.iloc[1]["asset_return"], 101 / 102 - 1)
        self.assertAlmostEqual(daily.iloc[1]["cash_return"], 6 / 25200)
        self.assertAlmostEqual(
            daily.iloc[1]["excess_return"], 101 / 102 - 1 - 6 / 25200
        )

    def test_missing_ticker_is_an_error(self):
        with self.assertRaises(RuntimeError):
            series_from_long(long_frame(), "DAX Index")

    def test_parquet_round_trip_preserves_the_daily_frame(self):
        daily = build_daily(long_frame(), "SPXT Index", "USGG3M Index")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spxt_index_daily.parquet"
            daily.to_parquet(path)
            pd.testing.assert_frame_equal(load_daily(path), daily)


if __name__ == "__main__":
    unittest.main()
