"""Check return timing and missing-yield handling without network access."""

import unittest

import pandas as pd

from src.data_collector import collect_data, prepare_daily_data


class DailyDataTests(unittest.TestCase):
    def test_yields_are_lagged_and_forward_filled(self):
        # Monday's unavailable yield must carry Friday's yield. Tuesday's
        # higher yield cannot affect Tuesday's cash return.
        dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])
        prices = pd.DataFrame({"adjusted_close": [100, 102, 101, 103]}, index=dates)
        yields = pd.Series([5.0, float("nan"), 6.0, 7.0], index=dates)
        daily = prepare_daily_data(prices, yields)
        self.assertEqual(list(daily["lagged_treasury_yield_pct"]), [5.0, 5.0, 6.0])
        self.assertAlmostEqual(daily.iloc[0]["asset_return"], 0.02)
        self.assertAlmostEqual(daily.iloc[0]["cash_return"], 5 / 25200)
        self.assertAlmostEqual(daily.iloc[0]["excess_return"], 0.02 - 5 / 25200)

    def test_missing_initial_yield_is_never_backfilled(self):
        dates = pd.date_range("2024-01-08", periods=4, freq="B")
        prices = pd.DataFrame({"adjusted_close": [100, 101, 102, 103]}, index=dates)
        yields = pd.Series([5.0, 6.0], index=dates[2:])
        daily = prepare_daily_data(prices, yields)
        self.assertEqual(list(daily.index), [dates[3]])
        self.assertAlmostEqual(daily.iloc[0]["cash_return"], 5 / 25200)

    def test_fred_observation_on_equity_holiday_is_retained(self):
        dates = pd.to_datetime(["2024-03-28", "2024-04-01", "2024-04-02"])
        prices = pd.DataFrame({"adjusted_close": [100, 101, 102]}, index=dates)
        yields = pd.Series(
            [5.0, 5.5], index=pd.to_datetime(["2024-03-28", "2024-03-29"])
        )
        daily = prepare_daily_data(prices, yields)
        self.assertEqual(list(daily["lagged_treasury_yield_pct"]), [5.0, 5.5])

    def test_duplicate_dates_and_invalid_prices_are_rejected(self):
        date = pd.Timestamp("2024-01-08")
        yields = pd.Series([5.0], index=[date])
        duplicate = pd.DataFrame({"adjusted_close": [100, 101]}, index=[date, date])
        with self.assertRaises(ValueError):
            prepare_daily_data(duplicate, yields)
        for invalid_price in [0, -1, float("nan")]:
            with self.subTest(price=invalid_price), self.assertRaises(ValueError):
                prepare_daily_data(
                    pd.DataFrame({"adjusted_close": [invalid_price]}, index=[date]), yields
                )

    def test_invalid_dates_are_rejected_before_downloading(self):
        with self.assertRaises(ValueError):
            collect_data(start="2024-02-01", end="2024-01-01")


if __name__ == "__main__":
    unittest.main()
