"""Direct total returns, past-only Treasury alignment and local preprocessing."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.preprocessor import prepare_daily_data, preprocess


class PreprocessorTests(unittest.TestCase):
    def test_direct_returns_and_quote_on_equity_holiday(self):
        data = pd.DataFrame({"DlyCalDt": ["2024-03-28", "2024-04-01", "2024-04-02"],
                             "DlyTotRet": [0.01, -0.02, 0.03], "INDNO": 1})
        yields = pd.Series([5.0, 6.0], index=pd.to_datetime(["2024-03-28", "2024-03-29"]))
        daily = prepare_daily_data(data, yields)
        self.assertEqual(daily.asset_return.tolist(), [-0.02, 0.03])
        self.assertEqual(daily.lagged_treasury_yield_pct.tolist(), [5, 6])
        self.assertAlmostEqual(daily.cash_return.iloc[1], 6 / 25200)
        self.assertAlmostEqual(daily.excess_return.iloc[1], 0.03 - 6 / 25200)

    def test_no_backfill_before_treasury_history(self):
        data = pd.DataFrame({"DlyCalDt": pd.bdate_range("1981-08-28", periods=4),
                             "DlyTotRet": [0.01] * 4})
        yields = pd.Series([10.0], index=[pd.Timestamp("1981-09-01")])
        daily = prepare_daily_data(data, yields)
        self.assertEqual(daily.index.tolist(), [pd.Timestamp("1981-09-02")])

    def test_first_return_uses_a_genuine_prior_quote(self):
        data = pd.DataFrame({"DlyCalDt": ["1970-01-02", "1970-01-05"],
                             "DlyTotRet": [0.01, -0.02]})
        yields = pd.Series([7.0, 8.0], index=pd.to_datetime(["1969-12-31", "1970-01-02"]))
        daily = prepare_daily_data(data, yields)
        self.assertEqual(daily.asset_return.tolist(), [0.01, -0.02])
        self.assertEqual(daily.lagged_treasury_yield_pct.tolist(), [7, 8])

    def test_future_quotes_cannot_change_earlier_returns(self):
        dates = pd.bdate_range("2024-01-02", periods=4)
        data = pd.DataFrame({"DlyCalDt": dates, "DlyTotRet": [0.01] * 4})
        yields = pd.Series([5.0, 6.0, 7.0, 8.0], index=dates)
        original = prepare_daily_data(data, yields)
        yields.iloc[-1] = 99
        changed = prepare_daily_data(data, yields)
        pd.testing.assert_frame_equal(changed.iloc[:-1], original.iloc[:-1])
        columns = ["asset_return", "lagged_treasury_yield_pct", "cash_return", "excess_return"]
        pd.testing.assert_frame_equal(changed[columns], original[columns])

    def test_invalid_sources_are_rejected(self):
        dates = ["2024-01-08", "2024-01-09"]
        valid = pd.DataFrame({"DlyCalDt": dates, "DlyTotRet": [0.01, -0.02]})
        yields = pd.Series([5.0], index=pd.to_datetime(dates[:1]))
        for data in [valid.iloc[:0], valid.assign(DlyTotRet=[0.01, float("nan")]),
                     valid.assign(DlyTotRet=[0.01, -1]), valid.assign(DlyCalDt=[dates[0]] * 2),
                     valid.assign(INDNO=[1, 2]), valid.assign(YYYYMMDD=[20240108, 20240110])]:
            with self.subTest(data=data.to_dict()), self.assertRaises(ValueError):
                prepare_daily_data(data, yields)
        for quotes in [pd.concat([yields, yields]), yields * float("inf"), yields * float("nan")]:
            with self.subTest(quotes=quotes), self.assertRaises(ValueError):
                prepare_daily_data(valid, quotes)

    def test_local_files_output_schema_and_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            index, treasury = root / "index.csv", root / "dtb3.csv"
            index.write_text("DlyCalDt,DlyTotRet\n1970-01-02,0.01\n1970-01-05,-0.02\n1970-01-06,0.04\n")
            treasury.write_text("observation_date,DTB3\n1969-12-31,7\n1970-01-02,8\n1970-01-05,9\n")
            original = {path: path.read_bytes() for path in [index, treasury]}
            output = root / "treasury"
            daily = preprocess(index, treasury, output, end="1970-01-06")
            self.assertEqual(daily.asset_return.tolist(), [0.01, -0.02])
            self.assertEqual(pd.read_csv(output / "daily.csv").columns.tolist(),
                             ["date", "asset_return", "treasury_yield_pct",
                              "lagged_treasury_yield_pct", "cash_return", "excess_return"])
            self.assertEqual({p.name for p in output.iterdir()}, {"daily.csv", "sources.json"})
            for path, contents in original.items():
                self.assertEqual(path.read_bytes(), contents)
            metadata = json.loads((output / "sources.json").read_text())
            self.assertEqual(metadata["equity_sha256"], sha256(original[index]).hexdigest())
            self.assertEqual(metadata["treasury_sha256"], sha256(original[treasury]).hexdigest())
            pd.testing.assert_frame_equal(preprocess(index, treasury, output, end="1970-01-06"), daily)


if __name__ == "__main__":
    unittest.main()
