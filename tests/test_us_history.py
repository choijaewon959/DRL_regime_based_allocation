"""The 1990 return splice and cash quotes must not invent returns or see the future."""

import numpy as np
import pandas as pd
import pytest

from src.us_history import splice_us_history


def sources():
    wrds = pd.DataFrame({"INDNO": 1000500,
                         "DlyCalDt": ["1989-12-28", "1989-12-29", "1990-01-02"],
                         "DlyTotRet": [0.01, -0.02, 0.99]})
    dates = pd.to_datetime(["1989-12-29", "1990-01-02", "1990-01-03"])
    bloomberg = pd.DataFrame({"asset_return": [-0.99, 0.03, -0.01],
                              "adjusted_close": [1000, 2, 99999],
                              "treasury_yield_pct": [9.0, 5.0, 6.0]}, index=dates)
    treasury = pd.Series([7.0, 8.0, 10.0, 99.0],
                          index=pd.to_datetime(["1989-12-27", "1989-12-28", "1989-12-29", "1990-01-02"]))
    return wrds, bloomberg, treasury


def test_splice_uses_direct_returns_and_lags_combined_quotes():
    daily = splice_us_history(*sources(), start="1989-12-28", end="1990-01-04")
    np.testing.assert_allclose(daily.asset_return, [0.01, -0.02, 0.03, -0.01])
    np.testing.assert_allclose(daily.treasury_yield_pct, [8, 10, 5, 6])
    np.testing.assert_allclose(daily.cash_return, np.array([7, 8, 10, 5]) / 25200)
    np.testing.assert_allclose(daily.excess_return, daily.asset_return - daily.cash_return)
    assert daily.loc["1989-12-29", "equity_source"] == "WRDS CRSP 1000500"
    assert daily.loc["1990-01-02", "equity_source"] == "Bloomberg SPXT Index"


def test_future_quotes_and_returns_cannot_change_the_splice_prefix():
    wrds, bloomberg, treasury = sources()
    before = splice_us_history(wrds, bloomberg, treasury, start="1989-12-28", end="1990-01-04")
    bloomberg.loc["1990-01-03", ["asset_return", "treasury_yield_pct"]] = [0.5, 20]
    after = splice_us_history(wrds, bloomberg, treasury, start="1989-12-28", end="1990-01-04")
    pd.testing.assert_frame_equal(before.loc[:"1990-01-02"], after.loc[:"1990-01-02"])
    assert before.cash_return.iloc[-1] == after.cash_return.iloc[-1]


def test_missing_initial_treasury_is_not_backfilled():
    wrds, bloomberg, treasury = sources()
    with pytest.raises(ValueError, match="before the first WRDS"):
        splice_us_history(wrds, bloomberg, treasury.iloc[1:], start="1989-12-28", end="1990-01-04")


def test_dates_alone_and_duplicate_wrds_rows_are_rejected():
    wrds, bloomberg, treasury = sources()
    with pytest.raises(ValueError, match="dates alone"):
        splice_us_history(wrds.drop(columns="DlyTotRet"), bloomberg, treasury)
    with pytest.raises(ValueError, match="unique"):
        splice_us_history(pd.concat([wrds, wrds.iloc[:1]]), bloomberg, treasury)


def test_treasury_quote_on_non_equity_day_is_available_next_session():
    wrds, bloomberg, treasury = sources()
    wrds.loc[1, "DlyCalDt"] = "1989-12-31"
    daily = splice_us_history(wrds, bloomberg, treasury, start="1989-12-28", end="1990-01-04")
    assert daily.loc["1989-12-31", "treasury_yield_pct"] == 10
    assert daily.loc["1990-01-02", "cash_return"] == 10 / 25200
