"""The measures of a book against its benchmark that every report and notebook shares."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research_core.analytics.performance import metrics as mt

DAYS = pd.DatetimeIndex(["2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28", "2020-03-31"])


def test_a_t_statistic_is_the_mean_over_its_standard_error() -> None:
    values = pd.Series([0.01, 0.03, 0.02, 0.04])
    assert mt.mean_t(values) == pytest.approx(values.mean() / (values.std() / 2.0))
    assert np.isnan(mt.mean_t(pd.Series([0.01])))  # one value has no spread
    assert np.isnan(mt.mean_t(pd.Series([0.01, 0.01])))  # nor have two equal ones
    assert np.isnan(mt.mean_t(pd.Series(dtype=float)))


def test_the_monthly_difference_compounds_the_days_both_have() -> None:
    book = pd.Series([0.01, 0.01, 0.02, 0.0, 0.03], index=DAYS)
    bench = pd.Series([0.0, 0.01, np.nan, 0.01, 0.01], index=DAYS)
    gap = mt.monthly_difference(book, bench)
    assert gap.tolist() == pytest.approx([1.01**2 - 1.01, -0.01, 0.02])  # 3 February is in neither side
    assert mt.active_t(book, bench) == pytest.approx(mt.mean_t(gap))


def test_a_book_without_a_market_is_judged_by_its_own_months() -> None:
    book = pd.Series([0.01, 0.01, 0.02, 0.0, 0.03], index=DAYS)
    assert mt.own_t(book) == pytest.approx(mt.mean_t(pd.Series([1.01**2 - 1, 0.02, 0.03])))


def test_relative_growth_starts_on_the_first_day_both_have() -> None:
    book = pd.Series([0.50, 0.10, 0.00], index=DAYS[:3])
    bench = pd.Series([0.00, 0.10], index=DAYS[1:3])
    ahead = mt.relative_growth(book, bench)
    assert ahead.index.tolist() == list(DAYS[1:3])  # the 50 % earned before the benchmark began is left out
    assert ahead.tolist() == pytest.approx([0.10, 1.10 / 1.10 - 1])
