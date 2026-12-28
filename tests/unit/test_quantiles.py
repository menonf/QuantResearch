"""Whether a score sorts its universe: the quantiles as books, their order, and what ties do to them."""

import numpy as np
import pandas as pd
import pytest

from research_core.engine import quantiles as qt

DAYS = pd.bdate_range("2019-12-31", periods=505)
NAMES = list(range(1, 51))
MONTHS = pd.DatetimeIndex(pd.Series(DAYS, index=DAYS).groupby(DAYS.to_period("M")).max())
ERAS = {"2020": ("2020", "2020"), "2021": ("2021", "2021"), "2030": ("2030", "2030")}


def _score(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(np.tile(values.astype(float), (len(MONTHS), 1)), index=MONTHS, columns=NAMES)


def _returns(edge: np.ndarray, noise: float = 0.0) -> pd.DataFrame:
    """Each name's own drift a day, with noise around it."""
    shocks = np.random.default_rng(3).normal(0.0, noise, (len(DAYS), len(NAMES)))
    return pd.DataFrame(edge + shocks, index=DAYS, columns=NAMES)


def test_the_best_scores_are_q1_and_the_average_is_every_scored_member() -> None:
    rank = np.arange(50)
    daily = qt.quantile_returns_daily(_score(rank), _returns(rank * 1e-5))
    assert list(daily.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5", qt.AVERAGE]
    # on the first day held, each book is its names' plain average: 40-49 for the best fifth, all 50 for the average
    assert daily["Q1"].iloc[0] == pytest.approx(44.5e-5) and daily["Q5"].iloc[0] == pytest.approx(4.5e-5)
    assert daily[qt.AVERAGE].iloc[0] == pytest.approx(24.5e-5)
    assert daily.index[0] == DAYS[1]  # formed at the first date's close, earning from the next day


def test_only_members_are_ranked() -> None:
    rank = np.arange(50)
    members = pd.DataFrame(True, index=DAYS, columns=NAMES)
    members.loc[:, NAMES[40:]] = False  # the ten best scores belong to no member
    daily = qt.quantile_returns_daily(_score(rank), _returns(rank * 1e-5), members)
    assert daily["Q1"].iloc[0] == pytest.approx(35.5e-5)  # names 32-39: the best eight of forty
    assert daily[qt.AVERAGE].iloc[0] == pytest.approx(19.5e-5)


def test_the_order_table_tells_a_sorting_score_from_one_that_does_not() -> None:
    rank = np.arange(50)
    returns = _returns(rank * 2e-5, noise=0.002)
    shuffled = np.random.default_rng(5).permutation(50)
    found = {
        "sorts": qt.quantile_returns_daily(_score(rank), returns),
        "backwards": qt.quantile_returns_daily(_score(-rank), returns),
        "random": qt.quantile_returns_daily(_score(shuffled), returns),
    }
    table = qt.order_table(found, ERAS)
    steps = ["t Q1-Q2", "t Q2-Q3", "t Q3-Q4", "t Q4-Q5", "t Q1-Q5"]
    t = table[steps].astype(float)
    assert table["in order"].tolist() == [True, False, False]
    assert (t.to_numpy()[0] > 2).all() and (t.to_numpy()[1] < 0).all()
    assert abs(t.to_numpy()[2, -1]) < t.to_numpy()[0, -1] / 2
    # the era with no days counts for nothing
    assert table["eras"].tolist() == [2, 2, 2]
    assert table["eras best beat worst"].tolist()[:2] == [2, 0]
    assert table["eras in order"].tolist()[:2] == [2, 0]
    excess = qt.excess_growth(found["sorts"])
    assert table[["Q1", "Q2", "Q3", "Q4", "Q5"]].to_numpy()[0].tolist() == pytest.approx(excess.tolist())
    assert excess["Q1"] > 0 > excess["Q5"]


def test_a_score_that_ties_too_many_names_is_refused() -> None:
    tied = np.arange(50.0)
    tied[12:38] = 25.0  # half of the names share the middle: the third fifth takes them all, its neighbours keep two
    with pytest.raises(ValueError, match="tied scores"):
        qt.quantile_returns_daily(_score(tied), _returns(tied * 1e-5))
    known = _score(tied).where(_score(tied) != 25.0)  # leaving them out ranks the others evenly
    daily = qt.quantile_returns_daily(known, _returns(np.arange(50) * 1e-5))
    assert daily.iloc[0].drop(qt.AVERAGE).is_monotonic_decreasing


def test_a_score_with_too_few_names_is_refused() -> None:
    few = _score(np.arange(50)).where(lambda s: s > 46)  # three names cannot fill five fifths
    with pytest.raises(ValueError, match="no date has 5 scored members"):
        qt.quantile_returns_daily(few, _returns(np.arange(50) * 1e-5))
