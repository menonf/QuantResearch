"""What the strategy notebooks report: each table and sentence from a small run whose answers are known."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from equity_research.analytics import strategy_report as sr
from equity_research.data.universe import UniverseData
from research_core.analytics.performance.metrics import own_t
from research_core.engine.backtest import BacktestResult

DAYS = pd.bdate_range("2007-01-01", "2010-12-31")


@dataclass(frozen=True)
class _Run:
    book: pd.DataFrame
    backtest: BacktestResult
    benchmark: pd.Series | None
    metrics: dict[str, Any]
    run_id: int | None = None


def _run(ahead: float, *, seed: int = 1, days: pd.DatetimeIndex = DAYS) -> _Run:
    """A book that earns ``ahead`` a day over its benchmark, with a little noise, and costs 1 bp a day."""
    rng = np.random.default_rng(seed)
    bench = pd.Series(np.random.default_rng(0).normal(0.0003, 0.01, len(DAYS)), index=DAYS)
    net = (bench + ahead + rng.normal(0.0, 0.001, len(DAYS))).reindex(days)
    costs = pd.Series(0.0001, index=days)
    backtest = BacktestResult(gross=net + costs, net=net, turnover=costs * 0, costs=costs, weights=pd.DataFrame())
    book = pd.DataFrame({1: [0.5, 0.5], 2: [0.5, 0.0], 3: [0.0, 0.5]}, index=[DAYS[0], DAYS[500]])
    metrics = {"turnover": 1.5, "trials": 4, "deflated_sharpe": 0.8, "deflated_active_sharpe": 0.6}
    return _Run(book, backtest, bench, metrics)


def _report(ahead: float = 0.0004, *, long_short: bool = False, **kwargs: Any) -> sr.StrategyReport:
    return sr.StrategyReport(_run(ahead, **kwargs), "the index", long_short)


def test_a_report_measures_the_days_the_book_and_the_benchmark_share() -> None:
    run = _run(0.0004)
    assert run.benchmark is not None
    report = sr.StrategyReport(replace(run, benchmark=run.benchmark.iloc[100:]), "the index", long_short=False)
    assert report.net.index.equals(report.bench.index) and report.net.index[0] == DAYS[100]
    assert list(report.own.index) == ["book (after costs)", "the index"]
    with pytest.raises(ValueError, match="benchmark"):
        _ = sr.StrategyReport(replace(run, benchmark=None), "none", long_short=False).net


def test_the_bet_and_its_costs() -> None:
    against = _report().against
    assert against["active_return"] > 0.08 and against["active_t"] > 2
    assert against["costs a year"] == pytest.approx(0.0252)
    # charged twice, a further 2.5 points a year or so are gone
    assert against["active_return"] - against["active return at twice the costs"] == pytest.approx(0.0252, rel=0.2)
    assert (against["trials"], against["turnover"]) == (4.0, 1.5)
    assert "book_t" not in against  # only a book that holds no market is judged by its own return


def test_a_long_short_book_is_judged_by_its_own_return() -> None:
    report = _report(long_short=True)
    assert report.against["book_t"] == pytest.approx(own_t(report.net))
    assert "book_t" in report.eras


def test_years_and_eras_cover_only_what_the_run_covers() -> None:
    report = _report()
    assert list(report.years.index) == [2007, 2008, 2009, 2010]
    assert report.years["difference"].tolist() == pytest.approx(
        (report.years["book"] - report.years["benchmark"]).tolist()
    )
    assert list(report.eras.index) == ["2004-2008", "2009-2013"]  # the later eras have no day here


def test_two_lists_are_compared_over_the_days_both_have() -> None:
    ours, other = _report(), _report(0.0002, seed=2, days=DAYS[250:])
    assert sr.common_days(ours, other).equals(DAYS[250:])
    table = sr.side_by_side({"ours": ours, "NSE's": other})
    ahead = table["active_return"].astype(float)
    assert ahead["ours"] > ahead["NSE's"] > 0
    apart = sr.how_far_apart(ours, other)
    assert apart["growth a year, NSE's less ours"] < 0
    clear, unclear = ({**apart, "the gap's t-statistic": t} for t in (-2.5, -0.5))
    assert "slower" in sr.apart_in_words(clear) and "changed what the strategy earned" in sr.apart_in_words(clear)
    assert "within the noise" in sr.apart_in_words(unclear)


def test_the_weight_two_books_hold_in_common() -> None:
    days = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31"])
    a = pd.DataFrame({1: [0.5, 1.0, 0.0], 2: [0.5, -0.5, 0.0]}, index=days)
    b = pd.DataFrame({2: [0.25, -1.0, 0.0], 3: [0.75, 0.5, 0.0]}, index=days)
    common = sr.weight_in_common(a, b)
    # January: 0.25 of 1; February: shorts with shorts, 0.5 of 1.5; March: neither holds anything
    assert common.to_dict() == pytest.approx({days[0]: 0.25, days[1]: 0.5 / 1.5})


def _universe(days: pd.DatetimeIndex) -> UniverseData:
    members = pd.DataFrame({1: True, 2: True, 3: True}, index=days)
    market_cap = pd.DataFrame({1: 50.0, 2: 30.0, 3: 20.0}, index=days)
    return cast(UniverseData, SimpleNamespace(members=members, market_cap=market_cap))


def test_holdings_are_set_against_the_last_market_values_before_them() -> None:
    month_ends = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    traded = pd.DatetimeIndex(["2020-01-15", "2020-02-12"])  # GARP trades mid-month; January has no value yet
    book = pd.DataFrame({1: [1.0, 0.5], 3: [0.0, 0.5]}, index=traded)
    held = sr.holdings(book, _universe(month_ends), long_short=False)
    assert held.last_day == traded[1] and len(held.book) == 1
    assert held.index.iloc[0].to_dict() == pytest.approx({1: 0.5, 3: 0.2})
    assert held.summary["names held (average)"] == 2
    assert held.summary["active share (average)"] == pytest.approx((0.0 + 0.3) / 2)
    short = sr.holdings(
        pd.DataFrame({1: [0.6], 2: [-0.4]}, index=month_ends[:1]), _universe(month_ends), long_short=True
    )
    assert short.summary["names short (average)"] == 1
    assert short.summary["short weight (average)"] == pytest.approx(-0.4)


def test_the_order_of_the_fifths_in_words() -> None:
    row = pd.Series({"Q1": 0.03, "Q2": 0.01, "Q3": 0.02, "Q4": -0.01, "Q5": -0.03, "in order": False})
    steps = pd.Series({"t Q1-Q2": 2.5, "t Q2-Q3": -0.4, "t Q3-Q4": 3.0, "t Q4-Q5": 2.1, "t Q1-Q5": 4.0})
    words = sr.order_in_words("the score", pd.concat([row, steps]))
    assert words.startswith("* **The score:** **not in order** (Q3 beat Q2)")
    assert "Too close to tell apart (t below 2): Q2 and Q3." in words


def test_the_findings_fit_the_kind_of_book() -> None:
    held = {"names held (average)": 100.0, "members (average)": 500.0, "active share (average)": 0.8}
    lines = sr.findings(_report(), held)
    assert all(line.startswith("* **") for line in lines)
    assert "against the index's" in lines[0] and "evidence beyond chance" in lines[5]
    held |= {"names short (average)": 90.0, "long weight (average)": 1.0, "short weight (average)": -0.9}
    spread = sr.findings(_report(long_short=True), held)
    assert spread[0].startswith("* **The spread, January 2007 to December 2010:**")
    assert "long 100% and short 90% of capital" in spread[-1]
