"""What the notebooks of ``3_investment_strategies/`` report about a strategy's run: every table and sentence.

    report = StrategyReport(run, "Nifty 500 TR", long_short=False)
    report.own                                   # growth, volatility, Sharpe ratio, worst fall: the book, the benchmark
    report.against                               # the bet against the benchmark: active return, information ratio, t...
    report.years, report.eras                    # year by year, era by era
    held = holdings(run.book, data, long_short=False)   # names, active share, against the universe by market value
    lines = findings(report, held.summary)       # the results in words

    table = side_by_side({"ours": ours, "NSE's": nse}, bench)   # the same strategy on two lists of members
    shared = weight_in_common(ours_run.book, nse_run.book)      # how much of the two books is the same

Calculations only: :mod:`equity_research.research.strategy_notebook` shows them. A long-short book holds no market,
so it is judged by its own return (``book_t``); every other book by its difference from the benchmark (``active_t``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
import pandas as pd

from equity_research.data.universe import UniverseData
from equity_research.strategies.construction import index_weights
from equity_research.strategies.markets import ComparedRun
from research_core.analytics.performance.metrics import (
    active_performance,
    active_t,
    capture,
    decile_returns,
    monthly_difference,
    own_t,
    performance,
)
from research_core.analytics.performance.tracking import calendar_years
from research_core.data.calendars import MONTHS, TRADING_DAYS

#: The stretches the window is cut into: a result that rests on one of them is a result about that one.
ERAS: dict[str, tuple[str, str]] = {
    "2004-2008": ("2004", "2008"),
    "2009-2013": ("2009", "2013"),
    "2014-2018": ("2014", "2018"),
    "2019-2023": ("2019", "2023"),
    "2024-2026": ("2024", "2026"),
}
#: An era with fewer days than this is left out.
FEWEST_DAYS = 40


@dataclass(frozen=True)
class StrategyReport:
    """One run against its benchmark, over the days both have a return."""

    run: ComparedRun
    benchmark: str  # the benchmark's name, as the tables print it
    long_short: bool

    @cached_property
    def _pair(self) -> pd.DataFrame:
        """``[net, bench]``: the book's daily returns after costs and the benchmark's, on the days both have one."""
        if self.run.benchmark is None:
            raise ValueError("a report needs a run with a benchmark")
        net = self.run.backtest.net.dropna()
        return pd.DataFrame({"net": net, "bench": self.run.benchmark.reindex(net.index)}).dropna()

    @property
    def net(self) -> pd.Series:
        """The book's daily returns, after costs."""
        return self._pair["net"]

    @property
    def bench(self) -> pd.Series:
        """The benchmark's daily returns, on the same days."""
        return self._pair["bench"]

    @cached_property
    def own(self) -> pd.DataFrame:
        """``[book, benchmark] x measure``: growth a year, volatility, Sharpe ratio, worst fall."""
        return pd.DataFrame({"book (after costs)": performance(self.net), self.benchmark: performance(self.bench)}).T

    @cached_property
    def against(self) -> dict[str, float]:
        """The bet against the benchmark, its costs, and how much of it the family's trials could explain."""
        net, bench, metrics = self.net, self.bench, self.run.metrics
        costs = self.run.backtest.costs.reindex(net.index).fillna(0.0)
        out = {
            **active_performance(net, bench),
            "active_t": active_t(net, bench),
            **capture(net, bench),
            "months ahead": float((monthly_difference(net, bench) > 0).mean()),
            "turnover": float(metrics["turnover"]),
            "costs a year": float(costs.sum() / (len(net) / TRADING_DAYS)),
            "active return at twice the costs": active_performance(net - costs, bench)["active_return"],
            "growth at twice the costs": performance(net - costs)["cagr"],
            "deflated_sharpe": float(metrics.get("deflated_sharpe", float("nan"))),
            "deflated_active_sharpe": float(metrics.get("deflated_active_sharpe", float("nan"))),
            "trials": float(metrics["trials"]),
        }
        return out | ({"book_t": own_t(net)} if self.long_short else {})

    @cached_property
    def years(self) -> pd.DataFrame:
        """``year x [book, benchmark, difference]``."""
        years = calendar_years({"book": self.net, "benchmark": self.bench})
        return years.assign(difference=years["book"] - years["benchmark"])

    @cached_property
    def eras(self) -> pd.DataFrame:
        """``era x measure``: the book against the benchmark in each of :data:`ERAS`."""
        rows = {}
        for era, (first, last) in ERAS.items():
            net, bench = self.net.loc[first:last], self.bench.loc[first:last]
            if len(net) < FEWEST_DAYS:
                continue
            rows[era] = {
                "cagr": performance(net)["cagr"],
                "benchmark cagr": performance(bench)["cagr"],
                **active_performance(net, bench),
                "active_t": active_t(net, bench),
            } | ({"book_t": own_t(net)} if self.long_short else {})
        return pd.DataFrame(rows).T


# ---------------------------------------------------------------- one strategy on two lists of members


def side_by_side(reports: Mapping[str, StrategyReport]) -> pd.DataFrame:
    """One row per report, each against the first one's benchmark, over the days all of them have a return."""
    first = next(iter(reports.values()))
    days = common_days(*reports.values())
    bench = first.bench.loc[days]
    rows = {}
    for name, report in reports.items():
        net = report.net.loc[days]
        rows[name] = {
            **performance(net),
            **active_performance(net, bench),
            "active_t": active_t(net, bench),
            "turnover": float(report.run.metrics["turnover"]),
        } | ({"book_t": own_t(net)} if report.long_short else {})
    return pd.DataFrame(rows).T


def common_days(*reports: StrategyReport) -> pd.DatetimeIndex:
    """The days every report has a return, so that none gains from a day another lacks."""
    days = reports[0].net.index
    for report in reports[1:]:
        days = days.intersection(report.net.index)
    return pd.DatetimeIndex(days)


def weight_in_common(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """The share of two books' weight they hold in common - longs with longs, shorts with shorts - each rebalance."""
    dates, columns = a.index.intersection(b.index), a.columns.union(b.columns)
    wa = a.reindex(index=dates, columns=columns).fillna(0.0)
    wb = b.reindex(index=dates, columns=columns).fillna(0.0)
    longs = np.minimum(wa.clip(lower=0), wb.clip(lower=0)).sum(axis=1)
    shorts = np.minimum(-wa.clip(upper=0), -wb.clip(upper=0)).sum(axis=1)
    gross = (wa.abs().sum(axis=1) + wb.abs().sum(axis=1)) / 2
    share: pd.Series = (longs + shorts) / gross
    return share[gross > 0]


def how_far_apart(ours: StrategyReport, other: StrategyReport) -> dict[str, float]:
    """The weight two runs hold in common, and the gap between their monthly returns (``other`` less ``ours``)."""
    days = common_days(ours, other)
    net, other_net = ours.net.loc[days], other.net.loc[days]
    gap = monthly_difference(other_net, net)
    common = weight_in_common(ours.run.book, other.run.book)
    return {
        "weight in common (average)": float(common.mean()),
        "weight in common (lowest)": float(common.min()),
        "growth a year, NSE's less ours": performance(other_net)["cagr"] - performance(net)["cagr"],
        "the gap's volatility a year": float(gap.std() * MONTHS**0.5),
        "the gap's t-statistic": active_t(other_net, net),
        "months NSE's book was ahead": float((gap > 0).mean()),
    }


def apart_in_words(apart: Mapping[str, float]) -> str:
    """:func:`how_far_apart` as a sentence or two."""
    faster, t = apart["growth a year, NSE's less ours"], apart["the gap's t-statistic"]
    verdict = (
        "more than the noise of the years: the membership changed what the strategy earned."
        if abs(t) >= 2
        else "within the noise of the years: what the strategy earned cannot tell the two lists apart."
    )
    return (
        f"The two books held {apart['weight in common (average)']:.0%} of their weight in common on average. NSE's "
        f"grew {abs(faster):.2%} a year {'faster' if faster > 0 else 'slower'} than ours; the monthly gap's "
        f"t-statistic is {t:+.1f}, {verdict}"
    )


# ---------------------------------------------------------------- what the book holds


@dataclass(frozen=True)
class Holdings:
    """A book and the universe by market value on the same rebalance dates, and what sets them apart."""

    book: pd.DataFrame  # date x listing_id: the weights
    index: pd.DataFrame  # the same dates and listings: each member's share of the universe's market value
    summary: dict[str, float]

    @property
    def last_day(self) -> pd.Timestamp:
        """The last rebalance."""
        return pd.Timestamp(self.book.index[-1])


def holdings(book: pd.DataFrame, data: UniverseData, *, long_short: bool) -> Holdings:
    """``book`` against the universe weighted by market value, from the first date that has market values."""
    valued = pd.DatetimeIndex(data.market_cap.index)
    held = book.fillna(0.0)
    held = held[held.index >= valued[0]]
    # by the last market values at or before each of the book's dates (GARP trades mid-month)
    index = pd.DataFrame({day: index_weights(data, valued[valued <= day][-1]) for day in held.index}).T
    index = index.reindex(columns=held.columns).fillna(0.0)
    summary = {
        "names held (average)": float((held > 0).sum(axis=1).mean()),
        "members (average)": float((index > 0).sum(axis=1).mean()),
    }
    if long_short:
        summary |= {
            "names short (average)": float((held < 0).sum(axis=1).mean()),
            "long weight (average)": float(held.clip(lower=0).sum(axis=1).mean()),
            "short weight (average)": float(held.clip(upper=0).sum(axis=1).mean()),
        }
    else:
        summary |= {
            "active share (average)": float(((held - index).abs().sum(axis=1) / 2).mean()),
            "largest weight (average)": float(held.max(axis=1).mean()),
        }
    return Holdings(held, index, summary)


def tenths(
    scores: Mapping[str, pd.DataFrame], returns: pd.DataFrame, members: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each score's tenths, 1 worst to 10 best: the return a year above the members' average, and its t-statistic."""
    found = {name: decile_returns(score, returns, members) for name, score in scores.items()}
    return pd.DataFrame({n: d["excess"] for n, d in found.items()}).T, pd.DataFrame(
        {n: d["t"] for n, d in found.items()}
    ).T


# ---------------------------------------------------------------- in words


def order_in_words(name: str, row: pd.Series) -> str:
    """One row of :func:`~research_core.engine.quantiles.order_table` as a sentence or two: did the fifths fan out?"""
    fifths = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    weak = [f"{a} and {b}" for a, b in pairwise(fifths) if row[f"t {a}-{b}"] < 2]
    wrong = [f"{b} beat {a}" for a, b in pairwise(fifths) if row[b] >= row[a]]
    order_held = "the fifths came out in order" if row["in order"] else f"**not in order** ({', '.join(wrong)})"
    unsure = (
        f" Too close to tell apart (t below 2): {', '.join(weak)}." if weak else " Every step has a t of 2 or more."
    )
    return (
        f"* **{name[0].upper()}{name[1:]}:** {order_held}. Q1 grew {row['Q1']:+.1%} a year over the average member and "
        f"Q5 {row['Q5']:+.1%}; the t of the gap between them is {row['t Q1-Q5']:+.1f}.{unsure}"
    )


def findings(report: StrategyReport, held: Mapping[str, float]) -> list[str]:
    """The run's results as bullet points; ``held``: the summary of :func:`holdings`."""
    lines = _spread_findings(report, held) if report.long_short else _long_only_findings(report, held)
    return [f"* {line}" for line in lines]


def _long_only_findings(report: StrategyReport, held: Mapping[str, float]) -> list[str]:
    """A book that holds the market: everything against its benchmark."""
    a, book, index = report.against, report.own.iloc[0], report.own.iloc[1]
    first, last, ahead = report.net.index[0], report.net.index[-1], report.years["difference"]
    eras = ", ".join(f"{e} {r['active_return']:+.1%} (t {r['active_t']:+.1f})" for e, r in report.eras.iterrows())
    return [
        f"**{first:%B %Y} to {last:%B %Y}:** {book['cagr']:.1%} a year against {report.benchmark}'s "
        f"{index['cagr']:.1%} - an active return of {a['active_return']:+.2%} a year after costs, tracking error "
        f"{a['tracking_error']:.1%}, information ratio {a['information_ratio']:+.2f} (t {a['active_t']:+.2f}), beta "
        f"{a['beta']:.2f}, alpha {a['alpha']:+.2%}.",
        f"**Years:** ahead of the benchmark in {int((ahead > 0).sum())} of {len(ahead)} calendar years and in "
        f"{a['months ahead']:.0%} of months; best year {ahead.idxmax()} ({ahead.max():+.1%}), worst {ahead.idxmin()} "
        f"({ahead.min():+.1%}).",
        f"**Risk:** volatility {book['vol']:.1%} against {index['vol']:.1%}, worst fall {book['max_drawdown']:.0%} "
        f"against {index['max_drawdown']:.0%}; it took {a['up_capture']:.0%} of the benchmark's rising months and "
        f"{a['down_capture']:.0%} of its falling ones.",
        f"**Eras** (active return a year): {eras}.",
        f"**Costs:** {a['costs a year']:.2%} a year at a turnover of {a['turnover']:.1f} times; at twice the costs "
        f"the active return would be {a['active return at twice the costs']:+.2%} a year.",
        _evidence("active t", a["active_t"], "active Sharpe ratio", a["deflated_active_sharpe"], a["trials"]),
        f"**Holdings:** {held['names held (average)']:.0f} names held on average of "
        f"{held['members (average)']:.0f} members; active share {held['active share (average)']:.0%}.",
    ]


def _spread_findings(report: StrategyReport, held: Mapping[str, float]) -> list[str]:
    """A long-short book, which holds no market: its own growth and its own t-statistic."""
    a, book, years = report.against, report.own.iloc[0], report.years["book"]
    first, last = report.net.index[0], report.net.index[-1]
    eras = ", ".join(f"{e} {r['cagr']:+.1%} (t {r['book_t']:+.1f})" for e, r in report.eras.iterrows())
    long, short = held["long weight (average)"], held["short weight (average)"]
    return [
        f"**The spread, {first:%B %Y} to {last:%B %Y}:** {book['cagr']:.1%} a year, volatility {book['vol']:.1%}, "
        f"Sharpe ratio {book['sharpe']:.2f}, worst fall {book['max_drawdown']:.0%}; beta {a['beta']:+.2f} to the "
        "market (beta-neutral aims for zero).",
        f"**Years:** it made money in {int((years > 0).sum())} of {len(years)} calendar years; best {years.idxmax()} "
        f"({years.max():+.1%}), worst {years.idxmin()} ({years.min():+.1%}).",
        f"**Eras** (the spread's growth a year): {eras}.",
        f"**Costs:** {a['costs a year']:.2%} a year (trading and borrowing) at a turnover of {a['turnover']:.1f} "
        f"times; at twice the costs the spread would have grown {a['growth at twice the costs']:.1%} a year.",
        _evidence("t of its mean monthly return", a["book_t"], "Sharpe ratio", a["deflated_sharpe"], a["trials"]),
        f"**Holdings:** {held['names held (average)']:.0f} names held on average of "
        f"{held['members (average)']:.0f} members, {held['names short (average)']:.0f} sold short; long {long:.0%} and "
        f"short {-short:.0%} of capital on average - beta-neutral, but net long {long + short:.0%} in money.",
    ]


def _evidence(what: str, t: float, ratio: str, deflated: float, trials: float) -> str:
    """How much the t-statistic, and the deflated ratio, say against luck."""
    evidence = "evidence beyond chance for one test" if abs(t) >= 2 else "within what chance alone gives"
    return (
        f"**Evidence:** the {what} of {t:+.2f} is {evidence}; counting the {trials:.0f} trials of the family "
        f"registered since 26 December 2026, the deflated {ratio} is {deflated:.0%}. Every year here has been seen, so "
        "this is the in-sample record."
    )
