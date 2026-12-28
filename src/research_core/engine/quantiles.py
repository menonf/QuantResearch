"""Does a score sort its universe? Every quantile of it held as a book, and a check that they come out in order.

    fifths = quantile_returns_daily(score, returns, members)    # day x (Q1 ... Q5, the average member), Q1 the best
    table = order_table({"QGARP": fifths}, eras)                # growth over the average member, step by step
    fig = charts.fifths(fifths, "QGARP", ...)                   # the fan and the bars

A backtest of the best names alone cannot say whether a score works: they may have done well by luck, or because one
corner of the ranking did. A score that works puts the whole ranking in order - the best fifth ahead of the second,
the second ahead of the third, and so on down:

1. **Books** - on each date the score has, its scored members are cut into quantiles of equal size, each held equally
   weighted until the next date, before costs (:func:`~research_core.engine.portfolio.quantile_books`). The quantiles
   are the percentile ranks in groups, so nothing is ranked twice.
2. **The average member** - every scored member, equally weighted: what each quantile is compared with. A market-value
   index would mix the score's work with the difference between small and large companies.
3. **Order** - each step down the ranking has a t-statistic of its own (the monthly return of a quantile less the
   next one's), and the count of eras in which the order held says whether it is one good stretch. Five equal quantiles
   land in perfect order by luck about once in 120, so the order alone is not the evidence: the steps are.

These are books on paper, equally weighted and free to trade: they judge the ranking, not what a strategy built on it
earns. Pure functions over ``date x instrument`` panels.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

import pandas as pd

from research_core.analytics.performance.metrics import active_t, performance
from research_core.engine.backtest import run_backtest
from research_core.engine.portfolio import quantile_books

#: The column of every scored member, equally weighted: what the quantiles are measured against.
AVERAGE = "average member"
#: A quantile smaller than this share of an even cut means the score ties too many names to be cut.
SMALLEST_SHARE = 0.5


def quantile_returns_daily(
    score: pd.DataFrame, returns: pd.DataFrame, members: pd.DataFrame | None = None, *, quantiles: int = 5
) -> pd.DataFrame:
    """``day x (Q1 ... Qn, AVERAGE)``: the daily return of each quantile of ``score``'s members, Q1 the best scores.

    ``score``: ``date x instrument`` on the rebalance dates, higher = better; ``returns``: daily; ``members``: read on
    the score's dates (none = every scored name counts). Refused when ties leave a quantile with fewer than half its
    share of the names on any date: names that tie all land in one quantile, an emptied one holds nothing, and in a
    falling market holding nothing looks like skill (QGARP in India before 2007, when four members in ten had no
    accounts and all took the middle rank).
    """
    dates = pd.DatetimeIndex(score.index)
    scored = score
    if members is not None:
        scored = score.where(members.reindex(index=dates, columns=score.columns).eq(True))
    books = quantile_books(scored, dates, quantiles=quantiles)
    held = scored.loc[books[1].index].notna()
    if held.empty:
        raise ValueError(f"no date has {quantiles} scored members")
    names = held.sum(axis=1)
    smallest = pd.DataFrame({q: (b > 0).sum(axis=1) for q, b in books.items()}).min(axis=1) / (names / quantiles)
    if (smallest < SMALLEST_SHARE).any():
        day = pd.DatetimeIndex(smallest.index)[int(smallest.to_numpy().argmin())]
        raise ValueError(
            f"tied scores leave a quantile with {smallest.min():.0%} of its share of the names on {day:%Y-%m-%d}: "
            "leave out the names the score cannot tell apart"
        )
    best_first = {f"Q{quantiles + 1 - q}": books[q] for q in range(quantiles, 0, -1)}
    best_first[AVERAGE] = held.astype(float).div(names, axis=0)
    return pd.DataFrame({name: run_backtest(b, returns, cost_bps=0.0).net for name, b in best_first.items()})


def excess_growth(daily: pd.DataFrame) -> pd.Series:
    """Per quantile: its growth a year less the average member's (:func:`quantile_returns_daily`'s frame)."""
    growth = pd.Series({str(name): performance(daily[name])["cagr"] for name in daily.columns})
    return growth.drop(AVERAGE) - growth[AVERAGE]


def in_order(excess: pd.Series) -> bool:
    """Whether every quantile did better than the next one down."""
    return bool((excess.diff().dropna() < 0).all())


def order_table(found: Mapping[str, pd.DataFrame], eras: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """One row per score of ``found`` (``{name: quantile_returns_daily(...)}``): does its order hold, and how firmly?

    Columns: each quantile's growth a year over the average member; ``in order``; ``t Q1-Q2`` and so on for each step
    down the ranking, then ``t Q1-Qn`` for the best less the worst; and of the ``eras`` (``{label: (first, last)}``,
    those with a day in them), how many had the best quantile ahead of the worst and how many had them all in order.
    """
    rows: dict[str, dict[str, Any]] = {}
    for name, daily in found.items():
        excess = excess_growth(daily)
        labels = [str(q) for q in excess.index]
        steps = list(pairwise(labels))
        if len(labels) > 2:
            steps.append((labels[0], labels[-1]))
        parts = [excess_growth(part) for a, b in eras.values() if len(part := daily.loc[a:b])]
        rows[name] = {
            **{q: float(excess[q]) for q in labels},
            "in order": in_order(excess),
            **{f"t {a}-{b}": active_t(daily[a], daily[b]) for a, b in steps},
            "eras": len(parts),
            "eras best beat worst": sum(bool(p.iloc[0] > p.iloc[-1]) for p in parts),
            "eras in order": sum(in_order(p) for p in parts),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
