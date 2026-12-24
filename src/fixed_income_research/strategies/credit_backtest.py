"""The credit factor model's signals held as books, walked forward month by month through the engine (notebook 3.2).

Notebook 3.1 measures each signal as the desk does: every month end its whole best bucket is bought afresh and
averaged over the month that follows, the bonds that leave the index in that month left out, at no cost. Here the
same scores are traded as a book one could hold, the way the equity strategies are (equity notebook 3.6, QGARP):

    panel, signals = factor_model.score(bond_rows(cache, "H0A0", start, end), config)
    run = run_books(panel, signals, config, BookRules(), engine=engine, family=FAMILY, holdout=holdout)
    run.backtests["composite_YP"].net                       # the book's monthly excess return after costs
    book_table(run)                                         # every signal's book against the index

Steps:

1. **Scores** - 3.1's own (:func:`~.factor_model.score`): each signal's rank on each month end, from that month end's
   file and the ones before it, turned so that higher is better.
2. **Returns** - each bond's excess return over the month ending each month end. A held bond that left the index
   during the month - its return is in no file - earns the index's return that month (``with_leavers``): a book set
   on a month end cannot know which of its bonds will leave, so it cannot leave them out as 3.1 does.
3. **Books** - on each month end the best ``enter`` of the index's bonds by the signal are bought, and a holding is
   kept while it stays in the best ``exit_`` (the buffer, against turnover); equally weighted, or by index weight.
4. **Backtest** - each book through the engine at twelve periods a year, ``cost_bps`` charged on every trade: set at a
   month end, it earns the month that follows, drifting with its bonds until the next month end. The index at its own
   weights, at no cost and by the same rule for leavers, is the benchmark.
5. **Register** - each book, with 3.1's settings and the book's rules, in the family the caller names.

The functions after :func:`run_books` read a finished run: every book against the index, the trading cost it can
bear, the bridge from 3.1's measure of a signal to its book, and what the book holds against the index.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from fixed_income_research import ASSET_CLASS
from fixed_income_research.analytics.replication import weight_by_group, weighted_average, with_leavers
from fixed_income_research.strategies import factor_model as fm
from research_core.analytics.performance.metrics import active_performance, performance
from research_core.data.calendars import MONTHS
from research_core.engine.backtest import BacktestResult, run_backtest
from research_core.engine.finish import deflated_active, finish_run
from research_core.engine.portfolio import quantile_book, weighted_by

#: The family notebook 3.2 registers its books in.
FAMILY = "credit_backtest"
#: How a book's bonds share it: ``equal``, or ``market_value`` - in proportion to their index weights.
WEIGHTINGS = ("equal", "market_value")
#: 3.1's settings of how it cuts and weights its buckets: a book has its own rules instead.
BUCKET_SETTINGS = ("n_buckets", "weighting", "long_bucket", "short_bucket", "bucket")
#: A rating's letters -> its band; anything else is ``not rated``.
RATING_BANDS = {
    **dict.fromkeys(("AAA", "AA", "A", "BBB"), "BBB and above"),
    "BB": "BB",
    "B": "B",
    **dict.fromkeys(("CCC", "CC", "C", "D"), "CCC and below"),
}


@dataclass(frozen=True)
class BookRules:
    """How a signal becomes a book: who is bought, who is kept, how they share it and what a trade costs."""

    enter: float = 0.2  # bought: the best fifth of the index's bonds by the signal
    exit_: float = 0.3  # kept while still in the best 30 %: the buffer
    weighting: str = "equal"
    cost_bps: float = 25.0  # one way, on what is traded: about half a high-yield bond's bid-ask spread

    def __post_init__(self) -> None:
        if not 0 < self.enter <= self.exit_ <= 1:
            raise ValueError(f"need 0 < enter <= exit_ <= 1, not enter {self.enter} and exit_ {self.exit_}")
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"unknown weighting {self.weighting!r}; choose from {WEIGHTINGS}")
        if self.cost_bps < 0:
            raise ValueError("cost_bps cannot be negative")


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """Month end x bond (its listing id) of one of the panel's columns; a bond not in that month's file is missing."""
    # one row per month end and bond: pivot, which refuses a duplicate, where pivot_table would average it
    out = panel.pivot(index="date", columns="listing_id", values=column)  # noqa: PD010
    out.index = pd.DatetimeIndex(out.index)
    out.columns = out.columns.astype(int)
    return out.sort_index()


def index_weights(panel: pd.DataFrame) -> pd.DataFrame:
    """Month end x bond: each member's index weight after that month end's rebalance, as a fraction (ICE's percent)."""
    return wide(panel, "mkt_weight").astype(float) / 100.0


def signal_scores(panel: pd.DataFrame, signals: Mapping[str, tuple[str, str]]) -> dict[str, pd.DataFrame]:
    """Signal -> month end x bond, higher is better: 3.1's rank (lower better) turned round; members only."""
    return {name: -wide(panel, rank).astype(float) for name, (rank, _) in signals.items()}


def earned_returns(panel: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Month end x bond: the excess return over the month ending that day; a held bond that left, the index's."""
    return with_leavers(weights, wide(panel, "excess_return").astype(float).reindex_like(weights))


def make_book(score: pd.DataFrame, dates: pd.DatetimeIndex, rules: BookRules, weights: pd.DataFrame) -> pd.DataFrame:
    """Target weights on ``dates``: the best ``enter`` bought, holdings kept inside ``exit_``, shared by the rules."""
    book = quantile_book(score, dates, enter=rules.enter, exit_=rules.exit_, long_only=True)
    return weighted_by(book, weights) if rules.weighting == "market_value" else book


def index_book(weights: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """The index as a book: its own weights on each of ``dates``, summing to one."""
    held = weights.reindex(dates).fillna(0.0)
    return held.div(held.sum(axis=1), axis=0)


def month_row(panel: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """One month end's row of a month end x bond panel, over all its bonds."""
    return panel.loc[[date]].iloc[0]


def ranks(row: pd.Series) -> bool:
    """Whether one month end's scores rank its bonds: more than one value among them."""
    values = row.dropna()
    return bool(len(values) and (values != values.iloc[0]).any())


def first_ranked(scores: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
    """The first month end on which every score ranks the bonds: more than one value among its members.

    A factor without history yet (value's spread change, momentum's months) is one filled value for every bond in 3.1,
    which would buy nothing; the books start together once every signal has a ranking, so they share their months.
    """
    dates = pd.DatetimeIndex(next(iter(scores.values())).index)
    for d in dates:
        if all(ranks(month_row(score, d)) for score in scores.values()):
            return pd.Timestamp(d)
    raise ValueError("no month end on which every signal ranks the bonds")


def backtest(book: pd.DataFrame, earned: pd.DataFrame, cost_bps: float) -> BacktestResult:
    """A book through the engine on the month ends: set at a month end, it earns the month that follows."""
    return run_backtest(book, earned, cost_bps=cost_bps, periods_per_year=MONTHS)


def registered_settings(config: fm.ModelConfig, signal: str, rules: BookRules) -> dict[str, Any]:
    """What the registry stores of one book: 3.1's settings that shape the signal, and the book's rules.

    3.1's bucket settings are left out (a book does not use them), and a single factor's book drops the composite's
    weights as 3.1's registration does: changing a weight a book does not use is no new trial of it.
    """
    settings = fm.registered_settings(config, signal, config.long_bucket)
    for unused in BUCKET_SETTINGS:
        settings.pop(unused, None)
    return settings | {"book": asdict(rules), "returns": "excess", "leavers": "index return"}


@dataclass(frozen=True)
class BookRun:
    """A finished run: the scores, the books, their backtests, the benchmark and the registered measures."""

    config: fm.ModelConfig
    rules: BookRules
    panel: pd.DataFrame  # 3.1's scored panel: one row per month end and bond
    signals: dict[str, tuple[str, str]]  # signal -> (rank column, bucket column), as 3.1 names them
    scores: dict[str, pd.DataFrame]  # signal -> month end x bond, higher is better
    weights: pd.DataFrame  # month end x bond: the index's weights (fractions), members only
    earned: pd.DataFrame  # month end x bond: the return over the month ending that day, leavers given the index's
    books: dict[str, pd.DataFrame]  # signal -> target weights on the month ends
    backtests: dict[str, BacktestResult]
    index: BacktestResult  # the index at its own weights: the benchmark
    metrics: dict[str, dict[str, Any]]  # signal -> its registered measures
    run_ids: dict[str, int | None]

    @property
    def benchmark(self) -> pd.Series:
        """The index's monthly excess return, on the month it was earned."""
        return self.index.net

    @property
    def members(self) -> pd.DataFrame:
        """Month end x bond: in the index after that month end's rebalance."""
        return self.weights.notna()


def run_books(
    panel: pd.DataFrame,
    signals: Mapping[str, tuple[str, str]],
    config: fm.ModelConfig,
    rules: BookRules,
    *,
    engine: Engine | None,
    family: str,
    holdout: bool,
    only: Sequence[str] | None = None,
) -> BookRun:
    """Steps 2-5 on 3.1's scored panel: every signal (or those in ``only``) as a book, backtested and registered.

    The books, and the index beside them, start on the first month end every signal of 3.1's ranks the bonds
    (:func:`first_ranked`), whichever are run, so two runs on one panel share their months. ``holdout`` says whether
    the months reach into the hold-out (``research_core.engine.registry.fence``); the run ids are ``None`` without an
    ``engine``.
    """
    names = list(signals) if only is None else list(only)
    unknown = sorted(set(names) - set(signals))
    if unknown:
        raise KeyError(f"no signal {unknown} in 3.1's model")
    chosen = {name: signals[name] for name in names}
    weights = index_weights(panel)
    earned = earned_returns(panel, weights)
    every = signal_scores(panel, signals)
    months = pd.DatetimeIndex(weights.index)
    dates = months[months >= first_ranked(every)]
    scores = {name: every[name] for name in names}
    books = {name: make_book(scores[name], dates, rules, weights) for name in names}
    backtests = {name: backtest(book, earned, rules.cost_bps) for name, book in books.items()}
    index = backtest(index_book(weights, dates), earned, 0.0)
    metrics: dict[str, dict[str, Any]] = {}
    run_ids: dict[str, int | None] = {}
    for name in names:
        metrics[name], run_ids[name] = finish_run(
            backtests[name],
            index.net,
            registered_settings(config, name, rules),
            asset_class=ASSET_CLASS,
            family=family,
            engine=engine,
            holdout=holdout,
            periods_per_year=MONTHS,
        )
    return BookRun(config, rules, panel, chosen, scores, weights, earned, books, backtests, index, metrics, run_ids)


# ── Reading a run ──────────────────────────────────────────────────────────────────────────────────────────────────


def recost(result: BacktestResult, cost_bps: float) -> pd.Series:
    """The book's monthly return had every trade cost ``cost_bps``: its gross return less that cost of its turnover.

    The engine charges a long-only book nothing but its trades, so this is exactly its net return at that cost.
    """
    return result.gross - result.turnover * cost_bps / 1e4


def breakeven_bps(result: BacktestResult, benchmark: pd.Series) -> float:
    """The cost a trade, in basis points, at which the book's mean monthly return falls to the benchmark's.

    Its mean monthly gross return over the benchmark's, divided by the share of the book it trades in a month: what its
    edge can pay for. 0 when it has no edge before costs.
    """
    both = pd.concat({"gross": result.gross, "traded": result.turnover, "benchmark": benchmark}, axis=1).dropna()
    edge, traded = float((both["gross"] - both["benchmark"]).mean()), float(both["traded"].mean())
    return max(edge, 0.0) / traded * 1e4 if traded > 0 else float("nan")


def book_measures(result: BacktestResult, benchmark: pd.Series) -> dict[str, float]:
    """A book's own measures after costs, those against ``benchmark``, and what its trading costs and holds.

    ``turnover`` is what it buys and sells in a year as a multiple of the book; ``cost_drag`` its growth a year before
    costs less after; ``bonds`` how many it holds on average.
    """
    own = performance(result.net, periods_per_year=MONTHS)
    gross = performance(result.gross, periods_per_year=MONTHS)["cagr"]
    return (
        own
        | active_performance(result.net, benchmark)
        | {
            "turnover": result.metrics(periods_per_year=MONTHS)["turnover"],
            "cost_drag": gross - own["cagr"],
            "breakeven_bps": breakeven_bps(result, benchmark),
            "bonds": float((result.weights > 0).sum(axis=1).mean()),
        }
    )


def book_table(run: BookRun, trials: int | None = None) -> pd.DataFrame:
    """One row per signal's book: :func:`book_measures` against the index, and its deflated active Sharpe ratio.

    ``trials`` deflates every book alike - the family's count once all are registered, rather than each book's count
    when it was registered (the earlier ones are deflated less).
    """
    rows = {name: book_measures(result, run.benchmark) for name, result in run.backtests.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    if trials is not None:
        table["deflated"] = [
            deflated_active(run.backtests[name].net, run.benchmark, rows[name]["information_ratio"], trials)
            for name in table.index
        ]
    return table


def _step(returns: pd.Series, benchmark: pd.Series, turnover: float, months: pd.Index) -> dict[str, float]:
    """One row of :func:`bridge`, over ``months``: the return a year, the benchmark's, the active measures, turnover."""
    both = pd.concat({"r": returns, "b": benchmark}, axis=1).reindex(months).dropna()
    return (
        {
            "cagr": performance(both["r"], periods_per_year=MONTHS)["cagr"],
            "benchmark_cagr": performance(both["b"], periods_per_year=MONTHS)["cagr"],
        }
        | active_performance(both["r"], both["b"])
        | {"turnover": turnover, "months": float(len(both))}
    )


def bridge(model: fm.ModelRun, signal: str, plain: BookRun, book: BookRun) -> pd.DataFrame:
    """From 3.1's measure of a signal's best bucket to its book, one change at a time, on the same months.

    ``plain`` holds the same bonds as 3.1's bucket - its ``exit_`` is its ``enter`` - and ``book`` adds the buffer.
    Rows: 3.1's bucket against 3.1's benchmark (leavers left out of both, bought afresh, no costs); the bucket held
    through leavers, against the index (``plain`` before costs); the buffer added (``book`` before costs); the costs
    added (``book``); and ``plain`` after costs, to show what the buffer saves. Every row covers the book's months.
    """
    bucket = model.returns_report[signal][model.config.long_bucket]
    p, b = plain.backtests[signal], book.backtests[signal]
    turnover = {k: r.metrics(periods_per_year=MONTHS)["turnover"] for k, r in (("plain", p), ("book", b))}
    rules, months, index = book.rules, b.net.index, book.benchmark
    rows = {
        "3.1: its best bucket, bought afresh, leavers left out, no costs": _step(
            bucket, model.benchmark_report, float("nan"), months
        ),
        "held through leavers (they earn the index's return)": _step(p.gross, index, turnover["plain"], months),
        f"+ the buffer: kept while in the best {rules.exit_:.0%}": _step(b.gross, index, turnover["book"], months),
        f"+ costs of {rules.cost_bps:.0f} bp a trade: the book": _step(b.net, index, turnover["book"], months),
        f"(without the buffer, after costs of {plain.rules.cost_bps:.0f} bp)": _step(
            p.net, index, turnover["plain"], months
        ),
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("step")


def bucket_overlap(model: fm.ModelRun, signal: str, run: BookRun) -> pd.Series:
    """Per month end: the share of 3.1's best bucket of ``signal`` that the run's book holds (1: the same bonds)."""
    column = model.signals[signal][1]
    chosen = model.panel[pd.to_numeric(model.panel[column], errors="coerce") == model.config.long_bucket]
    held = run.books[signal] > 0
    out = {}
    for day in pd.DatetimeIndex(chosen["date"].unique()).intersection(pd.DatetimeIndex(held.index)):
        ids = chosen.loc[chosen["date"] == day, "listing_id"].astype(int)
        out[day] = float(month_row(held, day).reindex(ids).fillna(False).mean())
    return pd.Series(out, dtype=float).rename_axis("date")


def exposures(run: BookRun, signal: str, measures: Sequence[str]) -> pd.DataFrame:
    """Month end x (measure, ``book`` | ``index``): the book's weighted average of each panel column, the index's."""
    book = run.books[signal]
    index = run.weights.reindex(book.index)
    out = {}
    for measure in measures:
        values = wide(run.panel, measure).astype(float)
        out[(measure, "book")] = weighted_average(book, values)
        out[(measure, "index")] = weighted_average(index, values)
    return pd.DataFrame(out)


def rating_band(rating: pd.Series) -> pd.Series:
    """Each rating's band (:data:`RATING_BANDS`): ``BB``, ``B``, ``CCC and below``; a missing one ``not rated``."""
    letters = rating.astype("string").str.strip().str.upper().str.extract(r"^([A-Z]+)", expand=False)
    return letters.map(RATING_BANDS).fillna("not rated").astype(object)


def rating_mix(run: BookRun, signal: str) -> pd.DataFrame:
    """Month end x rating band: the book's weight in each band less the index's."""
    bands = wide(run.panel, "rating").apply(rating_band).where(run.members)
    book = run.books[signal]
    index = index_book(run.weights, pd.DatetimeIndex(book.index))
    return weight_by_group(book, bands).sub(weight_by_group(index, bands), fill_value=0.0)


def holdings(run: BookRun, signal: str, date: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The book's bonds after a rebalance (the last by default), best first.

    Its weight in each, who they are, their numbers and every signal's rank (lower better).
    """
    book = run.books[signal]
    d = pd.Timestamp(book.index.max() if date is None else date)
    row = month_row(book, d)
    held = row[row > 0]
    month = run.panel[run.panel["date"] == d].set_index("listing_id")
    who = ["description", "issuer", "rating", "sector_l3", "oas", "price", "mod_dur_worst", "maturity_years"]
    ranks = [rank for rank, _ in run.signals.values()]
    table = month.reindex(held.index.astype(int))[[c for c in who if c in month.columns] + ranks]
    table.insert(0, "weight", held.tolist())
    return table.sort_values(run.signals[signal][0]).rename_axis("listing_id")
