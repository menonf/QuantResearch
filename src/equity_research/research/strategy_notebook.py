"""The sections of the notebooks in ``3_investment_strategies/us|uk|india/``: each method shows one.

    notebook = StrategyNotebook(cache, engine, "India", "3.5 QGARP", config=config, second=nse_config)
    notebook.settings()          # what ran
    notebook.performance()       # "How it did"
    notebook.growth()            # "Over time": what 100 became, then side_by_side() for India's second book, ...

Creating it runs the strategy and registers the run (India's: two, the second on NSE's Nifty 500). The numbers come from
:mod:`equity_research.analytics.strategy_report`, whose tables are open to a closer look: ``notebook.report.eras``,
``notebook.report.net``, ``notebook.held.book``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from functools import cached_property

import pandas as pd
from IPython.display import Markdown, display
from sqlalchemy.engine import Engine

from equity_research.analytics import strategy_report as sr
from equity_research.data.cache import ResearchCache
from equity_research.data.sectors import listing_sectors
from equity_research.data.universe import UniverseData, load_universe_data
from equity_research.strategies import markets as mk
from equity_research.strategies import qgarp as qg
from equity_research.strategies.factor_strategy import LEARNED, StrategyResult, cache_factors, factor_scores
from equity_research.strategies.garp import GarpResult
from equity_research.strategies.qgarp import QgarpResult
from research_core import charts
from research_core.analytics.performance.metrics import relative_growth
from research_core.engine.quantiles import order_table, quantile_returns_daily

#: How each measure is printed.
STYLE = {
    "cagr": "{:.1%}",
    "benchmark cagr": "{:.1%}",
    "vol": "{:.1%}",
    "sharpe": "{:.2f}",
    "max_drawdown": "{:.0%}",
    "beta": "{:.2f}",
    "alpha": "{:+.2%}",
    "active_return": "{:+.2%}",
    "tracking_error": "{:.2%}",
    "information_ratio": "{:+.2f}",
    "active_t": "{:+.2f}",
    "up_capture": "{:.2f}",
    "down_capture": "{:.2f}",
    "months ahead": "{:.0%}",
    "turnover": "{:.1f}",
    "costs a year": "{:.2%}",
    "active return at twice the costs": "{:+.2%}",
    "growth at twice the costs": "{:.1%}",
    "book_t": "{:+.2f}",
    "deflated_sharpe": "{:.0%}",
    "deflated_active_sharpe": "{:.0%}",
    "trials": "{:.0f}",
}
APART_STYLE = {
    "weight in common (average)": "{:.0%}",
    "weight in common (lowest)": "{:.0%}",
    "growth a year, NSE's less ours": "{:+.2%}",
    "the gap's volatility a year": "{:.2%}",
    "the gap's t-statistic": "{:+.2f}",
    "months NSE's book was ahead": "{:.0%}",
}
#: The measures of the two books India's notebooks set side by side, in the order shown.
SIDE_BY_SIDE = (
    "cagr",
    "sharpe",
    "max_drawdown",
    "active_return",
    "tracking_error",
    "information_ratio",
    "active_t",
    "book_t",
    "turnover",
)
LARGEST = 20  # the positions listed


def _show(table: pd.DataFrame, style: Mapping[str, str] = STYLE) -> None:
    """``table`` with each column in its own format; a measure that does not apply is a dash."""
    display(table.style.format({c: f for c, f in style.items() if c in table.columns}, na_rep="-"))


class StrategyNotebook:
    """One strategy in one market, run from ``config`` and shown section by section."""

    def __init__(
        self,
        cache: ResearchCache,
        engine: Engine,
        market: str,
        strategy: str,
        *,
        config: mk.AnyConfig,
        second: mk.AnyConfig | None = None,
    ) -> None:
        """Runs and registers ``config``, and ``second`` (India's: the same strategy on NSE's Nifty 500)."""
        pd.set_option("display.width", 160)
        pd.set_option("display.max_columns", 30)
        pd.set_option("display.float_format", lambda v: f"{v:,.4g}")
        charts.style()
        self.cache, self.market, self.strategy = cache, market, strategy
        self.config, self.second_config = config, second
        self.symbol = mk.SYMBOLS[market]
        self.benchmark = mk.benchmark_name(config, market)
        self.long_short = not getattr(config, "long_only", True)  # GARP and QGARP have no such setting: long-only
        self.run = mk.run_config(cache, engine, config)
        self.report = sr.StrategyReport(self.run, self.benchmark, self.long_short)
        self.second: sr.StrategyReport | None = None
        if second is not None:
            self.second = sr.StrategyReport(mk.run_config(cache, engine, second), self.benchmark, self.long_short)
        kind = "long-short book" if self.long_short else "book"
        self._ours, self._nses = f"{kind} on our India 500", f"{kind} on NSE's Nifty 500"
        self._kind = kind

    @cached_property
    def data(self) -> UniverseData:
        """The universe's prices, members and market values over the run's window."""
        return _universe(self.cache, self.config)

    @cached_property
    def held(self) -> sr.Holdings:
        """The book against the universe by market value."""
        return sr.holdings(self.run.book, self.data, long_short=self.long_short)

    def _second(self) -> sr.StrategyReport:
        """The second book, which only India's notebooks have."""
        if self.second is None:
            raise ValueError("this notebook runs one book: give StrategyNotebook a second config to compare two")
        return self.second

    # ------------------------------------------------------------ the sections, in the notebooks' order

    def settings(self) -> None:
        """What was registered, over which days, and every setting of the run."""
        run, net = self.run, self.report.net
        print(
            f"Registered as research run {run.run_id}: trials of the family {self.config.family!r} so far "
            f"{run.metrics['trials']:.0f}"
        )
        print(f"Daily returns from {net.index[0]:%d %B %Y} to {net.index[-1]:%d %B %Y} ({len(net):,} days)")
        if self.second is not None:
            run = self.second.run
            trials = f"trials of the family so far {run.metrics['trials']:.0f}"
            print(f"On NSE's Nifty 500: research run {run.run_id}, {trials}")
        shown = {f.name: getattr(self.config, f.name) for f in fields(self.config)}
        display(pd.Series(shown).astype(str).rename("setting").to_frame())

    def performance(self) -> None:
        """The book and the benchmark on their own, then the bet of one against the other."""
        _show(self.report.own)
        _show(pd.DataFrame({f"against {self.benchmark}": self.report.against}).T)

    def growth(self) -> None:
        """What 100 became: the book (India's: both books) and the benchmark."""
        lines = {f"{self._kind} (after costs)": self.report.net}
        if self.second is not None:
            lines = {f"{self._ours} (after costs)": self.report.net, f"{self._nses} (after costs)": self.second.net}
        charts.growth(
            lines | {self.benchmark: self.report.bench},
            f"What {self.symbol}100 became - {self.strategy}, {self.market}",
            subtitle="the long-short book holds no market: the benchmark is for scale" if self.long_short else None,
            symbol=self.symbol,
        )

    def side_by_side(self) -> None:
        """The books on the two lists of members over the same days, and how far apart they are."""
        table = sr.side_by_side({self._ours: self.report, self._nses: self._second()})
        _show(table[[c for c in SIDE_BY_SIDE if c in table.columns]])
        apart = sr.how_far_apart(self.report, self._second())
        _show(pd.DataFrame({"how far apart": apart}).T, APART_STYLE)
        display(Markdown(sr.apart_in_words(apart)))

    def drawdown_and_names(self) -> None:
        """How far below its best the book was, how far ahead of the benchmark, and how many names it held."""
        charts.drawdown(self.report.net, "How far below its best the book was", subtitle="0 % = at a new high")
        if not self.long_short:
            self._against_the_benchmark()
        book = self.run.book.fillna(0.0)
        names = {"names held": (book > 0).sum(axis=1)}
        if self.long_short:
            names["names sold short"] = (book < 0).sum(axis=1)
        charts.lines(names, "Names in the book at each rebalance")

    def _against_the_benchmark(self) -> None:
        """Growth relative to the benchmark: the book's, or both books'."""
        title, lines = f"The book against {self.benchmark}", {"ahead of the benchmark by": self.report}
        if self.second is not None:
            title, lines = f"The books against {self.benchmark}", {self._ours: self.report, self._nses: self.second}
        days = sr.common_days(*lines.values())
        charts.lines(
            {name: relative_growth(report.net.loc[days], self.report.bench) for name, report in lines.items()},
            title,
            subtitle="growth relative to it",
            percent=True,
        )

    def years_and_eras(self) -> None:
        """Each calendar year against the benchmark, then each era."""
        years = self.report.years
        display(years.style.format("{:+.1%}"))
        charts.yearly_bars(
            years[["difference"]].rename(columns={"difference": "book minus benchmark"}),
            "Each year: the book's return minus the benchmark's",
        )
        _show(self.report.eras)

    def holdings(self) -> None:
        """Names and active share, then the last rebalance: sectors against the index and the largest positions."""
        summary = self.held.summary
        style = {k: "{:.0f}" if k.startswith(("names", "members")) else "{:.0%}" for k in summary}
        _show(pd.DataFrame({self.strategy: summary}).T, style)
        day = self.held.last_day
        weights, index = pd.Series(self.held.book.loc[day]), pd.Series(self.held.index.loc[day])
        sectors = listing_sectors(self.cache, weights.index, day).reindex(weights.index)
        if self.long_short:
            tilt, title = weights, f"Net weight by sector on {day:%d %B %Y} (long less short)"
        else:
            tilt, title = weights - index, f"Sector weight against the index on {day:%d %B %Y}"
        charts.ranked_bars(tilt.groupby(sectors.to_numpy()).sum(), title, percent=True)

        largest = weights[weights != 0].abs().sort_values(ascending=False).head(LARGEST).index
        ids = ", ".join(str(int(i)) for i in largest)
        names = self.cache.query(f"SELECT listing_id, name FROM core.listing WHERE listing_id IN ({ids})")
        top = pd.DataFrame(
            {
                "name": names.set_index("listing_id")["name"].reindex(largest),
                "sector": sectors.reindex(largest),
                "weight": weights.reindex(largest),
                "index weight": index.reindex(largest),
            }
        )
        print(f"The {len(largest)} largest positions after the rebalance of {day:%d %B %Y}:")
        _show(top, {"weight": "{:+.2%}", "index weight": "{:.2%}"})

    def signals(self) -> None:
        """How many members each signal scores, year by year, then how well each score sorted them into tenths."""
        run, data = self.run, self.data
        returns, members = data.returns, data.members
        if isinstance(run, QgarpResult):
            coverage = qg.coverage_over_time(run.composites, qg.COMPOSITES[:-1])
            # score_panel turns each percentile rank round, so higher is better, as QGARP's own score
            scores = {
                "QGARP": run.score,
                "value": qg.score_panel(run.composites, "pct_rank_value_composite"),
                "growth": qg.score_panel(run.composites, "pct_rank_growth_composite"),
                "quality alpha": qg.score_panel(run.composites, "pct_rank_quality_alpha"),
                "quality defensive": qg.score_panel(run.composites, "pct_rank_quality_defensive"),
            }
            returns, members = run.returns, run.members
        elif isinstance(run, GarpResult):
            scores = {"growth": run.growth_z, "quality and value": run.quality_value_z}
            coverage = mk.signal_coverage(scores, members)
        else:
            assert isinstance(run, StrategyResult)
            extra = cache_factors(self.cache, data, run.config)  # consensus revisions are read from the cache
            named = [name for name, _ in run.config.factors if name not in LEARNED]
            signals = {name: factor_scores(data, name, extra=extra) for name in named}
            coverage = mk.signal_coverage(signals, members)
            scores = {"combined score": run.scores, **signals}
        style = coverage.groupby(pd.DatetimeIndex(coverage.index).year).mean().T.style.format("{:.0%}")
        if isinstance(run, StrategyResult):
            style = style.background_gradient(cmap="Greens", vmin=0, vmax=1, axis=None)
        display(style)
        excess, t = sr.tenths(scores, returns, members)
        display(excess.style.format("{:+.1%}"))
        display(t.style.format("{:+.1f}"))

    @cached_property
    def _fifths(self) -> dict[str, pd.DataFrame]:
        """``{score, on whose list: the daily returns of its fifths}``, from the books' first day."""
        first = sr.common_days(self.report, self._second())[0]  # a score can begin before its book (learned value does)
        out = {}
        for members_of, run in {"our India 500": self.run, "NSE's Nifty 500": self._second().run}.items():
            data = self.data if run is self.run else self._second_data
            for name, score in _rankings(run).items():
                out[f"{name}, {members_of}"] = quantile_returns_daily(score, data.returns, data.members).loc[first:]
        return out

    @cached_property
    def _second_data(self) -> UniverseData:
        """:attr:`data` of the second book's universe."""
        assert self.second_config is not None
        return _universe(self.cache, self.second_config)

    def fifths(self) -> None:
        """Each fifth of the ranking held as a book, on both lists: do they fan out in order?"""
        for name, daily in self._fifths.items():
            charts.fifths(
                daily,
                f"{name[0].upper()}{name[1:]}: each fifth",
                subtitle="Growth relative to the average scored member (1x = the same); Q1 = the best scores",
            )

    def fifths_in_order(self) -> None:
        """Each step down the ranking with its t-statistic, and in how many eras the order held."""
        order = order_table(self._fifths, sr.ERAS)
        fifths = [c for c in order.columns if c.startswith("Q")]
        steps = [c for c in order.columns if c.startswith("t Q")]
        eras = order["eras"].astype(str)
        shown = order[[*fifths, "in order", *steps]].assign(
            **{
                "in order": order["in order"].map({True: "yes", False: "no"}),
                "eras Q1 beat Q5": order["eras best beat worst"].astype(str) + " of " + eras,
                "eras in full order": order["eras in order"].astype(str) + " of " + eras,
            }
        )
        _show(shown, dict.fromkeys(fifths, "{:+.1%}") | dict.fromkeys(steps, "{:+.1f}"))
        display(Markdown("\n".join(sr.order_in_words(str(name), row) for name, row in order.iterrows())))

    def findings(self) -> None:
        """The results in words, printed from the numbers above."""
        display(Markdown("\n".join(sr.findings(self.report, self.held.summary))))


def _universe(cache: ResearchCache, config: mk.AnyConfig) -> UniverseData:
    """The data of the universe and window ``config`` names."""
    return load_universe_data(cache, config.universe, config.start, config.end)


def _rankings(run: mk.ComparedRun) -> dict[str, pd.DataFrame]:
    """The scores a strategy buys by, whose fifths are drawn."""
    if isinstance(run, GarpResult):
        return {"growth score": run.growth_z, "quality and value score": run.quality_value_z}
    if isinstance(run, QgarpResult):
        return {"QGARP score": run.score.where(qg.with_accounts(run.composites))}  # none: the middle, tied (see there)
    assert isinstance(run, StrategyResult)
    return {"combined score": run.scores}
