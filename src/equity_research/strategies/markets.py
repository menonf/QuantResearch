"""Each strategy of notebooks 3.1-3.7 in every market: its headline settings unchanged, only the universe chosen.

    results = run_across(cache, engine)          # {(strategy, market): result}, each run registered
    table = comparison_table(results)            # one row per strategy and market, against the market's own index
    grid = table.pivot(index="strategy", columns="market", values="information_ratio")
    later = comparison_table(run_across(cache, engine, holdout=True), since=HOLDOUT_START)  # the hold-out alone
    run = run_config(cache, engine, full_configs("India")["3.5 QGARP"])  # one strategy, 2004-2026, nothing held back

The strategies were designed on the S&P 1500. London and India test them on data they were not shaped on, so nothing
is changed for a market: a change would be a new trial, registered and counted. Every run covers the notebooks'
window (2004-2024, with the hold-out shut), in the market's own currency, against the market's own total-return
benchmark: SPTM, the FTSE All-Share total return and the Nifty 500 total return. The hold-out (2025 on) is then
looked at once: the same books carried on to :data:`HOLDOUT_END`, measured from :data:`HOLDOUT_START` alone.
The per-market notebooks (``us/``, ``uk/``, ``india/``) run each strategy over one window to :data:`FULL_END`, with
nothing held back (:func:`full_configs`); India's run it on NSE's own Nifty 500 too (``"India (NSE)"``).

Steps: :func:`headline_configs` builds each strategy's config in a market; :func:`run_config` runs it with its own
runner and registers it (rerunning a registered config adds a row but no trial); :func:`comparison_table` reads each
run's summary measures and adds what the registry does not keep: the t-statistic of the mean monthly active return,
the costs a year, the names held and the first day the book held any.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any, Protocol

import pandas as pd
from sqlalchemy.engine import Engine

from equity_research.data.cache import ResearchCache
from equity_research.strategies.factor_strategy import StrategyConfig, run_strategy
from equity_research.strategies.garp import GarpConfig, run_garp
from equity_research.strategies.qgarp import QGARP_WEIGHTS, QgarpConfig, run_qgarp
from research_core.analytics.performance.metrics import active_performance, active_t, performance
from research_core.engine.backtest import BacktestResult

AnyConfig = StrategyConfig | GarpConfig | QgarpConfig

#: Each market's broad universe, the one its strategies are compared in.
MARKETS: dict[str, str] = {"US": "SP1500", "UK": "FTSEAS", "India": "IN500"}
#: Every universe a market's notebooks run in: :data:`MARKETS`, and "India (NSE)" - India again, with the membership
#: NSE Indices published for the Nifty 500 (``eqr load-nse``) in place of our rule's India 500. The same shares and
#: prices with another list of members, so the two Indias tell how much the strategies owe to the rule. It is not
#: one of the compared markets: the comparison's tests were written for three.
UNIVERSES: dict[str, str] = {**MARKETS, "India (NSE)": "NIFTY500"}
#: What each market's notebooks print: its currency's symbol, and the name of the total-return benchmark its
#: strategies are measured against (:func:`benchmark_name` knows the exceptions).
SYMBOLS: dict[str, str] = {"US": "$", "UK": "£", "India": "₹"}
BENCHMARKS: dict[str, str] = {"US": "SPTM", "UK": "FTSE All-Share TR", "India": "Nifty 500 TR"}
#: S&P's GARP rules take 150 names, then 75, from the S&P 500. In the other markets they run on the broad universe,
#: which is about as large (the FTSE All-Share ~600 operating companies, the India 500): in a 100-name index they
#: would pick almost every name.
GARP_UNIVERSES: dict[str, str] = {"US": "SP500", "UK": "FTSEAS", "India": "IN500", "India (NSE)": "NIFTY500"}
#: The notebooks' window, with the hold-out (2025 on) shut in every market, even for 3.4 and 3.5, whose own runs
#: opened it in the US.
START, END = "2004-01-01", "2024-12-31"
#: The hold-out, opened once at the owner's request (2026-12-23), after the 2004-2024 comparison was specified: from
#: January 2025 to the last day every market has prices (India's build ends 2026-12-22). The end is a date, not
#: "today", so a rerun of the notebook is the same configuration and not another trial.
HOLDOUT_START, HOLDOUT_END = "2025-01-01", "2026-12-22"
#: The end of the per-market notebooks (``notebooks/equity/3_investment_strategies/<market>/``): one window from 2004
#: to the end of 2026 with no hold-out, at the owner's request (2026-12-23), after the hold-out had been looked at once
#: here. A date, not "today", so a rerun is the same configuration and not another trial; until the year's last day
#: is loaded the runs end at each market's last price.
FULL_END = "2026-12-31"
#: Where notebook 3.7's learned value starts training: the database's first year, in every market.
TRAIN = "2000-01-01"

FIVE = (("value", 1.0), ("quality", 1.0), ("momentum", 1.0), ("low_vol", 1.0), ("issuance", 1.0))
FOUR = FIVE[:4]
#: The index tilt's signals (notebook 3.1).
TILT = (("quality", 1.0), ("issuance", 1.0), ("earnings_value", 1.0), ("consensus_revisions", 1.0))
#: The QGARP rule set the production limits come from (notebook 3.5).
QGARP_RULES = "gems-2026-11"


def _multi_factor(universe: str) -> StrategyConfig:
    """Notebook 3.2: the second version of the multi-factor book, the one 3.3 and 3.7 build on."""
    return StrategyConfig(
        family="multi_factor_lo",
        universe=universe,
        start=START,
        end=END,
        factors=FIVE,
        enter=0.30,
        exit_=0.40,
        long_only=True,
        beta_neutral=False,
        weighting="market_cap",
    )


def _surprise(universe: str) -> StrategyConfig:
    """Notebook 3.3: the multi-factor book with earnings surprise added, the best of the signals tried."""
    return replace(_multi_factor(universe), factors=(*FIVE, ("earnings_surprise", 1.0)))


def _learned(universe: str) -> StrategyConfig:
    """Notebook 3.7: the multi-factor book with the learned value score in place of value."""
    learned = tuple(("ml_value", w) if name == "value" else (name, w) for name, w in FIVE)
    return replace(_multi_factor(universe), factors=learned, train_from=TRAIN)


def _long_short(universe: str) -> StrategyConfig:
    """Notebook 3.6's four-factor long-short book, beta-neutral."""
    return StrategyConfig(
        family="multi_factor_ls",
        universe=universe,
        start=START,
        end=END,
        factors=FOUR,
        enter=0.10,
        exit_=0.20,
        long_only=False,
        beta_neutral=True,
    )


def _qgarp(universe: str) -> QgarpConfig:
    """Notebook 3.5: production's weights and limits, the revisions ranked the right way round."""
    return QgarpConfig(
        universe=universe,
        start=START,
        end=END,
        qgarp_weights=QGARP_WEIGHTS,
        rules=QGARP_RULES,
        fix_revisions_direction=True,
    )


def _index_tilt(universe: str) -> StrategyConfig:
    """Notebook 3.1: the index, leaning towards the better scores; a specification fixed before it first ran."""
    return StrategyConfig(
        family="index_tilt",
        universe=universe,
        start=START,
        end=END,
        factors=TILT,
        long_only=True,
        beta_neutral=False,
        mix="standardised",
        within_sectors=True,
        construction="tilted",
        risk=0.02,
        max_active=0.01,
        neutral=("sector", "size"),
        benchmark="cap_weighted",
        drift_band=0.25,
    )


#: The strategies, by name, in the notebooks' order: each builds its config for a universe.
STRATEGIES: dict[str, Callable[[str], AnyConfig]] = {
    "3.1 index tilt": _index_tilt,
    "3.2 multi-factor": _multi_factor,
    "3.3 multi-factor + earnings surprise": _surprise,
    "3.5 QGARP": _qgarp,
    "3.6 long-short": _long_short,
    "3.7 multi-factor + learned value": _learned,
}
GARP = "3.4 GARP"
#: The signals the compared strategies rank by, whose coverage of each market's members :func:`signal_coverage`
#: measures: a signal LSEG answers thinly in one market leaves that market's books ranked by the others alone.
COVERED = (
    "value",
    "quality",
    "momentum",
    "low_vol",
    "issuance",
    "earnings_surprise",
    "earnings_value",
    "consensus_revisions",
)
#: Long-short books where short selling is not open to an investor (India lends hardly any shares): shown as the
#: spread the factors earned, not as a book anyone could hold.
NOT_INVESTABLE = {("3.6 long-short", "India"), ("3.6 long-short", "India (NSE)")}


def headline_configs(market: str) -> dict[str, AnyConfig]:
    """Each strategy's config in ``market`` (a key of :data:`UNIVERSES`), in the notebooks' order."""
    universe = UNIVERSES[market]
    out = {name: build(universe) for name, build in STRATEGIES.items()}
    # the S&P 500's own benchmark is its level without dividends, hence SPY (as notebook 3.4); elsewhere the
    # universe's own total-return level
    garp = GarpConfig(
        universe=GARP_UNIVERSES[market], start=START, end=END, benchmark="SPY" if market == "US" else None
    )
    names = list(out)
    names.insert(names.index("3.5 QGARP"), GARP)
    return {name: (garp if name == GARP else out[name]) for name in names}


def benchmark_name(config: AnyConfig, market: str) -> str:
    """What ``config`` is measured against in ``market``, as a notebook prints it: the market's, or the config's own."""
    if config.benchmark is None:
        return BENCHMARKS[market]
    return "the cap-weighted universe" if config.benchmark == "cap_weighted" else config.benchmark


class ComparedRun(Protocol):
    """What :func:`comparison_table` reads from a run: every strategy's runner returns these."""

    @property
    def book(self) -> pd.DataFrame:
        """``date x listing_id``: the target weights on each rebalance date."""
        ...

    @property
    def backtest(self) -> BacktestResult:
        """Daily returns, turnover and costs."""
        ...

    @property
    def benchmark(self) -> pd.Series | None:
        """The daily returns the active measures are taken against."""
        ...

    @property
    def metrics(self) -> Mapping[str, Any]:
        """The summary measures, as registered."""
        ...

    @property
    def run_id(self) -> int | None:
        """The registry's id of the run."""
        ...


def run_config(cache: ResearchCache, engine: Engine | None, config: AnyConfig) -> ComparedRun:
    """``config`` by its own runner (registered with ``engine``)."""
    if isinstance(config, GarpConfig):
        return run_garp(cache, config, engine=engine)
    if isinstance(config, QgarpConfig):
        return run_qgarp(cache, config, engine=engine)
    return run_strategy(cache, config, engine=engine)


def holdout_configs(market: str) -> dict[str, AnyConfig]:
    """:func:`headline_configs` carried on to :data:`HOLDOUT_END` with the hold-out opened: the same books, run on.

    They still start in 2004, so the book that enters 2025 is the one the 2004-2024 run held (buffers and learned
    scores carry their history); only the days from :data:`HOLDOUT_START` are measured.
    """
    return {name: replace(c, end=HOLDOUT_END, open_holdout=True) for name, c in headline_configs(market).items()}


def full_configs(market: str) -> dict[str, AnyConfig]:
    """:func:`headline_configs` over the one window 2004 to :data:`FULL_END`, the hold-out opened: nothing held back.

    The per-market notebooks run these; each is a configuration of its own, registered as having touched the hold-out.
    """
    return {name: replace(c, end=FULL_END, open_holdout=True) for name, c in headline_configs(market).items()}


def run_across(
    cache: ResearchCache,
    engine: Engine | None,
    markets: Iterable[str] = tuple(MARKETS),
    strategies: Iterable[str] | None = None,
    *,
    holdout: bool = False,
) -> dict[tuple[str, str], ComparedRun]:
    """``{(strategy, market): result}``: each of ``strategies`` (default all) in each of ``markets``.

    ``holdout``: the runs of :func:`holdout_configs`, into the hold-out, in place of the 2004-2024 ones.
    """
    chosen = None if strategies is None else set(strategies)
    build = holdout_configs if holdout else headline_configs
    out: dict[tuple[str, str], ComparedRun] = {}
    for market in markets:
        for name, config in build(market).items():
            if chosen is None or name in chosen:
                out[name, market] = run_config(cache, engine, config)
    return out


def _held(book: pd.DataFrame) -> tuple[pd.Timestamp | None, float]:
    """The first rebalance that held any name, and the average number of names held from then on."""
    count = (book.fillna(0.0) != 0).sum(axis=1)
    holding = count[count > 0]
    if holding.empty:
        return None, 0.0
    return pd.Timestamp(holding.index[0]), float(holding.mean())


def _numbers(metrics: Mapping[str, Any]) -> dict[str, float]:
    """The registered measures that are numbers (not flags such as whether the run touched the hold-out)."""
    return {k: float(v) for k, v in metrics.items() if isinstance(v, int | float) and not isinstance(v, bool)}


def _measures(run: ComparedRun, since: pd.Timestamp | None, net: pd.Series) -> dict[str, float]:
    """The run's registered measures, or - from ``since`` - the same measures of those days alone."""
    if since is None:
        return _numbers(run.metrics)
    out = performance(net)
    if run.benchmark is not None:
        out |= active_performance(net, run.benchmark[run.benchmark.index >= since])
    turnover = run.backtest.turnover[run.backtest.turnover.index >= since]
    out["turnover"] = float(turnover.sum() / (len(net) / 252)) if len(net) else float("nan")
    if "trials" in run.metrics:
        out["trials"] = float(run.metrics["trials"])
    return out


def comparison_table(results: Mapping[tuple[str, str], ComparedRun], since: str | None = None) -> pd.DataFrame:
    """One row per ``(strategy, market)``: the run's measures against its market's own benchmark.

    The registry's measures (growth, Sharpe, drawdown, beta, active return, tracking error, information ratio,
    turnover, trials and deflated ratios) are joined by four it does not keep: ``active_t`` (the t-statistic of the
    mean monthly active return), ``costs`` (trading costs a year), ``names`` (the average number held) and
    ``first_held`` (the first rebalance with a name: a market whose data starts late begins later). ``since`` (the
    hold-out's first day) measures the days from it alone: growth, Sharpe, drawdown, the active measures, turnover,
    costs and names are those days', the trials still the family's.
    """
    start = None if since is None else pd.Timestamp(since)
    rows = []
    for (strategy, market), run in results.items():
        net = run.backtest.net.dropna()
        net = net if start is None else net[net.index >= start]
        first, names = _held(run.book if start is None else run.book[run.book.index >= start])
        years = len(net) / 252 if len(net) else float("nan")
        costs = run.backtest.costs if start is None else run.backtest.costs[run.backtest.costs.index >= start]
        rows.append(
            {
                "strategy": strategy,
                "market": market,
                **_measures(run, start, net),
                "active_t": float("nan") if run.benchmark is None else active_t(net, run.benchmark),
                "costs": float(costs.sum() / years) if years else float("nan"),
                "names": names,
                "first_held": first,
                "investable": (strategy, market) not in NOT_INVESTABLE,
                "run_id": run.run_id,
            }
        )
    return pd.DataFrame(rows)


def signal_coverage(scores: Mapping[str, pd.DataFrame], members: pd.DataFrame) -> pd.DataFrame:
    """``date x signal``: the share of each rebalance date's members that each signal scores.

    ``scores``: ``{signal: date x listing_id}`` (:func:`~.factor_strategy.factor_scores`); ``members``: ``day x
    listing_id``, read on the scores' dates.
    """
    out = {}
    for name, score in scores.items():
        on = members.reindex(index=score.index, columns=score.columns).fillna(False).astype(bool)
        count = on.sum(axis=1)
        out[name] = (score.notna() & on).sum(axis=1) / count.where(count > 0)
    return pd.DataFrame(out)
