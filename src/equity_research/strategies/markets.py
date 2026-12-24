"""Each strategy of notebooks 3.1-3.7 in every market: its headline settings unchanged, only the universe chosen.

    results = run_across(cache, engine)          # {(strategy, market): result}, each run registered
    table = comparison_table(results)            # one row per strategy and market, against the market's own index
    grid = table.pivot(index="strategy", columns="market", values="information_ratio")
    later = comparison_table(run_across(cache, engine, holdout=True), since=HOLDOUT_START)  # the hold-out alone
    run = run_config(cache, engine, full_configs("India")["3.6 QGARP"])  # one strategy, 2004-2026, nothing held back

The strategies were designed on the S&P 1500. London and India test them on data they were not shaped on, so nothing
is changed for a market: a change would be a new trial, registered and counted. Every run covers the notebooks'
window (2004-2024, with the hold-out shut), in the market's own currency, against the market's own total-return
benchmark: SPTM, the FTSE All-Share total return and the Nifty 500 total return. The hold-out (2025 on) is then
looked at once: the same books carried on to :data:`HOLDOUT_END`, measured from :data:`HOLDOUT_START` alone.
The per-market notebooks (``us/``, ``uk/``, ``india/``) run each strategy over one window to :data:`FULL_END`, with
nothing held back (:func:`full_configs`).

Steps: :func:`headline_configs` builds each strategy's config in a market; :func:`run_config` runs it with its own
runner and registers it (rerunning a registered config adds a row but no trial); :func:`comparison_table` reads each
run's summary measures and adds what the registry does not keep: the t-statistic of the mean monthly active return,
the costs a year, the names held and the first day the book held any.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from equity_research.data.cache import ResearchCache
from equity_research.strategies.factor_strategy import StrategyConfig, run_strategy
from equity_research.strategies.garp import GarpConfig, run_garp
from equity_research.strategies.qgarp import QGARP_WEIGHTS, QgarpConfig, run_qgarp
from research_core.analytics.performance.metrics import active_performance, monthly_pair, performance
from research_core.engine.backtest import BacktestResult

AnyConfig = StrategyConfig | GarpConfig | QgarpConfig

#: Each market's broad universe, the one its strategies are compared in.
MARKETS: dict[str, str] = {"US": "SP1500", "UK": "FTSEAS", "India": "IN500"}
#: S&P's GARP rules take 150 names, then 75, from the S&P 500. In the other markets they run on the broad universe,
#: which is about as large (the FTSE All-Share ~600 operating companies, the India 500): in a 100-name index they
#: would pick almost every name.
GARP_UNIVERSES: dict[str, str] = {"US": "SP500", "UK": "FTSEAS", "India": "IN500"}
#: The notebooks' window, with the hold-out (2025 on) shut in every market, even for 3.5 and 3.6, whose own runs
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
#: Where notebook 3.3's learned value starts training: the database's first year, in every market.
TRAIN = "2000-01-01"

FIVE = (("value", 1.0), ("quality", 1.0), ("momentum", 1.0), ("low_vol", 1.0), ("issuance", 1.0))
FOUR = FIVE[:4]
#: Notebook 3.7's signals.
REVISED = (("quality", 1.0), ("issuance", 1.0), ("earnings_value", 1.0), ("consensus_revisions", 1.0))
#: The QGARP rule set the production limits come from (notebook 3.6).
QGARP_RULES = "gems-2026-11"


def _second_version(universe: str) -> StrategyConfig:
    """Notebook 3.1's second version, over the window that 3.2 and 3.3 start it from."""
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
    """Notebook 3.2's best candidate: the second version with earnings surprise added."""
    return replace(_second_version(universe), factors=(*FIVE, ("earnings_surprise", 1.0)))


def _learned(universe: str) -> StrategyConfig:
    """Notebook 3.3: the second version with the learned value score in place of value."""
    learned = tuple(("ml_value", w) if name == "value" else (name, w) for name, w in FIVE)
    return replace(_second_version(universe), factors=learned, train_from=TRAIN)


def _long_short(universe: str) -> StrategyConfig:
    """Notebook 3.4's four-factor long-short book, beta-neutral."""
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
    """Notebook 3.6: production's weights and limits, the revisions ranked the right way round."""
    return QgarpConfig(
        universe=universe,
        start=START,
        end=END,
        qgarp_weights=QGARP_WEIGHTS,
        rules=QGARP_RULES,
        fix_revisions_direction=True,
    )


def _revised(universe: str) -> StrategyConfig:
    """Notebook 3.7's specification, fixed before it first ran."""
    return StrategyConfig(
        family="revised_lo",
        universe=universe,
        start=START,
        end=END,
        factors=REVISED,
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
    "3.1 multi-factor long-only": _second_version,
    "3.2 + earnings surprise": _surprise,
    "3.3 learned value": _learned,
    "3.4 long-short": _long_short,
    "3.6 QGARP": _qgarp,
    "3.7 revised long-only": _revised,
}
GARP = "3.5 GARP rules"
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
NOT_INVESTABLE = {("3.4 long-short", "India")}


def headline_configs(market: str) -> dict[str, AnyConfig]:
    """Each strategy's config in ``market`` (a key of :data:`MARKETS`), in the notebooks' order."""
    universe = MARKETS[market]
    out = {name: build(universe) for name, build in STRATEGIES.items()}
    # the S&P 500's own benchmark is its level without dividends, hence SPY (as notebook 3.5); elsewhere the
    # universe's own total-return level
    garp = GarpConfig(
        universe=GARP_UNIVERSES[market], start=START, end=END, benchmark="SPY" if market == "US" else None
    )
    names = list(out)
    names.insert(names.index("3.6 QGARP"), GARP)
    return {name: (garp if name == GARP else out[name]) for name in names}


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
        diff = pd.Series(dtype=float)
        if run.benchmark is not None:
            pair = monthly_pair(net, run.benchmark)
            diff = pair["r"] - pair["b"]
        sd = float(diff.std()) if len(diff) > 1 else float("nan")
        first, names = _held(run.book if start is None else run.book[run.book.index >= start])
        years = len(net) / 252 if len(net) else float("nan")
        costs = run.backtest.costs if start is None else run.backtest.costs[run.backtest.costs.index >= start]
        rows.append(
            {
                "strategy": strategy,
                "market": market,
                **_measures(run, start, net),
                "active_t": float(diff.mean() / sd * np.sqrt(len(diff))) if sd > 0 else float("nan"),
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
