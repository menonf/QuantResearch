"""The strategies of notebooks 3.1-3.7 in every market: one set of settings, the universe the only change."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from equity_research import regression
from equity_research.analytics.dashboard import FACTOR_BOOKS
from equity_research.strategies import markets as mk
from equity_research.strategies.factor_strategy import StrategyConfig
from equity_research.strategies.garp import GarpConfig
from research_core.engine.backtest import BacktestResult


def test_each_market_runs_the_same_settings_on_its_own_universe() -> None:
    us = mk.headline_configs("US")
    assert list(us) == [
        "3.1 index tilt",
        "3.2 multi-factor",
        "3.3 multi-factor + earnings surprise",
        mk.GARP,
        "3.5 QGARP",
        "3.6 long-short",
        "3.7 multi-factor + learned value",
    ]
    for market, universe in mk.MARKETS.items():
        configs = mk.headline_configs(market)
        assert list(configs) == list(us)
        for name, config in configs.items():
            assert (config.start, config.end, config.open_holdout) == (mk.START, mk.END, False)  # the hold-out shut
            if isinstance(config, GarpConfig):
                assert config.universe == mk.GARP_UNIVERSES[market]
                assert config.benchmark == ("SPY" if market == "US" else None)  # elsewhere: the universe's own
                continue
            assert config.universe == universe
            assert replace(config, universe="SP1500") == us[name]  # nothing else changes


def test_each_book_is_named_against_what_it_is_measured_by() -> None:
    us, india = mk.full_configs("US"), mk.full_configs("India")
    assert mk.benchmark_name(us["3.2 multi-factor"], "US") == "SPTM"
    assert mk.benchmark_name(us["3.1 index tilt"], "US") == "the cap-weighted universe"
    assert mk.benchmark_name(us[mk.GARP], "US") == "SPY"  # its own, not the market's
    assert mk.benchmark_name(india[mk.GARP], "India") == "Nifty 500 TR"


def test_the_learned_score_replaces_value_and_trains_from_the_first_year() -> None:
    learned = mk.headline_configs("India")["3.7 multi-factor + learned value"]
    assert isinstance(learned, StrategyConfig)
    assert dict(learned.factors) == {"ml_value": 1.0, "quality": 1.0, "momentum": 1.0, "low_vol": 1.0, "issuance": 1.0}
    assert learned.train_from == mk.TRAIN


@dataclass(frozen=True)
class _Run:
    book: pd.DataFrame
    backtest: BacktestResult
    benchmark: pd.Series | None
    metrics: dict[str, Any]
    run_id: int | None


def _run(days: pd.DatetimeIndex, active: float, run_id: int) -> _Run:
    rng = np.random.default_rng(run_id)
    bench = pd.Series(rng.normal(0.0004, 0.01, len(days)), index=days)
    net = bench + active + pd.Series(rng.normal(0.0, 0.002, len(days)), index=days)
    zero = pd.Series(0.0, index=days)
    costs = pd.Series(0.0001, index=days)
    book = pd.DataFrame({1: [0.0, 0.5, 0.5], 2: [0.0, 0.5, 0.0], 3: [0.0, 0.0, 0.5]}, index=days[[0, 21, 42]])
    backtest = BacktestResult(gross=net + costs, net=net, turnover=zero, costs=costs, weights=pd.DataFrame())
    return _Run(book, backtest, bench, {"sharpe": 0.5, "trials": 3, "holdout": False}, run_id)


def test_the_table_measures_each_run_against_its_own_market() -> None:
    days = pd.bdate_range("2004-01-01", periods=504)
    results = {("3.6 long-short", "US"): _run(days, 0.0002, 1), ("3.6 long-short", "India"): _run(days, -0.0002, 2)}
    table = mk.comparison_table(results).set_index("market")
    run = results["3.6 long-short", "US"]
    assert run.benchmark is not None
    monthly = (1 + pd.concat({"r": run.backtest.net, "b": run.benchmark}, axis=1)).groupby(days.to_period("M")).prod()
    diff = monthly["r"] - monthly["b"]
    assert table.loc["US", "active_t"] == pytest.approx(diff.mean() / diff.std() * np.sqrt(len(diff)))
    t_stats = table["active_t"].astype(float)
    assert t_stats["US"] > 0 > t_stats["India"]
    assert table.loc["US", "costs"] == pytest.approx(0.0252)  # a basis point a day, 252 days a year
    # the empty first book is left out of both
    assert table.loc["US", "first_held"] == days[21] and table.loc["US", "names"] == 2.0
    assert table.loc["US", "sharpe"] == 0.5 and table.loc["US", "trials"] == 3 and "holdout" not in table
    assert bool(table.loc["US", "investable"]) and not bool(table.loc["India", "investable"])  # India lends no shares


def test_coverage_counts_the_members_a_signal_scores() -> None:
    days = pd.DatetimeIndex(["2010-01-29", "2010-02-26"])
    members = pd.DataFrame({1: [True, True], 2: [True, True], 3: [False, True], 4: [False, False]}, index=days)
    scores = {
        "value": pd.DataFrame({1: [0.5, 0.1], 2: [np.nan, 0.2], 3: [9.0, np.nan], 4: [1.0, 1.0]}, index=days),
    }
    coverage = mk.signal_coverage(scores, members)
    # January: 1 of 2 members (3 and 4 are scored but not members); February: 2 of 3
    assert coverage["value"].tolist() == pytest.approx([0.5, 2 / 3])


def test_the_hold_out_carries_the_same_books_on_with_it_opened() -> None:
    for market in mk.MARKETS:
        later, earlier = mk.holdout_configs(market), mk.headline_configs(market)
        assert list(later) == list(earlier)
        for name, config in later.items():
            assert (config.start, config.end, config.open_holdout) == (mk.START, mk.HOLDOUT_END, True)
            assert replace(config, end=mk.END, open_holdout=False) == earlier[name]  # nothing else changes


def test_the_full_window_runs_to_the_end_of_2026_with_nothing_held_back() -> None:
    for market in mk.MARKETS:
        full, earlier = mk.full_configs(market), mk.headline_configs(market)
        assert list(full) == list(earlier)
        for name, config in full.items():
            assert (config.start, config.end, config.open_holdout) == ("2004-01-01", "2026-12-31", True)
            assert replace(config, end=mk.END, open_holdout=False) == earlier[name]  # nothing else changes


def test_the_hold_out_is_measured_from_its_first_day_alone() -> None:
    days = pd.bdate_range("2024-01-01", "2025-12-31")
    run = _run(days, 0.0, 3)
    assert run.benchmark is not None
    later = days >= pd.Timestamp("2025-01-01")
    net = run.benchmark + np.where(later, -0.0005, 0.0005)  # ahead of the index in 2024, behind it in 2025
    costs = pd.Series(np.where(later, 0.0002, 0.0001), index=days)
    run = replace(run, backtest=replace(run.backtest, net=net, costs=costs))
    whole = mk.comparison_table({("3.2 multi-factor", "US"): run}).iloc[0]
    held = mk.comparison_table({("3.2 multi-factor", "US"): run}, since="2025-01-01").iloc[0]
    assert whole["sharpe"] == 0.5  # the registry's measures, over the whole run
    assert held["active_return"] < 0 and held["active_t"] < 0  # the hold-out's own days
    assert held["costs"] == pytest.approx(0.0002 * 252, rel=0.02) and held["trials"] == 3


def test_the_regression_check_reruns_only_families_a_notebook_registers() -> None:
    """A family no notebook registers has no run in a new database, and the check would stop there."""
    registered = {config.family for config in mk.headline_configs("US").values()}
    registered |= {config.family for config in FACTOR_BOOKS.values()}  # notebook 4.1's books
    assert set(regression.FAMILIES) == registered
