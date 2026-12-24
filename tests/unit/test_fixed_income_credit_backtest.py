"""The credit factor model's signals held as books through the engine (strategies.credit_backtest), synthetic index."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from fixed_income_research.strategies import credit_backtest as cb
from fixed_income_research.strategies import factor_model as fm

NOTCHES = ("BB1", "BB3", "B2", "B3", "CCC1")
HY = {"YP": {"value": 0.33, "momentum": 0.33, "size": 0.0, "low_risk": 0.33}, "LE": {"value": -0.25, "low_risk": 0.25}}
LEAVES = 24  # the bonds whose number is a multiple of 10 are in no file after this month end's


def _rows(months: int = 37, bonds: int = 60, seed: int = 3) -> pd.DataFrame:
    """Month ends from December 2019; next month's return rises with this month's spread; some bonds leave."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-12-31", periods=months, freq="ME")
    due = pd.Timestamp("2020-01-31") + pd.to_timedelta(rng.uniform(365, 3650, bonds), unit="D")
    notch = rng.choice(NOTCHES, bonds)
    oas = rng.uniform(200.0, 900.0, (months, bonds))
    excess = np.empty_like(oas)
    excess[0] = rng.normal(0.0, 0.02, bonds)
    excess[1:] = 0.00004 * (oas[:-1] - 500.0) + rng.normal(0.0, 0.004, (months - 1, bonds))
    out = []
    for i, d in enumerate(dates):
        for b in range(bonds):
            if b % 10 == 0 and i > LEAVES:
                continue
            out.append(
                {
                    "date": d,
                    "listing_id": 500 + b,
                    "bond_id": f"US{b:010d}",
                    "description": f"Bond {b}",
                    "issuer": f"T{b // 2}",
                    "rating": notch[b],
                    "maturity_date": due[b],
                    "sector_l3": "Energy" if b % 2 else "Media",
                    "oas": oas[i, b],
                    "ytw": oas[i, b] / 100.0 + 4.0,
                    "price": 100.0 - oas[i, b] / 50.0,
                    "mod_dur_worst": 2.0 + b % 5,
                    "mkt_weight": 100.0 * (1 + b % 3) / (2 * bonds),  # 100 in all, as ICE prints it
                    "excess_return": excess[i, b],
                }
            )
    return pd.DataFrame(out)


def _scored() -> tuple[pd.DataFrame, dict[str, tuple[str, str]], fm.ModelConfig]:
    config = fm.ModelConfig(index="H0A0", regime_weights=HY, momentum_months=3)
    panel, signals = fm.score(_rows(), config)
    return panel, signals, config


def _runs() -> tuple[cb.BookRun, cb.BookRun, fm.ModelConfig]:
    panel, signals, config = _scored()
    book = cb.run_books(panel, signals, config, cb.BookRules(), engine=None, family=cb.FAMILY, holdout=False)
    plain = cb.run_books(panel, signals, config, cb.BookRules(exit_=0.2), engine=None, family=cb.FAMILY, holdout=False)
    return book, plain, config


def test_book_rules_are_checked() -> None:
    assert cb.BookRules() == cb.BookRules(enter=0.2, exit_=0.3, weighting="equal", cost_bps=25.0)
    with pytest.raises(ValueError, match="enter"):
        cb.BookRules(enter=0.3, exit_=0.2)
    with pytest.raises(ValueError, match="weighting"):
        cb.BookRules(weighting="duration")
    with pytest.raises(ValueError, match="negative"):
        cb.BookRules(cost_bps=-1.0)


def test_a_bond_that_left_earns_the_index_return_of_its_last_month() -> None:
    panel, _, _ = _scored()
    weights = cb.index_weights(panel)
    earned = cb.earned_returns(panel, weights)
    assert weights.sum(axis=1).iloc[0] == pytest.approx(1.0)  # ICE's percent as a fraction
    dates = pd.DatetimeIndex(weights.index)
    gone, after = dates[LEAVES], dates[LEAVES + 1]
    raw = cb.wide(panel, "excess_return")
    held = cb.month_row(weights, gone).dropna()
    there = cb.month_row(raw, after).reindex(held.index)
    known = held[there.notna()]
    index_return = float((known * there[known.index]).sum() / known.sum())
    assert float(earned[500][after]) == pytest.approx(index_return)  # bond 0 left: in no file after the month end
    assert np.isnan(float(earned[500][dates[LEAVES + 2]]))  # and is held by nothing after that
    assert float(earned[501][after]) == pytest.approx(float(raw[501][after]))  # a bond still there keeps its own


def test_the_book_buys_3_1s_best_fifth_and_keeps_a_holding_inside_the_buffer() -> None:
    book, plain, config = _runs()
    model = fm.measure(book.panel, book.signals, config)
    later = pd.DatetimeIndex(plain.books["composite"].index)[6:]  # after the factors' first months (median fills)
    overlap = cb.bucket_overlap(model, "composite", plain).loc[later[:-1]]
    assert overlap.min() == pytest.approx(1.0)  # without a buffer the book is 3.1's best bucket
    held, kept = plain.books["composite"] > 0, book.books["composite"] > 0
    assert ((held & ~kept).sum(axis=1) == 0).all()  # the buffer only adds names: every fresh entry is bought
    pct = book.scores["composite"].loc[kept.index].rank(axis=1, pct=True)
    extra = kept & ~held
    assert extra.to_numpy().any()  # some holdings stayed while out of the best fifth...
    assert ((pct > 0.7 - 1e-12) | ~extra).all().all()  # ... but inside the best 30 %
    assert np.allclose(book.books["composite"].sum(axis=1), 1.0)  # equally weighted, fully invested


def test_the_books_start_once_every_signal_ranks_the_bonds() -> None:
    book, plain, _ = _runs()
    first = cb.first_ranked(book.scores)
    months = pd.DatetimeIndex(book.weights.index)
    before = months[months < first][-1]
    assert all(cb.ranks(cb.month_row(s, first)) for s in book.scores.values())
    assert not all(cb.ranks(cb.month_row(s, before)) for s in book.scores.values())  # a factor still one filled value
    assert all(b.index[0] == first for b in [*book.books.values(), *plain.books.values()])
    assert book.benchmark.index[0] == months[months > first][0]  # the index measured over the books' months
    assert np.allclose(pd.concat(book.books).sum(axis=1), 1.0)  # no month without a book


def test_the_engine_earns_each_months_book_and_costs_are_exact() -> None:
    book, plain, _ = _runs()
    result, weights = plain.backtests["value"], plain.books["value"]
    dates = pd.DatetimeIndex(weights.index)
    for formed, earned_on in itertools.pairwise(dates):
        expected = float((cb.month_row(weights, formed) * cb.month_row(plain.earned, earned_on).fillna(0.0)).sum())
        assert float(result.gross[earned_on]) == pytest.approx(expected)
    index = cb.index_book(plain.weights, dates)
    earned_5 = cb.month_row(plain.earned, dates[5])
    assert float(plain.benchmark[dates[5]]) == pytest.approx(float((cb.month_row(index, dates[4]) * earned_5).sum()))
    b = book.backtests["value"]
    assert np.allclose(cb.recost(b, book.rules.cost_bps), b.net)  # the engine charged exactly the trades
    even = cb.breakeven_bps(b, book.benchmark)
    gap = (cb.recost(b, even) - book.benchmark).dropna().mean() if even > 0 else 0.0
    assert gap == pytest.approx(0.0, abs=1e-12)  # at the break-even cost the book earns the index's mean


def test_book_table_and_the_registered_settings() -> None:
    book, _, config = _runs()
    table = cb.book_table(book, trials=14)
    assert list(table.index) == list(book.signals)
    for column in ("cagr", "active_return", "information_ratio", "turnover", "cost_drag", "breakeven_bps", "deflated"):
        assert column in table.columns
    assert (table["cost_drag"] > 0).all() and table["deflated"].between(0, 1).all()
    # a fifth to 30 % of the 54 to 60 bonds (size's issuers tie in weight here, so a tied block can enter whole)
    assert table["bonds"].drop("size").between(0.2 * 54, 0.3 * 60).all()
    settings = cb.registered_settings(config, "composite_YP", book.rules)
    assert settings["book"] == {"enter": 0.2, "exit_": 0.3, "weighting": "equal", "cost_bps": 25.0}
    assert settings["signal"] == "composite_YP" and settings["leavers"] == "index return"
    assert not set(cb.BUCKET_SETTINGS) & set(settings)  # 3.1's bucket settings are not the book's
    assert "factor_weights" not in cb.registered_settings(config, "value", book.rules)
    assert set(book.run_ids.values()) == {None}  # no engine: measured, not registered


def test_the_bridge_runs_from_3_1s_bucket_to_the_book() -> None:
    book, plain, config = _runs()
    model = fm.measure(book.panel, book.signals, config)
    steps = cb.bridge(model, "composite_YP", plain, book)
    assert len(steps) == 5 and steps.index[0].startswith("3.1")
    last = book.backtests["composite_YP"].net
    assert steps["cagr"].iloc[3] == pytest.approx(
        cb.book_measures(book.backtests["composite_YP"], book.benchmark)["cagr"]
    )
    assert steps["cagr"].iloc[2] > steps["cagr"].iloc[3]  # costs take something
    assert steps["months"].iloc[3] == len(last.dropna())
    assert steps["turnover"].iloc[2] < steps["turnover"].iloc[1]  # the buffer trades less


def test_what_the_book_holds_against_the_index() -> None:
    book, _, _ = _runs()
    seen = cb.exposures(book, "value", ["oas", "mod_dur_worst"])
    assert [tuple(c) for c in seen.columns] == [
        ("oas", "book"),
        ("oas", "index"),
        ("mod_dur_worst", "book"),
        ("mod_dur_worst", "index"),
    ]
    mix = cb.rating_mix(book, "value")
    assert np.allclose(mix.sum(axis=1), 0.0)  # the book's weights and the index's each sum to one
    assert set(mix.columns) <= {"BB", "B", "CCC and below"}
    held = cb.holdings(book, "composite_YP")
    assert held["weight"].sum() == pytest.approx(1.0)
    assert held["composite_YP_rank"].is_monotonic_increasing
    assert list(cb.rating_band(pd.Series(["BB1", "b3", "CCC2", "D", "NR", None]))) == [
        "BB",
        "B",
        "CCC and below",
        "CCC and below",
        "not rated",
        "not rated",
    ]
