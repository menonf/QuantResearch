"""The desk's factor model of a bond index (strategies.factor_model), on a small synthetic index."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fixed_income_research.strategies import factor_model as fm

NOTCHES = ("BB1", "BB2", "BB3", "B1", "B2", "B3", "CCC1")
SECTORS = ("Energy", "Media", "Retail", "Healthcare")
HY = {"YP": {"value": 0.33, "momentum": 0.33, "size": 0.0, "low_risk": 0.33}, "LE": {"value": -0.25, "low_risk": 0.25}}


def _rows(months: int = 14, bonds: int = 60, seed: int = 0) -> pd.DataFrame:
    """One row per month end and bond: three bonds an issuer, most bonds in most months, plausible numbers."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-11-30", periods=months, freq="ME")  # through February 2024, a leap year
    due = pd.Timestamp("2024-01-31") + pd.to_timedelta(rng.uniform(365, 3650, bonds), unit="D")
    notch = rng.choice(NOTCHES, bonds)
    sector = rng.choice(SECTORS, bonds // 3)
    out = []
    for d in dates:
        for b in range(bonds):
            if rng.random() < 0.06:  # out of the index this month
                continue
            out.append(
                {
                    "date": d,
                    "bond_id": f"US{b:010d}",
                    "issuer": f"T{b // 3}",
                    "rating": notch[b],
                    "maturity_date": due[b],
                    "sector_l3": sector[b // 3],
                    "oas": rng.uniform(200.0, 800.0),
                    "mkt_weight": rng.uniform(0.5, 2.0),
                    "excess_return": rng.normal(0.003, 0.02),
                }
            )
    return pd.DataFrame(out)


def _config(**changes: object) -> fm.ModelConfig:
    settings: dict[str, object] = {"index": "H0A0", "regime_weights": HY, "momentum_months": 3} | changes
    return fm.ModelConfig(**settings)  # type: ignore[arg-type]


def test_bucket_one_is_the_best_and_ties_still_fill_every_bucket() -> None:
    values = pd.Series([5.0, 1.0, 4.0, 2.0, 3.0, np.nan])
    assert fm.buckets(values, 5, higher_is_better=True).tolist()[:5] == [1, 5, 2, 4, 3]
    assert fm.buckets(values, 5, higher_is_better=False).tolist()[:5] == [5, 1, 4, 2, 3]
    assert np.isnan(fm.buckets(values, 5, True).iloc[5])
    tied = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0])  # a median fill: one value six times
    assert set(fm.buckets(tied, 5, higher_is_better=False)) == {1, 2, 3, 4, 5}
    assert fm.buckets(pd.Series([1.0, 1.0, 1.0]), 5, True).isna().all()


def test_momentum_compounds_the_rows_before_this_one() -> None:
    rows = fm.prepare(_rows())
    mom = fm.factor_momentum(rows, window=3)
    one = rows[rows["bond_id"] == "US0000000007"]
    r = one["excess_return"].to_numpy()
    for i in range(len(one)):
        expected = np.prod(1 + r[i - 3 : i]) - 1 if i >= 3 else np.nan
        assert mom.loc[one.index[i]] == pytest.approx(expected, nan_ok=True, rel=1e-14)
    # the desk's notebook's own expression, which the vectorised one replaces
    theirs = rows.groupby("bond_id")["excess_return"].transform(
        lambda x: (1 + x.shift(1)).rolling(3).apply(np.prod, raw=True) - 1
    )
    assert np.allclose(mom, theirs, rtol=0, atol=1e-15, equal_nan=True)


def test_value_is_the_spread_above_the_fit_and_reads_no_later_month() -> None:
    years = np.arange(1.0, 13.0)
    oas = 300.0 + 50.0 * years
    oas[5] += 100.0  # above the line the others lie on: cheap
    month = pd.DataFrame({"oas": oas, "maturity_years": years, "_oas_chg": [0.0] * 12, "rating": ["B1"] * 12})
    gap = fm.oas_regression(month, ["maturity_years", "_oas_chg"], ["rating"])
    assert gap is not None and gap.idxmax() == 5 and gap.loc[5] > 0
    assert fm.oas_regression(month.head(3), ["maturity_years", "_oas_chg"], ["rating"]) is None  # too few bonds

    rows = fm.prepare(_rows())
    dates = sorted(rows["date"].unique())[3::4]
    check = fm.point_in_time_check(rows, dates, _config(), factors=("value", "momentum", "size", "low_risk"))
    assert (check.drop(columns="bonds").to_numpy() == 0).all()
    assert (check["bonds"] > 40).all()


def test_size_is_the_issuer_weight_and_low_risk_the_maturity_and_rating_blend() -> None:
    rows = fm.prepare(_rows())
    size = fm.factor_size(rows)
    first = rows[rows["date"] == rows["date"].min()]
    t0 = first[first["issuer"] == "T0"]
    assert np.allclose(size.loc[t0.index], t0["mkt_weight"].sum())
    risk = fm.factor_low_risk(first, "H0A0")
    shortest = first["maturity_years"].idxmin()
    expected = 0.5 * (1 / len(first)) + 0.5 * fm.HY_RATING_RANK[first.loc[shortest, "rating"]]
    assert risk.loc[shortest] == pytest.approx(expected)
    assert fm.rating_rank_for("C0A0") is fm.IG_RATING_RANK and fm.rating_rank_for("HPID") is fm.HY_RATING_RANK


def test_the_composites_add_the_filled_ranks_and_bucket_one_holds_the_lowest() -> None:
    config = _config()
    panel, signals = fm.score(_rows(), config)
    assert list(signals) == ["momentum", "value", "low_risk", "size", "composite", "composite_YP", "composite_LE"]
    assert panel[[f"{f}_rank" for f in config.factors]].notna().all().all()  # filled in every month
    expected = sum(0.25 * panel[f"{f}_rank"] for f in config.factors)
    assert np.allclose(panel["composite_rank"], expected)
    yp = 0.33 * (panel["momentum_rank"] + panel["value_rank"] + panel["low_risk_rank"])
    assert np.allclose(panel["composite_YP_rank"], yp)
    last = panel[panel["date"] == panel["date"].max()]
    best, worst = last[last["composite_quintile"] == 1], last[last["composite_quintile"] == 5]
    assert best["composite_rank"].max() <= worst["composite_rank"].min()
    table = fm.coverage(panel, config.factors)
    assert table.loc["momentum", "first_valid"] == panel["date"].sort_values().unique()[3]  # three rows back
    assert table.loc["size", "missing"] == 0


def test_a_basket_earns_the_next_file_and_a_bond_that_leaves_is_left_out() -> None:
    config = _config()
    model = fm.run_model(_rows(), config)
    nxt = model.panel_next
    formed = sorted(nxt["date"].unique())[6]
    after = sorted(nxt["date"].unique())[7]
    now, then = nxt[nxt["date"] == formed], model.panel[model.panel["date"] == after].set_index("bond_id")
    assert np.allclose(now["next_month_return"], then["excess_return"].reindex(now["bond_id"]), equal_nan=True)
    left = now[~now["bond_id"].isin(then.index)]
    assert len(left) > 0 and left["next_month_return"].isna().all()

    held = now.dropna(subset=["next_month_return"])
    q1 = held[held["composite_quintile"] == 1]
    assert model.returns_by_signal["composite"].loc[formed, 1] == pytest.approx(q1["next_month_return"].mean())
    weights = held["mkt_weight"] / held["mkt_weight"].sum()
    assert model.benchmark.loc[formed] == pytest.approx((weights * held["next_month_return"]).sum())
    by_weight = fm.bucket_returns(nxt, "composite_quintile", "mktcap").loc[formed, 1]
    assert by_weight == pytest.approx(np.average(q1["next_month_return"], weights=q1["mkt_weight"]))

    # the reports are on the month earned; relabelling changes no number
    report = model.returns_report["composite"]
    assert report.index[0] == pd.Timestamp("2023-12-31")
    assert np.allclose(report[1].to_numpy(), model.returns_by_signal["composite"][1].to_numpy(), equal_nan=True)
    stamped = fm.to_realisation_stamp(pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-31", "2024-02-29"])))
    assert list(stamped.index) == list(pd.to_datetime(["2024-02-29", "2024-03-31"]))


def test_the_measures() -> None:
    months = pd.date_range("2020-01-31", periods=24, freq="ME")
    steady = pd.Series(0.01, index=months)
    assert fm.ann_return(steady) == pytest.approx(1.01**12 - 1)
    bench = pd.Series(np.random.default_rng(1).normal(0.005, 0.02, 24), index=months)
    alpha, beta = fm.alpha_beta(bench * 1.5, bench)
    assert alpha == pytest.approx(0.0, abs=1e-12) and beta == pytest.approx(1.5)
    assert fm.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)

    model = fm.run_model(_rows(), _config())
    assert set(model.analytics["Signal"]) == set(model.signals)
    assert len(model.analytics) == len(model.signals) * 6  # five buckets and their mean
    assert list(model.long_short.columns) == ["Signal", "Ann Return (Q1-Q5)", "Ann Vol", "Sharpe", "Hit Rate", "Months"]
    assert set(model.transitions) == {f"{s}_{h}m" for s in model.signals for h in (1, 3)}
    assert np.allclose(model.transitions["composite_1m"].sum(axis=1), 100.0)


def test_a_rank_that_orders_next_months_returns_has_an_ic_of_minus_one() -> None:
    rows = fm.attach_next_month_return(fm.prepare(_rows()))
    rows["perfect"] = -rows["next_month_return"]  # lower rank, higher return
    summary, monthly = fm.information_coefficients(rows, {"perfect": ("perfect", "unused")})
    assert np.allclose(monthly["perfect"], -1.0)
    assert summary.loc[0, "Hit Rate"] == 1.0 and summary.loc[0, "Months"] == rows["date"].nunique() - 1


def test_the_engine_earns_a_bucket_what_the_model_says_and_registers_it() -> None:
    model = fm.run_model(_rows(), _config())
    result = fm.basket_backtest(model, "composite", 1)
    report = model.returns_report["composite"][1].dropna()
    assert np.allclose(result.gross.reindex(report.index), report, atol=1e-15)
    measures, run_ids = fm.register_baskets(model, engine=None, family="test", holdout=False)
    assert set(run_ids) == set(model.signals) and all(v is None for v in run_ids.values())
    assert {"cagr", "sharpe", "active_return", "turnover"} <= set(measures.columns)

    config = model.config
    assert "factor_weights" not in fm.registered_settings(config, "value", 1)
    assert fm.registered_settings(config, "composite", 1)["regime_weights"] == {}
    assert fm.registered_settings(config, "composite_LE", 1)["regime_weights"] == {"LE": HY["LE"]}


def test_the_screen_and_the_audit() -> None:
    model = fm.run_model(_rows(), _config())
    table, columns = fm.screen(model)
    assert columns[0] == "bond_id" and columns[-1] == "date" and "pct_composite_LE" in columns
    assert table["pct_composite"].min() >= 0 and table["pct_composite"].max() == 100
    dates = fm.screen_dates(table["date"], after=pd.Timestamp("2024-06-30"), last=2)
    assert dates == list(pd.to_datetime(["2024-11-30", "2024-12-31"]))
    assert fm.screen_dates([], after=pd.Timestamp("2020-01-31"), chosen=["2024-03-31"]) == [pd.Timestamp("2024-03-31")]

    audit = fm.audit(model, "2024-06-28")  # not a month end: the nearest is taken
    assert audit.formed == pd.Timestamp("2024-06-30") and audit.earned == pd.Timestamp("2024-07-31")
    assert set(audit.outputs["formation_date"]) == {audit.formed} and len(audit.window) == 7
    assert (audit.inputs["oas_change_3m"] == audit.inputs["oas"] - audit.inputs["oas_3m_ago"]).dropna().all()


def test_a_config_names_only_factors_it_knows() -> None:
    with pytest.raises(ValueError, match="unknown factors"):
        fm.ModelConfig(factor_weights={"carry": 1.0})
    with pytest.raises(ValueError, match="unknown weighting"):
        fm.ModelConfig(weighting="by_magic")
    with pytest.raises(ValueError, match="does not list"):
        fm.ModelConfig(factor_weights={"value": 1.0}, regime_weights={"YP": {"momentum": 0.5}})
