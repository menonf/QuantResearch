"""A credit desk's factor model of a bond index: four factors, their composites, quintile baskets, month by month.

    rows = bond_rows(cache, "H0A0")                                  # data.index_data: one row per month end and bond
    config = ModelConfig(index="H0A0", regime_weights={"YP": {"value": 0.33, "momentum": 0.33, "low_risk": 0.33}})
    model = run_model(rows, config)
    model.analytics                                                  # every bucket of every signal against the index
    model.returns_report["composite"]                                # month earned x bucket
    metrics, run_ids = register_baskets(model, engine=engine, family="credit_factor_model", holdout=False)

The model of the desk's notebook (``FI_factor.ipynb``, which reads ICE's workbooks itself), written over the canonical
rows so that the two agree number for number. Its conventions are its own, and differ from :mod:`.factor_strategy`'s:

* **Bucket 1 is the best.** Each factor states whether a high raw value is good; its rank is its percentile within the
  month, lower always better, and its buckets run from 1, the most attractive, to ``n_buckets``.
* **Windows count a bond's rows.** Momentum compounds the bond's excess returns over its six rows before this one, and
  value's spread change is against its third row back. With every month end loaded a row is a month, except where a
  bond left the index and came back.
* **A missing score takes the month's median** before it is ranked, so once a factor scores any bond in a month, every
  bond has a bucket of it. In the composites a missing rank takes the month's median rank, else the overall one.
* **The composites** are weighted sums of the factors' ranks: ``composite`` by ``factor_weights``, and one per regime
  variant (``composite_YP``, ``composite_LE``) by fixed weights for the index's universe.
* **Bonds that leave are left out.** A bond in the file of *t* without a return in the file of *t+1* (it left the index
  at that rebalance) is in no basket, and not in the benchmark, that month.
* **No trading costs.** Baskets are equally weighted (or by index weight); the benchmark weights each bond by its
  index weight at *t*.

Steps of :func:`run_model`:

1. **Prepare** - ratings in capitals, each bond's years to maturity, rows sorted by bond and date.
2. **Score** - each factor's raw score, filled, ranked and bucketed within the month (:func:`score_factor`).
3. **Signals** - the composite and the regime composites (:func:`build_signals`).
4. **Next month** - each row stamped with the excess return its bond earned over the month that follows, read from the
   file of *t+1* (:func:`attach_next_month_return`): a basket formed on *t* from the file of *t* earns month *t+1*.
5. **Baskets** - every bucket's monthly return and the benchmark's, on the formation date (:func:`bucket_returns`).
6. **Measures** - each bucket against the benchmark, the best less the worst, the information coefficients and the
   transitions between buckets. The series are then relabelled onto the month each return was earned
   (:func:`to_realisation_stamp`); since this happens after every statistic is computed, it changes no number.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from fixed_income_research import ASSET_CLASS
from research_core.data.calendars import MONTHS
from research_core.engine.backtest import BacktestResult, run_backtest
from research_core.engine.finish import finish_run

#: ICE's notches on the investment-grade scale: 0.1 the safest (AAA) to 1 the riskiest (BBB3).
IG_RATING_RANK = {
    "AAA": 0.1, "AA1": 0.2, "AA2": 0.3, "AA3": 0.4, "A1": 0.5,
    "A2": 0.6, "A3": 0.7, "BBB1": 0.8, "BBB2": 0.9, "BBB3": 1.0,
}  # fmt: skip
#: ... and on the high-yield scale, BBB3 (the crossover) to C; D, in default, counts as C.
HY_RATING_RANK = {
    "BBB3": 0.0833, "BB1": 0.1667, "BB2": 0.25, "BB3": 0.3333, "B1": 0.4167, "B2": 0.5, "B3": 0.5833,
    "CCC1": 0.6667, "CCC2": 0.75, "CCC3": 0.8333, "CC": 0.9167, "C": 1.0, "D": 1.0,
}  # fmt: skip
#: The indices scored on the high-yield scale; every other index is scored on the investment-grade one.
HY_INDICES = frozenset({"H0A0", "HPID"})
#: Each notch's broad rating (D, in default, has none).
BROAD_RATING = (
    {"AAA": "AAA"}
    | {f"{band}{i}": band for band in ("AA", "A", "BBB", "BB", "B", "CCC") for i in "123"}
    | {"CC": "CC", "C": "C"}
)
#: The broad ratings, safest first.
RATING_ORDER = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC", "C")
#: How a basket's bonds share it.
WEIGHTINGS = ("equal", "mktcap")
#: The missing-value policies: none, the month's median, or the month's median and then the overall one.
FILLS = ("none", "group_median", "group_then_global")


def rating_rank_for(index: str) -> dict[str, float]:
    """The rating scale an index is scored on: high yield's notches for :data:`HY_INDICES`, else investment grade's."""
    return HY_RATING_RANK if index in HY_INDICES else IG_RATING_RANK


@dataclass(frozen=True)
class ModelConfig:
    """Every setting of a run of the model (registered with each of its baskets)."""

    index: str = "H0A0"
    start: str | None = None  # the first month end read (None: the first there is)
    end: str | None = None  # ... and the last
    factor_weights: Mapping[str, float] = field(
        default_factory=lambda: {"momentum": 0.25, "value": 0.25, "low_risk": 0.25, "size": 0.25}
    )
    # variant -> factor -> weight, the same in every month; each variant is the composite ``composite_<variant>``
    regime_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    n_buckets: int = 5
    weighting: str = "equal"
    long_bucket: int = 1
    short_bucket: int = 5
    momentum_months: int = 6
    oas_change_months: int = 3
    maturity_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"unknown weighting {self.weighting!r}; choose from {WEIGHTINGS}")
        unknown = set(self.factor_weights) - set(FACTORS)
        if unknown:
            raise ValueError(f"unknown factors {sorted(unknown)}; choose from {sorted(FACTORS)}")
        for variant, weights in self.regime_weights.items():
            unlisted = sorted(f for f, w in weights.items() if w and f not in self.factor_weights)
            if unlisted:
                raise ValueError(
                    f"the regime weights {variant!r} weight {unlisted}, which factor_weights does not list"
                )
        object.__setattr__(self, "factor_weights", dict(self.factor_weights))
        object.__setattr__(self, "regime_weights", {v: dict(w) for v, w in self.regime_weights.items()})

    @property
    def factors(self) -> list[str]:
        """The factors scored, in the order of ``factor_weights`` (a weight of 0 is scored but not in the composite)."""
        return list(self.factor_weights)


# ── Helpers ────────────────────────────────────────────────────────────────────────────────────────────────────────


def buckets(values: pd.Series, n: int, higher_is_better: bool) -> pd.Series:
    """``values`` split into ``n`` buckets of equal count, 1 the best; missing where the value is.

    A block of tied values (a median fill) can merge two edges and leave no bucket ``n``; the ties are then broken
    by row order, so every bucket is filled.
    """
    clean = values.dropna()
    if clean.empty or clean.nunique() < 2:
        return pd.Series(np.nan, index=values.index)
    ordered = -clean if higher_is_better else clean
    try:
        b = pd.qcut(ordered, n, labels=False, duplicates="drop") + 1
    except ValueError:
        return pd.Series(np.nan, index=values.index)
    if b.max() < n and len(clean) >= n:
        b = pd.qcut(ordered.rank(method="first"), n, labels=False) + 1
    return pd.Series(b, index=clean.index).reindex(values.index)


def pct_rank(df: pd.DataFrame, col: str, by: str, higher_is_better: bool) -> pd.Series:
    """``col``'s percentile rank within each ``by`` group, in (0, 1]: lower is better, whichever way it is measured."""
    return df.groupby(by)[col].rank(pct=True, ascending=not higher_is_better)


def fill_missing(df: pd.DataFrame, cols: Iterable[str], by: str, how: str) -> pd.DataFrame:
    """``df`` with the missing values of ``cols`` filled by the policy ``how`` (:data:`FILLS`); a copy."""
    if how not in FILLS:
        raise ValueError(f"unknown fill policy {how!r}; choose from {FILLS}")
    out = df.copy()
    if how == "none":
        return out
    for c in cols:
        out[c] = out[c].fillna(out.groupby(by)[c].transform("median"))
        if how == "group_then_global":
            out[c] = out[c].fillna(out[c].median())
    return out


def prepare(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model reads them: ratings in capitals, issuers as text, years to maturity; by bond and date."""
    df = rows.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["maturity_date"] = pd.to_datetime(df["maturity_date"], errors="coerce")
    df["rating"] = df["rating"].astype(str).str.strip().str.upper()
    df["issuer"] = df["issuer"].astype(str)
    df["maturity_years"] = (df["maturity_date"] - df["date"]).dt.days / 365.25
    return df.sort_values(["bond_id", "date"]).reset_index(drop=True)


# ── The four factors ───────────────────────────────────────────────────────────────────────────────────────────────


def oas_regression(month: pd.DataFrame, reg_cols: Sequence[str], dummy_cols: Sequence[str]) -> pd.Series | None:
    """For one month's bonds: how far each spread is above the fitted one, in percent of the fitted spread.

    Least squares of ``oas`` on a constant, ``reg_cols`` and a dummy per value of each of ``dummy_cols`` (a bond
    without a value has none of its dummies). A bond missing a number is left out of the fit and has no score; a month
    with no more bonds than regressors has none (``None``). Positive is cheap: wider than bonds like it.
    """
    parts = [month[list(reg_cols)]] + [pd.get_dummies(month[c], prefix=c) for c in dummy_cols]
    x = pd.concat(parts, axis=1).astype(float)
    x.insert(0, "const", 1.0)
    y = month["oas"].astype(float)
    ok = np.isfinite(x.to_numpy()).all(axis=1) & np.isfinite(y.to_numpy())
    x, y = x.loc[ok], y.loc[ok]
    if len(x) <= x.shape[1]:
        return None
    xv = x.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(xv, y.to_numpy(dtype=float), rcond=None)
    fitted = pd.Series(xv @ beta, index=x.index)
    return ((y - fitted) / fitted) * 100


def factor_value(df: pd.DataFrame, oas_change_months: int = 3) -> pd.Series:
    """Per row: the bond's spread against the month's fit on maturity, spread change, rating and industry (cheap high).

    The industry is the bond's own (ICE's level 3, ``sector_l3``); the spread change is against the bond's row
    ``oas_change_months`` back. The fit is one month at a time, so a month's score reads nothing of a later file.
    """
    d = df.sort_values(["bond_id", "date"]).copy()
    d["_oas_chg"] = d.groupby("bond_id")["oas"].diff(oas_change_months)
    dummies = [c for c in ("rating", "sector_l3") if c in d.columns]
    pieces = []
    for _, month in d.groupby("date"):
        result = oas_regression(month, ["maturity_years", "_oas_chg"], dummies)
        if result is not None:
            pieces.append(result)
    if not pieces:
        return pd.Series(np.nan, index=df.index)
    value: pd.Series = pd.concat(pieces).reindex(df.index)
    return value


def factor_momentum(df: pd.DataFrame, window: int = 6) -> pd.Series:
    """Per row: the bond's excess return compounded over its ``window`` rows before this one (strong high).

    The month just ended is left out, so a month's return never enters its own signal. A window missing a return
    has no momentum. The growth is multiplied oldest first.
    """
    d = df.sort_values(["bond_id", "date"])
    by_bond = d.groupby("bond_id")["excess_return"]
    growth = 1 + by_bond.shift(window)
    for k in range(window - 1, 0, -1):
        growth = growth * (1 + by_bond.shift(k))
    return (growth - 1).reindex(df.index)


def factor_size(df: pd.DataFrame) -> pd.Series:
    """Per row: the index weight of the bond's issuer that month, all its bonds together (small is preferred)."""
    weight = pd.to_numeric(df["mkt_weight"], errors="coerce")
    return df.assign(_w=weight).groupby(["date", "issuer"], dropna=False)["_w"].transform("sum")


def factor_low_risk(df: pd.DataFrame, index: str, maturity_weight: float = 0.5) -> pd.Series:
    """Per row, 0 safe to 1 risky: the maturity's percentile in the month blended with the rating's place on its scale.

    ``maturity_weight`` of the blend is the maturity, the rest the rating (:func:`rating_rank_for` the index); a bond
    missing either part takes the month's median of it. Already a rank, lower better.
    """
    mat_rank = pct_rank(df, "maturity_years", "date", higher_is_better=False)
    rat_rank = df["rating"].map(rating_rank_for(index))
    blend = fill_missing(
        pd.DataFrame({"m": mat_rank, "r": rat_rank, "date": df["date"]}), ["m", "r"], "date", "group_median"
    )
    return maturity_weight * blend["m"] + (1 - maturity_weight) * blend["r"]


@dataclass(frozen=True)
class Factor:
    """A factor: its raw score per row, which way is good, its missing-value policy, whether it is a rank already."""

    func: Callable[[pd.DataFrame, ModelConfig], pd.Series]
    higher_is_better: bool
    fill: str
    is_rank: bool
    label: str


#: The factors a config can weight. A new one is a function and an entry here; nothing else changes.
FACTORS: dict[str, Factor] = {
    "value": Factor(
        lambda df, c: factor_value(df, c.oas_change_months), True, "group_median", False, "Value (cheap vs fitted OAS)"
    ),
    "momentum": Factor(
        lambda df, c: factor_momentum(df, c.momentum_months), True, "group_median", False, "6m momentum (lagged)"
    ),
    "size": Factor(lambda df, c: factor_size(df), False, "group_median", False, "Issuer index weight"),
    "low_risk": Factor(
        lambda df, c: factor_low_risk(df, c.index, c.maturity_weight), False, "group_median", True,
        "Maturity + rating blend",
    ),
}  # fmt: skip


def score_factor(df: pd.DataFrame, name: str, config: ModelConfig) -> pd.DataFrame:
    """``df`` with ``<name>`` (the raw score, filled), ``<name>_rank`` (lower better), ``<name>_quintile`` (1 best)."""
    spec = FACTORS[name]
    out = df.copy()
    out[name] = spec.func(out, config)
    out = fill_missing(out, [name], "date", spec.fill)
    if spec.is_rank:
        out[f"{name}_rank"] = out[name]
        higher = False
    else:
        out[f"{name}_rank"] = pct_rank(out, name, "date", spec.higher_is_better)
        higher = spec.higher_is_better
    out[f"{name}_quintile"] = out.groupby("date")[name].transform(lambda s: buckets(s, config.n_buckets, higher))
    return out


def coverage(panel: pd.DataFrame, factors: Iterable[str]) -> pd.DataFrame:
    """Per factor: rows scored, rows bucketed, rows missing, and the first month end it scores."""
    rows = {}
    for name in factors:
        v, q = panel[name], panel[f"{name}_quintile"]
        rows[name] = {
            "scored": int(v.notna().sum()),
            "bucketed": int(q.notna().sum()),
            "missing": int(v.isna().sum()),
            "first_valid": panel.loc[v.notna(), "date"].min(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def build_signals(panel: pd.DataFrame, config: ModelConfig) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """``(panel, {signal: (rank column, bucket column)})``: the factors, the composite and the regime composites.

    The composite is the ``factor_weights``-weighted sum of the factors' ranks; each regime variant's is the sum by its
    own weights. Lower is better in both. The weighted ranks are filled first (the month's median, else the overall
    one), so a bond missing a factor is still ranked by the rest. The panel returned carries those filled ranks.
    """
    weighted = [f for f, w in config.factor_weights.items() if w]
    out = fill_missing(panel, [f"{f}_rank" for f in weighted], "date", "group_then_global")

    def weighted_sum(weights: Mapping[str, float], names: Iterable[str]) -> pd.Series | None:
        total: pd.Series | None = None
        for f in names:
            part = weights[f] * out[f"{f}_rank"]
            total = part if total is None else total + part
        return total

    def bucket_by(rank: str) -> pd.Series:
        return out.groupby("date")[rank].transform(lambda s: buckets(s, config.n_buckets, higher_is_better=False))

    signals = {f: (f"{f}_rank", f"{f}_quintile") for f in config.factors}
    out["composite_rank"] = weighted_sum(config.factor_weights, weighted)
    out["composite_quintile"] = bucket_by("composite_rank")
    signals["composite"] = ("composite_rank", "composite_quintile")
    for variant, weights in config.regime_weights.items():
        total = weighted_sum(weights, [f for f in config.factors if f in weights])
        if total is None:
            continue
        rank, bucket = f"composite_{variant}_rank", f"composite_{variant}_quintile"
        out[rank] = total
        out[bucket] = bucket_by(rank)
        signals[f"composite_{variant}"] = (rank, bucket)
    return out, signals


# ── Backtest ───────────────────────────────────────────────────────────────────────────────────────────────────────


def attach_next_month_return(df: pd.DataFrame) -> pd.DataFrame:
    """Each row with ``next_month_return``: the excess return its bond earned over the following month.

    Read from the file of the next month end; missing for a bond not in it (it left the index) or without a return.
    """
    d = df.copy()
    d["_ym"] = d["date"].dt.to_period("M")
    nxt = d[["bond_id", "_ym", "excess_return"]].rename(columns={"_ym": "_prev", "excess_return": "next_month_return"})
    nxt["_prev"] = nxt["_prev"] - 1  # the month before: the row it pays
    return d.merge(nxt, left_on=["bond_id", "_ym"], right_on=["bond_id", "_prev"], how="left")


def _weighted_mean(d: pd.DataFrame, by: list[str]) -> pd.Series:
    """Per group of ``by``: the ``mkt_weight``-weighted mean of ``next_month_return`` (missing where they sum to 0)."""
    w = pd.to_numeric(d["mkt_weight"], errors="coerce").fillna(0)
    sums = d.assign(_rw=d["next_month_return"] * w, _w=w).groupby(by)[["_rw", "_w"]].sum()
    return (sums["_rw"] / sums["_w"]).where(sums["_w"] != 0)


def benchmark_series(df_next: pd.DataFrame) -> pd.Series:
    """The index's return over each month that follows a month end, by the index weights of that month end.

    Weights fixed before the month begins, on the same bonds the baskets can hold (those with a next-month return):
    the month end's weights already reflect the month just ended, and would flatter the index.
    """
    return _weighted_mean(df_next[df_next["next_month_return"].notna()], ["date"]).rename("benchmark")


def bucket_returns(df_next: pd.DataFrame, quintile_col: str, weighting: str) -> pd.DataFrame:
    """Formation date x bucket: each bucket's return over the month that follows, and their mean (``Combined``)."""
    d = df_next.dropna(subset=[quintile_col, "next_month_return"])
    if weighting == "mktcap":
        avg = _weighted_mean(d, ["date", quintile_col]).rename("_r").reset_index()
    elif weighting == "equal":
        avg = d.groupby(["date", quintile_col])["next_month_return"].mean().rename("_r").reset_index()
    else:
        raise ValueError(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")
    pivot = avg.pivot(index="date", columns=quintile_col, values="_r")  # noqa: PD010 - one row per date and bucket
    pivot["Combined"] = pivot.mean(axis=1)
    return pivot


def ann_return(r: pd.Series, ppy: int = MONTHS) -> float:
    """The growth a year of a series of returns, ``ppy`` of them a year."""
    r = r.dropna()
    if not len(r):
        return float("nan")
    growth = float(np.prod(1.0 + r.to_numpy(dtype=float)))
    return float(growth ** (ppy / len(r)) - 1)


def ann_vol(r: pd.Series, ppy: int = MONTHS) -> float:
    """The volatility a year."""
    return float(r.std() * np.sqrt(ppy))


def max_drawdown(r: pd.Series) -> float:
    """The worst fall from a peak of the compounded returns."""
    cum = (1 + r.dropna()).cumprod()
    return float(((cum - cum.cummax()) / cum.cummax()).min()) if len(cum) else float("nan")


def alpha_beta(port: pd.Series, bench: pd.Series, ppy: int = MONTHS) -> tuple[float, float]:
    """``(alpha a year, beta)`` of ``port`` regressed on ``bench``: the intercept compounded a year, and the slope."""
    d = pd.DataFrame({"p": port, "b": bench}).dropna()
    if len(d) < 3:
        return float("nan"), float("nan")
    x = np.column_stack([np.ones(len(d)), d["b"].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, d["p"].to_numpy(dtype=float), rcond=None)
    return float((1 + beta[0]) ** ppy - 1), float(beta[1])


def capture(port: pd.Series, bench: pd.Series, upside: bool = True) -> float:
    """The basket's growth a year in the benchmark's rising (falling) months over the benchmark's in them."""
    mask = bench > 0 if upside else bench < 0
    if mask.sum() < 2:
        return float("nan")
    b = ann_return(bench[mask])
    return ann_return(port[mask]) / b if b else float("nan")


def turnover(df: pd.DataFrame, quintile_col: str) -> float:
    """The share of a bond's rows whose bucket differs from its row before (a bond leaving a bucket counts)."""
    d = df.sort_values(["bond_id", "date"])
    prev = d.groupby("bond_id")[quintile_col].shift(1)
    valid = prev.notna()
    return float((d[quintile_col] != prev)[valid].mean()) if valid.any() else float("nan")


def performance_tables(
    panel: pd.DataFrame,
    signals: Mapping[str, tuple[str, str]],
    returns_by_signal: Mapping[str, pd.DataFrame],
    benchmark: pd.Series,
    *,
    long_bucket: int = 1,
    short_bucket: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(analytics, long_short)``: every bucket against the benchmark, and each signal's best bucket less its worst.

    The active return is the growth a year of the monthly difference from the benchmark; the long/short spread is
    benchmark-neutral, the cleanest read on whether the signal ranks the bonds the right way.
    """
    rows = []
    for name, pivot in returns_by_signal.items():
        to = turnover(panel, signals[name][1])
        for bucket in pivot.columns:
            port = pivot[bucket].dropna()
            common = port.index.intersection(benchmark.index)
            if len(common) < 3:
                continue
            p, b = port.loc[common], benchmark.loc[common]
            a, beta = alpha_beta(p, b)
            rows.append(
                {
                    "Signal": name,
                    "Bucket": bucket,
                    "Ann Return": ann_return(p),
                    "Ann Vol": ann_vol(p),
                    "Ann Active Return": ann_return(p - b),
                    "Tracking Error": ann_vol(p - b),
                    "Sharpe": ann_return(p) / ann_vol(p) if ann_vol(p) else float("nan"),
                    "Max Drawdown": max_drawdown(p),
                    "Alpha (ann)": a,
                    "Beta": beta,
                    "Up Capture": capture(p, b, True),
                    "Down Capture": capture(p, b, False),
                    "Corr vs BM": float(p.corr(b)),
                    "Turnover": to,
                }
            )
    ls_rows = []
    for name, pivot in returns_by_signal.items():
        if long_bucket in pivot.columns and short_bucket in pivot.columns:
            spread = (pivot[long_bucket] - pivot[short_bucket]).dropna()
            if len(spread) > 2:
                ls_rows.append(
                    {
                        "Signal": name,
                        f"Ann Return (Q{long_bucket}-Q{short_bucket})": ann_return(spread),
                        "Ann Vol": ann_vol(spread),
                        "Sharpe": ann_return(spread) / ann_vol(spread) if ann_vol(spread) else float("nan"),
                        "Hit Rate": float((spread > 0).mean()),
                        "Months": len(spread),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(ls_rows)


def to_realisation_stamp[T: (pd.Series, pd.DataFrame)](obj: T) -> T:
    """A formation-dated series or frame relabelled onto the month its return was earned: the next month's end.

    By month period, so a month end moves to the next one whatever its day (29 February included).
    """
    out = obj.copy()
    out.index = pd.DatetimeIndex(out.index).to_period("M").shift(1).to_timestamp(how="end").normalize()
    if not out.index.is_unique:
        raise ValueError("relabelling produced duplicate dates")
    return out


# ── Diagnostics ────────────────────────────────────────────────────────────────────────────────────────────────────


def information_coefficients(
    panel_next: pd.DataFrame, signals: Mapping[str, tuple[str, str]]
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """``(summary, {signal: monthly IC})``: each month's correlation of a signal's rank with the next month's return.

    Ranks are lower-is-better, so a working signal has a **negative** IC (the hit rate counts the negative months). A
    month whose rank is one value (a factor without history yet, filled) carries no information and is left out.
    """
    rows, monthly_ics = [], {}
    for name, (rank_col, _) in signals.items():
        d = panel_next.dropna(subset=[rank_col, "next_month_return"])
        ic = {
            date: float(g[rank_col].corr(g["next_month_return"]))
            for date, g in d.groupby("date")
            if len(g) > 2 and (g[rank_col] != g[rank_col].iloc[0]).any()
        }
        monthly = pd.Series(ic, dtype=float).rename_axis("date").dropna()
        if monthly.empty:
            continue
        monthly_ics[name] = monthly
        mean, sd, n = float(monthly.mean()), float(monthly.std()), len(monthly)
        rows.append(
            {
                "Signal": name,
                "Mean IC": mean,
                "Std IC": sd,
                "Months": n,
                "T-Stat": mean / (sd / np.sqrt(n)) if sd else float("nan"),
                "Hit Rate": float((monthly < 0).mean()),
            }
        )
    return pd.DataFrame(rows), monthly_ics


def transition_matrix(df: pd.DataFrame, quintile_col: str, horizon: int = 1) -> pd.DataFrame:
    """From each bucket, the percentage of bonds in each bucket ``horizon`` of the bond's rows later."""
    d = df.sort_values(["bond_id", "date"]).copy()
    d["_next"] = d.groupby("bond_id")[quintile_col].shift(-horizon)
    m = pd.crosstab(d[quintile_col], d["_next"], normalize="index") * 100
    m.index.name, m.columns.name = "From bucket", f"To bucket (+{horizon}m)"
    return m


def point_in_time_check(
    panel: pd.DataFrame, dates: Iterable[pd.Timestamp], config: ModelConfig, factors: Sequence[str] = ("value",)
) -> pd.DataFrame:
    """Per formation date: each factor's largest change there when every later month is deleted (0: no look-ahead)."""
    full = {f: FACTORS[f].func(panel, config) for f in factors}
    rows = {}
    for d in dates:
        past = panel[panel["date"] <= d]
        on = panel.index[panel["date"] == d]
        row: dict[str, float] = {"bonds": float(len(on))}
        for f in factors:
            diff = (full[f].reindex(on) - FACTORS[f].func(past, config).reindex(on)).abs()
            row[f] = float(diff.max()) if diff.notna().any() else 0.0
        rows[pd.Timestamp(d)] = row
    return pd.DataFrame.from_dict(rows, orient="index").astype({"bonds": int}).rename_axis("formation month")


def timing_check(panel: pd.DataFrame, panel_next: pd.DataFrame, formed: pd.Timestamp) -> dict[str, Any]:
    """How a month's ``next_month_return`` compares with the next file's ``excess_return`` for the same bonds."""
    dates = pd.DatetimeIndex(panel["date"].drop_duplicates()).sort_values()
    earned = dates[dates > formed][0]
    sig = panel_next.loc[panel_next["date"] == formed, ["bond_id", "next_month_return"]]
    nxt = panel.loc[panel["date"] == earned, ["bond_id", "excess_return"]]
    both = sig.merge(nxt, on="bond_id").dropna()
    agree = float(np.isclose(both["next_month_return"], both["excess_return"]).mean()) if len(both) else float("nan")
    return {"formed": formed, "earned": earned, "bonds": len(both), "agree": agree}


def active_exposure(df: pd.DataFrame, category_col: str, quintile_col: str) -> pd.DataFrame:
    """(Date, bucket) x category: the bucket's share of bonds in the category less the whole month's, in percent."""
    d = df.dropna(subset=[category_col, quintile_col]).copy()
    d[quintile_col] = pd.to_numeric(d[quintile_col], errors="coerce")
    d = d.dropna(subset=[quintile_col])
    d[quintile_col] = d[quintile_col].astype(int)
    wide = d.pivot_table(index=["date", quintile_col], columns=category_col, aggfunc="size", fill_value=0)
    totals = wide.sum(axis=1)
    share = wide.div(totals.where(totals > 0), axis=0) * 100
    universe = wide.groupby(level=0).sum()
    universe_share = universe.div(universe.sum(axis=1).where(universe.sum(axis=1) > 0), axis=0) * 100
    return share.subtract(universe_share.reindex(share.index, level=0), fill_value=0).sort_index()


# ── The run ────────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelRun:
    """A finished run: the scored panel, its signals, every bucket's returns and every measure of them."""

    config: ModelConfig
    panel: pd.DataFrame  # one row per month end and bond: inputs, scores, ranks and buckets
    signals: dict[str, tuple[str, str]]  # signal -> (rank column, bucket column)
    panel_next: pd.DataFrame  # the panel with each row's next-month return
    benchmark: pd.Series  # formation date -> the index's return over the month that follows
    returns_by_signal: dict[str, pd.DataFrame]  # signal -> formation date x bucket
    analytics: pd.DataFrame
    long_short: pd.DataFrame
    returns_report: dict[str, pd.DataFrame]  # the same, on the month earned
    benchmark_report: pd.Series
    ic_summary: pd.DataFrame
    ic_monthly: dict[str, pd.Series]
    transitions: dict[str, pd.DataFrame]  # "<signal>_<h>m" -> bucket transitions over h rows


def score(rows: pd.DataFrame, config: ModelConfig) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """Steps 1-3: the prepared rows with every factor scored and every signal built."""
    panel = prepare(rows)
    for name in config.factors:
        panel = score_factor(panel, name, config)
    return build_signals(panel, config)


def run_model(rows: pd.DataFrame, config: ModelConfig) -> ModelRun:
    """Run the steps of the module docstring on ``rows`` (:func:`~fixed_income_research.data.index_data.bond_rows`)."""
    panel, signals = score(rows, config)
    return measure(panel, signals, config)


def measure(panel: pd.DataFrame, signals: dict[str, tuple[str, str]], config: ModelConfig) -> ModelRun:
    """Steps 4-6 on a scored panel (:func:`score`, or its steps one at a time): the baskets and every measure."""
    panel_next = attach_next_month_return(panel)
    benchmark = benchmark_series(panel_next)
    returns_by_signal = {
        name: bucket_returns(panel_next, bucket, config.weighting) for name, (_, bucket) in signals.items()
    }
    analytics, long_short = performance_tables(
        panel,
        signals,
        returns_by_signal,
        benchmark,
        long_bucket=config.long_bucket,
        short_bucket=config.short_bucket,
    )
    ic_summary, ic_monthly = information_coefficients(panel_next, signals)
    transitions = {
        f"{name}_{h}m": transition_matrix(panel, bucket, h) for name, (_, bucket) in signals.items() for h in (1, 3)
    }
    return ModelRun(
        config=config,
        panel=panel,
        signals=signals,
        panel_next=panel_next,
        benchmark=benchmark,
        returns_by_signal=returns_by_signal,
        analytics=analytics,
        long_short=long_short,
        returns_report={k: to_realisation_stamp(v) for k, v in returns_by_signal.items()},
        benchmark_report=to_realisation_stamp(benchmark),
        ic_summary=ic_summary,
        ic_monthly=ic_monthly,
        transitions=transitions,
    )


# ── Registration ───────────────────────────────────────────────────────────────────────────────────────────────────


def basket_backtest(model: ModelRun, signal: str, bucket: int) -> BacktestResult:
    """One bucket of a signal as a book through the platform's engine, at no cost: monthly, realisation-dated.

    The book of a formation date holds the bucket's bonds that have a next-month return, equally (or by index weight):
    its return in the engine is the bucket's of :func:`bucket_returns`, and the engine adds its turnover.
    """
    quintile = model.signals[signal][1]
    d = model.panel_next.dropna(subset=[quintile, "next_month_return"])
    d = d[d[quintile] == bucket]
    if model.config.weighting == "mktcap":
        w = pd.to_numeric(d["mkt_weight"], errors="coerce").fillna(0)
    else:
        w = pd.Series(1.0, index=d.index)
    # one row per month end and bond: pivot, which refuses a duplicate, where pivot_table would average it
    book = pd.DataFrame({"date": d["date"], "bond": d["bond_id"], "w": w}).pivot(  # noqa: PD010
        index="date", columns="bond", values="w"
    )
    book = book.div(book.sum(axis=1), axis=0).fillna(0.0)
    returns = model.panel.pivot(index="date", columns="bond_id", values="excess_return")  # noqa: PD010
    return run_backtest(book, returns, cost_bps=0.0, periods_per_year=MONTHS)


def registered_settings(config: ModelConfig, signal: str, bucket: int) -> dict[str, Any]:
    """What the registry stores of one basket: the config, the signal and bucket, and the weights that shape it.

    A single factor's buckets depend on no weight, the composite's on ``factor_weights``, a regime composite's on its
    own variant's weights too: changing a weight it does not use is no new trial of it.
    """
    settings = asdict(config) | {"signal": signal, "bucket": bucket}
    variant = signal.removeprefix("composite_") if signal.startswith("composite_") else None
    settings["regime_weights"] = {variant: config.regime_weights[variant]} if variant else {}
    if signal in config.factor_weights:
        del settings["factor_weights"]
    return settings


def register_baskets(
    model: ModelRun,
    *,
    engine: Engine | None,
    family: str,
    holdout: bool,
) -> tuple[pd.DataFrame, dict[str, int | None]]:
    """Each signal's best bucket - the long-only basket one could hold - measured and registered against the index.

    ``(registered measures per signal, {signal: run_id})``; the run ids are ``None`` without an ``engine``.
    ``holdout`` says whether the run's months reach into the hold-out (``research_core.engine.registry.fence``).
    """
    bucket = model.config.long_bucket
    metrics, run_ids = {}, {}
    for signal in model.signals:
        result = basket_backtest(model, signal, bucket)
        metrics[signal], run_ids[signal] = finish_run(
            result,
            model.benchmark_report,
            registered_settings(model.config, signal, bucket),
            asset_class=ASSET_CLASS,
            family=family,
            engine=engine,
            holdout=holdout,
            periods_per_year=MONTHS,
        )
    return pd.DataFrame(metrics).T, run_ids


# ── What a portfolio manager reads ─────────────────────────────────────────────────────────────────────────────────


def screen(model: ModelRun) -> tuple[pd.DataFrame, list[str]]:
    """``(screen, columns)``: every row with each signal's percentile in its month, and a monthly screen's columns.

    The percentiles run from 0, the most attractive, to 100; the columns are who the bond is, the percentiles, the
    ranks and buckets, and its numbers.
    """
    out = model.panel.copy()
    pct_cols = []
    for name, (rank_col, _) in model.signals.items():
        col = f"pct_{name}"
        out[col] = (out.groupby("date")[rank_col].rank(pct=True) * 100).round(0).astype("Int64")
        pct_cols.append(col)
    ids = [
        "bond_id", "cusip", "description", "issuer", "rating", "maturity_date", "currency",
        "sector_l1", "sector_l2", "sector_l3", "sector_l4",
    ]  # fmt: skip
    composites = ["composite_rank", "composite_quintile", "composite_YP_rank", "composite_YP_quintile"]
    factors = [c for f in model.config.factors for c in (f"{f}_rank", f"{f}_quintile")]
    market = [
        "price", "oas", "ytw", "ytm", "mkt_weight", "excess_return", "maturity_years",
        "mod_dur_worst", "eff_dur", "eff_convexity",
    ]  # fmt: skip
    columns = [c for c in ids if c in out.columns] + pct_cols
    columns += [c for c in composites + factors + market if c in out.columns] + ["date"]
    return out, columns


def screen_dates(
    dates: Iterable[pd.Timestamp],
    *,
    after: pd.Timestamp,
    chosen: Iterable[str | pd.Timestamp] | None = None,
    last: int | None = None,
) -> list[pd.Timestamp]:
    """The month ends a screen workbook holds: ``chosen`` ones, else every one after ``after``; the ``last`` of them."""
    if chosen is not None:
        out = sorted(pd.Timestamp(d) for d in chosen)
    else:
        out = sorted(pd.Timestamp(d) for d in set(dates) if pd.Timestamp(d) > after)
    return out[-last:] if last else out


@dataclass(frozen=True)
class Audit:
    """One formation month made checkable by hand: what its signals read, and the next month's return they earn."""

    formed: pd.Timestamp
    earned: pd.Timestamp | None
    inputs: pd.DataFrame  # the formation month's bonds: the inputs of value and momentum, their scores and buckets
    outputs: pd.DataFrame  # the same bonds' next-month return, beside their value and momentum buckets
    data: pd.DataFrame  # the trailing months those inputs are drawn from
    window: pd.DatetimeIndex


def audit(model: ModelRun, date: str | pd.Timestamp, lookback: int = 6) -> Audit:
    """The audit of the month end nearest ``date``: its inputs, outputs and the ``lookback`` months before it.

    Value reads the month's spreads and those ``oas_change_months`` rows back; momentum the excess returns of the
    ``momentum_months`` rows back. The next month only supplies the return the signals earn.
    """
    panel, panel_next = model.panel, model.panel_next
    available = pd.DatetimeIndex(panel["date"].drop_duplicates()).sort_values()
    formed = pd.Timestamp(date)
    if formed not in available:
        formed = available[int(np.abs((available - formed).days).argmin())]
    later = available[available > formed]
    earned = later[0] if len(later) else None

    k = model.config.oas_change_months
    d = panel.sort_values(["bond_id", "date"]).copy()
    d[f"oas_{k}m_ago"] = d.groupby("bond_id")["oas"].shift(k)
    d[f"oas_change_{k}m"] = d["oas"] - d[f"oas_{k}m_ago"]
    wanted = [
        "date", "bond_id", "cusip", "description", "issuer", "rating", "sector_l3", "maturity_date", "maturity_years",
        "oas", f"oas_{k}m_ago", f"oas_change_{k}m", "value", "value_rank", "value_quintile",
        "excess_return", "momentum", "momentum_rank", "momentum_quintile",
    ]  # fmt: skip
    cols = [c for c in wanted if c in d.columns]
    by = "value_rank" if "value_rank" in cols else "bond_id"
    inputs = d.loc[d["date"] == formed, cols].sort_values(by).reset_index(drop=True)
    window = available[available <= formed][-(lookback + 1) :]
    data = d.loc[d["date"].isin(window), cols].sort_values(["date", by]).reset_index(drop=True)

    out_cols = [
        c
        for c in ("bond_id", "issuer", "rating", "value_quintile", "momentum_quintile", "next_month_return")
        if c in panel_next.columns
    ]
    outputs = panel_next.loc[panel_next["date"] == formed, out_cols].copy()
    outputs.insert(0, "formation_date", formed)
    outputs.insert(1, "realisation_date", earned)
    order = [c for c in ("value_quintile", "momentum_quintile", "bond_id") if c in outputs.columns]
    outputs = outputs.sort_values(order).reset_index(drop=True)
    return Audit(formed, earned, inputs, outputs, data, window)
