"""The study the machine-learning notebooks (folder 5) share: one universe, one window, one set of folds.

    study = load_study(ResearchCache())
    x, y, folds = study.x, study.y, study.folds             # features and target, walk-forward 2015-2024
    ridge = study.linear_runs()["ridge"]                    # each fitted once, then read back from the artifact store
    grid_run = study.boosted_grid()                         # and notebook 5.4's boosted trees
    study.cached("deep", "mlp-ensemble", MLP, build)        # any other result, kept for this data version

Notebook 5.2 builds the features; every later one starts from them, so what they all depend on is defined here once.
The settings are part of each stored result's key: changing one means every result is computed again, and no notebook
can read a result made with other settings. The window ends before the hold-out (2025 on).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import pandas as pd

from equity_research.data import artifacts as store
from equity_research.data.cache import ResearchCache
from equity_research.data.universe import UniverseData, load_universe_data
from equity_research.ml import boosting as gb
from equity_research.ml import linear as ln
from equity_research.ml.features import unstack
from research_core.analytics.signals import labels as lb
from research_core.analytics.signals import validation as va

UNIVERSE, START, END = "SP1500", "2005-01-01", "2024-12-31"  # END: the last day before the hold-out
FIRST_TEST, LAST_TEST, TRAIN_YEARS = 2015, 2024, 10
OPTUNA_TRIALS = 40
FDR = 0.10  # Benjamini-Hochberg false-discovery rate of every triage

#: What names the features in the artifact store; a new ``version`` when what 5.2 builds changes.
FEATURES: dict[str, Any] = {"universe": UNIVERSE, "start": START, "end": END, "dates": "month ends", "version": 1}
#: What names a model's walk-forward run.
STUDY: dict[str, Any] = FEATURES | {
    "target": "trimmed excess, 1 %",
    "train_years": TRAIN_YEARS,
    "first_test": FIRST_TEST,
    "flat": "ic 0",
}
#: What names 5.5's portfolios, which 5.6 and 5.11 read back.
PORTFOLIOS: dict[str, Any] = STUDY | {"strategies": "P4 v1"}
#: The registry's description of what every model of the study was given.
INPUTS = {
    "inputs": "5.2 company features, centred percentiles",
    "target": "trimmed excess next month",
    "folds": f"walk-forward {FIRST_TEST}-{LAST_TEST}, {TRAIN_YEARS} years, purged",
}


@dataclass(frozen=True)
class Study:
    """The study's data and everything derived from it, each built when first asked for."""

    data: UniverseData
    snapshot: str | None  # the data version results are kept under

    def cached(
        self, kind: str, name: str, config: Mapping[str, Any], build: Callable[[], pd.DataFrame]
    ) -> pd.DataFrame:
        """A result kept in the artifact store for this data version, built the first time."""
        return store.cached(kind, name, config, build, snapshot=self.snapshot)

    def load(self, kind: str, name: str, config: Mapping[str, Any], *, made_by: str) -> pd.DataFrame:
        """A result an earlier notebook kept; refused when it has not run on this data version."""
        found = store.load(kind, name, config, snapshot=self.snapshot)
        if found is None:
            raise LookupError(f"run notebook {made_by} first: it builds {kind}/{name} for this data version")
        return found

    def save(self, frame: pd.DataFrame, kind: str, name: str, config: Mapping[str, Any]) -> None:
        """Keeps ``frame`` for the later notebooks."""
        store.save(frame, kind, name, config, snapshot=self.snapshot)

    @property
    def dates(self) -> pd.DatetimeIndex:
        """The month ends decisions are made on."""
        return self.data.rebalances

    @property
    def test_dates(self) -> pd.DatetimeIndex:
        """The month ends of the test years: what every model is judged on."""
        return self.dates[(self.dates.year >= FIRST_TEST) & (self.dates.year <= LAST_TEST)]

    @cached_property
    def monthly(self) -> pd.DataFrame:
        """``date x listing_id``: each member's return from this month end to the next."""
        config = {"universe": UNIVERSE, "start": START, "end": END, "dates": "rebalances"}
        return self.cached("labels", "fwd_ret_month", config, lambda: lb.period_returns(self.data.returns, self.dates))

    @cached_property
    def features(self) -> pd.DataFrame:
        """``(date, listing_id) x feature``: notebook 5.2's company features."""
        return self.load("features", "company_month_end", FEATURES, made_by="5.2")

    @cached_property
    def panels(self) -> dict[str, pd.DataFrame]:
        """``feature -> date x listing_id``."""
        return unstack(self.features)

    @cached_property
    def x(self) -> pd.DataFrame:
        """The models' inputs: each feature's percentile among the month's members, centred on zero."""
        return ln.centred_ranks(self.features)

    @cached_property
    def y(self) -> pd.DataFrame:
        """The models' target: next month's return less the members' average, the extreme 1 % trimmed."""
        return lb.trimmed_excess(self.monthly, self.data.members)

    @cached_property
    def ends(self) -> pd.Series:
        """The day each month end's label is known."""
        return va.next_date_ends(self.dates)

    @cached_property
    def folds(self) -> list[va.Fold]:
        """Walk-forward: each test year after ten years of training, purged where the labels overlap."""
        return va.walk_forward(
            self.dates, self.ends, train_years=TRAIN_YEARS, first_test=FIRST_TEST, last_test=LAST_TEST
        )

    @cached_property
    def composite(self) -> pd.DataFrame:
        """The yardstick with no fitting at all: net issuance and return on capital, equally weighted (5.3)."""
        parts = {"issuance": -self.panels["share_change"], "ROCE": self.panels["ROCE"]}
        return ln.composite(parts, self.data.members)

    def linear_runs(self) -> dict[str, ln.WalkForward]:
        """Notebook 5.3's four linear models, walk-forward."""
        return {
            name: ln.stored_walk_forward(
                self.x, self.y, self.folds, self.ends, model, name=name, config=STUDY, snapshot=self.snapshot
            )
            for name, model in ln.MODELS.items()
        }

    def boosted_grid(self) -> gb.BoostRun:
        """Notebook 5.4's boosted trees with the settings each fold chose from the grid."""
        return self._boosted(gb.grid(), "grid")

    def optuna_search(self) -> tuple[str, pd.DataFrame, gb.BoostConfig]:
        """The loss the grid liked best on the first fold, Optuna's trials of it there, and the best one's settings."""
        tuning = self.boosted_grid().tuning
        loss = gb.grid()[str(tuning.loc[min(tuning.index)].idxmax())].loss
        trials, best = gb.stored_search(
            self.x,
            self.y,
            self.folds[0].train,
            self.ends,
            loss=loss,
            n_trials=OPTUNA_TRIALS,
            config=STUDY,
            snapshot=self.snapshot,
        )
        return loss, trials, best

    def boosted_optuna(self) -> gb.BoostRun:
        """Notebook 5.4's boosted trees with Optuna's settings in every fold."""
        return self._boosted({"optuna": self.optuna_search()[2]}, "optuna")

    def _boosted(self, configs: Mapping[str, gb.BoostConfig], name: str) -> gb.BoostRun:
        """One boosted walk-forward run, fitted once and read back after."""
        return gb.stored_walk_forward(
            self.x, self.y, self.folds, self.ends, configs, name=name, config=STUDY, snapshot=self.snapshot
        )

    def signals(self) -> dict[str, pd.DataFrame]:
        """The four out-of-sample scores notebook 5.5 trades and 5.6 assesses: ``{name: date x listing_id}``."""
        found = {
            "Composite": self.composite,
            "Logistic (5.3)": self.linear_runs()["logistic"].scores,
            "GBM grid (5.4)": self.boosted_grid().scores,
            "GBM Optuna (5.4)": self.boosted_optuna().scores,
        }
        listings = self.data.returns.columns
        return {name: score.reindex(index=self.test_dates, columns=listings) for name, score in found.items()}


def load_study(cache: ResearchCache) -> Study:
    """The study on the cache's data version."""
    return Study(load_universe_data(cache, UNIVERSE, START, END), store.data_snapshot(cache))
