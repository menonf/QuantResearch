"""The machine-learning notebooks' shared study: its months, its folds, and what it keeps between notebooks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from equity_research.data.universe import UniverseData
from equity_research.ml import study as st
from research_core.data import artifact_store


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> st.Study:
    """Two listings over the study's window, its results kept in a folder of the test's own."""
    monkeypatch.setattr(artifact_store, "get_settings", lambda: SimpleNamespace(data_dir=tmp_path))
    days = pd.bdate_range(st.START, st.END)
    month_ends = pd.DatetimeIndex(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    returns = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (len(days), 2)), index=days, columns=[1, 2])
    members = pd.DataFrame(True, index=month_ends, columns=[1, 2])
    data = SimpleNamespace(returns=returns, rebalances=month_ends, members=members)
    return st.Study(cast(UniverseData, data), "data of 1 December")


def test_every_model_is_judged_on_the_same_ten_years(study: st.Study) -> None:
    assert (study.test_dates[0].year, study.test_dates[-1].year, len(study.test_dates)) == (2015, 2024, 120)
    assert len(study.folds) == 10
    for fold in study.folds:
        # what is trained on is known before the first month it is tested on
        assert study.ends[fold.train].max() <= fold.test.min()


def test_a_result_is_read_back_only_on_the_data_and_settings_it_was_made_with(study: st.Study) -> None:
    frame = pd.DataFrame({"weight": [0.5, 0.5]}, index=study.dates[:2])
    study.save(frame, "strategy", "book-x", st.PORTFOLIOS)
    pd.testing.assert_frame_equal(
        study.load("strategy", "book-x", st.PORTFOLIOS, made_by="5.5"), frame, check_freq=False
    )
    newer = st.Study(study.data, "data of 2 December")
    with pytest.raises(LookupError, match=r"run notebook 5\.5 first"):
        newer.load("strategy", "book-x", st.PORTFOLIOS, made_by="5.5")
    with pytest.raises(LookupError):
        study.load("strategy", "book-x", st.STUDY, made_by="5.5")


def test_the_features_come_from_notebook_5_2(study: st.Study) -> None:
    with pytest.raises(LookupError, match=r"run notebook 5\.2 first"):
        _ = study.features


def test_the_yardstick_likes_buybacks_and_return_on_capital(study: st.Study) -> None:
    index = pd.MultiIndex.from_product([study.dates, [1, 2]], names=["date", "listing_id"])
    issues = np.tile([-0.05, 0.05], len(study.dates))  # listing 1 buys its shares back, listing 2 issues them
    features = pd.DataFrame({"share_change": issues, "ROCE": np.tile([0.2, 0.1], len(study.dates))}, index=index)
    study.save(features, "features", "company_month_end", st.FEATURES)
    assert (study.composite[1] > study.composite[2]).all()
