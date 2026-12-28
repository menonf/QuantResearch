import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

from research_core import charts

DAYS = pd.bdate_range("2020-01-01", periods=300)
R = pd.Series(np.random.default_rng(0).normal(0.0004, 0.01, 300), index=DAYS)


def test_every_chart_draws_with_labels_and_a_legend_for_several_series() -> None:
    charts.style()
    fig = charts.growth({"A": R, "B": R * 0.5}, "Growth of $100")
    ax = fig.axes[0]
    assert ax.get_legend() is not None
    assert {t.get_text().split("  ")[0] for t in ax.texts} == {"A", "B"}  # the end labels
    charts.lines({"Only": R.cumsum()}, "One line", percent=True)
    charts.drawdown(R, "Below the best")
    charts.yearly_bars(pd.DataFrame({"A": [0.1, -0.05], "B": [0.08, 0.02]}, index=[2020, 2021]), "Years")
    charts.ranked_bars(pd.Series({"x": 0.3, "y": -0.1}), "Ranked", percent=True)


def test_rounding_noise_is_not_drawn_as_bars() -> None:
    # the index tilt holds every sector at its index weight: what is left of the difference is 1e-17
    ax = charts.ranked_bars(pd.Series({"Energy": 3e-17, "Banks": -2e-17}), "Against the index", percent=True).axes[0]
    assert [p.get_width() for p in ax.patches] == [0.0, 0.0] and ax.get_xlim() == (-0.01, 0.01)  # type: ignore[attr-defined]
    assert [t.get_text() for t in ax.texts] == ["0.0%", "0.0%"]


def test_the_fifths_are_drawn_best_first_with_labels_that_do_not_overlap() -> None:
    names = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    drift = dict(zip(names, (0.0004, 0.00035, 0.0002, 0.00015, -0.0003), strict=True))  # Q1 and Q2 end close together
    daily = pd.DataFrame({q: R * 0.1 + d for q, d in drift.items()} | {"average member": R * 0.1 + 0.00016})
    fan, bars = charts.fifths(daily, "Does it sort?", subtitle="Growth relative to the average member").axes
    ends = [t for t in fan.texts if t.get_text()[:2] in names]
    assert {t.get_text().split("  ")[0] for t in ends} == set(names)
    heights = sorted(float(fan.transData.transform((0, t.xy[1]))[1]) for t in ends)  # type: ignore[attr-defined]
    assert min(np.diff(heights)) >= 9 * 1.25 * fan.figure.dpi / 72 - 1e-6  # a line of text apart at least
    values = [p.get_height() for p in bars.patches]  # type: ignore[attr-defined]
    assert values == sorted(values, reverse=True) and values[0] > 0 > values[-1]
    with pytest.raises(ValueError, match="5 fifths"):
        charts.fifths(daily.drop(columns="Q5"), "Four")
