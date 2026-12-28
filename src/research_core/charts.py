"""The few chart types the notebooks use, drawn one consistent way (matplotlib, in the ``notebooks`` group).

    growth({"Our rebuild": ours, "S&P 500 (^GSPC)": gspc}, "Growth of $100")
    yearly_bars(table, "Return per calendar year")

Colours carry identity in a fixed order (a series keeps its colour wherever it appears); lines are thin; every
chart with several series has a legend and labels at the line ends, so colour is never the only clue. Charts show
one quantity on one axis.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.projections.polar import PolarAxes
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter, PercentFormatter

from research_core.data.calendars import TRADING_DAYS

#: Categorical colours, assigned in this order (validated for colour-blind separation on the light surface).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEGATIVE = "#e34948"
#: The fifths of a ranking, best to worst: an order, not identities, so two hues that pale towards a grey middle.
FIFTHS = ("#1f5fb4", "#7fb2ee", "#8f8e8a", "#f0a09a", "#c02f2f")


def style() -> None:
    """Apply the chart style to every figure that follows."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 1.6,
            "font.size": 10,
            "figure.dpi": 110,
        }
    )


def _figure(title: str, subtitle: str | None = None, *, height: float = 4.2) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(10, height))
    ax.set_title(title, pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9.5, va="bottom")
    return fig, ax


def _end_labels(ax: Axes, lines: Mapping[str, pd.Series], fmt: str) -> None:
    """Each series' name and last value at its right end (in text colour; the line beside it carries the colour)."""
    for name, raw in lines.items():
        s = raw.dropna()
        if s.empty:
            continue
        ax.annotate(
            f"{name}  {format(float(s.iloc[-1]), fmt)}",
            (s.index[-1], float(s.iloc[-1])),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )


def growth(
    series: Mapping[str, pd.Series], title: str, *, subtitle: str | None = None, log: bool = True, symbol: str = "$"
) -> Figure:
    """What 100 grows to, following each series of daily returns (from the first day they all have).

    ``symbol`` is the currency's on the axis (``£`` for London's indices).
    """
    both = pd.concat(series, axis=1, sort=True).dropna()
    value = 100 * (1 + both).cumprod()
    fig, ax = _figure(title, subtitle)
    for i, name in enumerate(value.columns):
        ax.plot(value.index, value[name], color=SERIES[i % len(SERIES)], label=name)
    if log:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{symbol}{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    _end_labels(ax, {c: value[c] for c in value.columns}, ",.0f")
    ax.margins(x=0.02)
    ax.set_xlim(value.index[0], value.index[-1] + (value.index[-1] - value.index[0]) * 0.22)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def lines(
    series: Mapping[str, pd.Series],
    title: str,
    *,
    subtitle: str | None = None,
    percent: bool = False,
    decimals: int = 0,
) -> Figure:
    """One or more series over time on one axis (a single series needs no legend); ``decimals`` on a percent axis."""
    fig, ax = _figure(title, subtitle)
    for i, (name, s) in enumerate(series.items()):
        ax.plot(s.index, s.to_numpy(), color=SERIES[i % len(SERIES)], label=name)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=decimals))
    if len(series) > 1:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def drawdown(returns: pd.Series, title: str, *, subtitle: str | None = None) -> Figure:
    """How far below its previous best the series was on each day (0 % = at a new high)."""
    value = (1 + returns.dropna()).cumprod()
    below = value / value.cummax() - 1
    fig, ax = _figure(title, subtitle, height=3.4)
    ax.fill_between(below.index, below.to_numpy(), 0, color=NEGATIVE, alpha=0.35, linewidth=0)
    ax.plot(below.index, below.to_numpy(), color=NEGATIVE, linewidth=1.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    worst = below.idxmin()
    ax.annotate(
        f"worst {below.min():.0%} ({worst:%b %Y})",
        (worst, below.min()),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    fig.tight_layout()
    return fig


def yearly_bars(table: pd.DataFrame, title: str, *, subtitle: str | None = None) -> Figure:
    """Grouped bars: one group per year (rows), one bar per series (columns, at most four)."""
    fig, ax = _figure(title, subtitle)
    n = len(table.columns)
    width = 0.8 / n
    x = np.arange(len(table))
    for i, name in enumerate(table.columns):
        ax.bar(
            x + (i - (n - 1) / 2) * width,
            table[name].to_numpy(),
            width=width * 0.92,  # a gap of surface between neighbouring bars
            color=SERIES[i % len(SERIES)],
            label=name,
        )
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_xticks(x, [str(i) for i in table.index])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if n > 1:
        ax.legend(loc="upper left", ncols=n)
    fig.tight_layout()
    return fig


def fifths(
    daily: pd.DataFrame, title: str, *, subtitle: str | None = None, periods_per_year: int = TRADING_DAYS
) -> Figure:
    """Whether a ranking sorts: each fifth's growth relative to the average member's, over time and a year.

    ``daily``: returns, the five fifths best first, then the average member
    (:func:`~research_core.engine.quantiles.quantile_returns_daily`). On the left a fan that opens in order from top to
    bottom is a score that works, and its shape says when; on the right the same as growth a year, where the steps
    should run down from left to right.
    """
    names, average = [str(c) for c in daily.columns[:-1]], daily.columns[-1]
    if len(names) != len(FIFTHS):
        raise ValueError(f"the chart draws {len(FIFTHS)} fifths and the average member, not {len(names)}")
    wealth = (1 + daily.dropna()).cumprod()
    relative = wealth[names].div(wealth[average], axis=0)
    growth_a_year = wealth.iloc[-1] ** (periods_per_year / len(wealth)) - 1
    fig, (fan, bars) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=(2.2, 1))
    fan.set_title(title, pad=22 if subtitle else 10)
    if subtitle:
        fan.text(0, 1.02, subtitle, transform=fan.transAxes, color=TEXT_SECONDARY, fontsize=9.5, va="bottom")
    bars.text(0, 1.02, "Growth a year over the average", transform=bars.transAxes, color=TEXT_SECONDARY, fontsize=9.5)
    for i, name in enumerate(names):
        fan.plot(relative.index, relative[name], color=FIFTHS[i])
        value = float(growth_a_year[name] - growth_a_year[average])
        bars.bar(i, value, color=FIFTHS[i], width=0.72, zorder=2)
        bars.annotate(
            f"{value:+.1%}",
            (i, value),
            xytext=(0, 4 if value >= 0 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
            color=TEXT,
        )
    fan.axhline(1, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
    fan.set_yscale("log")
    low, high = float(relative.min().min()) * 0.85, float(relative.max().max()) * 1.15
    fan.set_yticks([v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if low <= v <= high])
    fan.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    fan.yaxis.set_minor_formatter(NullFormatter())
    fan.set_xlim(relative.index[0], relative.index[-1] + (relative.index[-1] - relative.index[0]) * 0.17)
    bars.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    bars.set_xticks(range(len(names)), names)
    bars.yaxis.set_major_locator(MultipleLocator(0.05))
    bars.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bars.margins(y=0.15)
    fig.tight_layout()
    _apart(fan, {name: relative[name] for name in names}, "x")
    return fig


def _apart(ax: Axes, lines: Mapping[str, pd.Series], unit: str, *, size: float = 9) -> None:
    """End labels moved up just enough not to overlap, lowest first (needs the axis' final limits)."""
    ax.figure.canvas.draw()  # the limits are set lazily: draw, then read where each value falls
    height = {name: float(ax.transData.transform((0, float(s.iloc[-1])))[1]) for name, s in lines.items()}
    gap, floor = size * 1.25 * ax.figure.dpi / 72, -np.inf
    for name in sorted(height, key=height.__getitem__):
        floor = max(height[name], floor + gap)
        s = lines[name]
        ax.annotate(
            f"{name}  {float(s.iloc[-1]):.2f}{unit}",
            (s.index[-1], float(ax.transData.inverted().transform((0, floor))[1])),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=size,
            color=TEXT,
        )


def ranked_bars(
    values: pd.Series,
    title: str,
    *,
    subtitle: str | None = None,
    percent: bool = False,
    reference: tuple[str, float] | None = None,
) -> Figure:
    """Horizontal bars, largest at the top, each labelled with its value.

    ``reference``: a named value drawn as a dashed line across the bars (a benchmark's return, say). Values that all
    print as zero are drawn as zeros on a scale of one percent (or one), not as bars of rounding noise.
    """
    s = values.sort_values()
    nothing = bool((s.abs() < (0.0005 if percent else 0.005)).all())
    if nothing:
        s = pd.Series(0.0, index=values.index).sort_index(ascending=False)
    fig, ax = _figure(title, subtitle, height=max(2.5, 0.32 * len(s) + 1.2))
    colors = [SERIES[0] if v >= 0 else NEGATIVE for v in s.to_numpy()]
    ax.barh([str(i) for i in s.index], s.to_numpy(), color=colors, height=0.7)
    if nothing:
        edge = 0.01 if percent else 1.0
        ax.set(xlim=(-edge, edge), xticks=[-edge, 0.0, edge])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    for y, v in enumerate(s.to_numpy()):
        label = f"{v:.1%}" if percent else f"{v:.2f}"
        ax.annotate(
            label,
            (v, y),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if reference is not None:
        name, value = reference
        ax.axvline(value, color=SERIES[1], linestyle="--", linewidth=1.2)
        shown = f"{value:.1%}" if percent else f"{value:.2f}"
        ax.annotate(
            f"{name} {shown}",
            (value, len(s) - 0.5),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=9,
            color=SERIES[1],
            va="bottom",
        )
    fig.tight_layout()
    return fig


def labeled_scatter(
    points: pd.DataFrame,
    title: str,
    *,
    xlabel: str,
    ylabel: str,
    subtitle: str | None = None,
    highlight: str | None = None,
    percent: bool = True,
) -> Figure:
    """One labelled point per row (columns ``x`` and ``y``); ``highlight`` names a row drawn apart (the benchmark)."""
    fig, ax = _figure(title, subtitle, height=6.0)
    ax.grid(axis="x", visible=True)
    for name, row in points.iterrows():
        special = name == highlight
        ax.scatter(
            row["x"],
            row["y"],
            color=NEGATIVE if special else SERIES[0],
            marker="s" if special else "o",
            s=46 if special else 30,
            zorder=3,
        )
        ax.annotate(
            str(name),
            (row["x"], row["y"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
            color=NEGATIVE if special else TEXT,
            fontweight="bold" if special else "normal",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.margins(x=0.12, y=0.08)
    fig.tight_layout()
    return fig


def radar(series: Mapping[str, pd.Series], title: str, *, limit: float = 1.0) -> Figure:
    """Exposures on a ring of axes (one per index entry), each series a filled outline; the benchmark is the 0 ring.

    Values beyond +/- ``limit`` are drawn at the edge, so one extreme exposure does not shrink the others.
    """
    names = list(next(iter(series.values())).index)
    angles = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    fig = plt.figure(figsize=(5.2, 5.2))
    ax = cast(PolarAxes, fig.add_subplot(projection="polar"))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    closed = np.append(angles, angles[0])
    ax.plot(closed, np.zeros(len(closed)) + limit, color=SERIES[1], linestyle="--", linewidth=1.2, label="Benchmark")
    for i, (label, s) in enumerate(series.items()):
        values = np.clip(s.reindex(names).to_numpy(dtype=float), -limit, limit) + limit
        values = np.append(values, values[0])
        color = SERIES[(i * 2) % len(SERIES)]
        ax.plot(closed, values, color=color, label=label)
        ax.fill(closed, values, color=color, alpha=0.25)
    ax.set_xticks(angles, names)
    ax.set_ylim(0, 2 * limit)
    ax.set_yticklabels([])
    ax.set_title(title, pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1.18, -0.08), fontsize=9)
    fig.tight_layout()
    return fig
