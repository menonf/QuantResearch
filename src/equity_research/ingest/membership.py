"""Index membership intervals made consistent, whichever vendor replayed them. Pure functions.

* :func:`coalesce` - spells of one listing that overlap or touch become one. Two codes of one share line (a RIC
  before and after a rename) each bring their own spell; once both name the same listing they are one membership.
* :func:`disjoint` - a listing is in one of a market's indices at a time (the S&P 500, 400 and 600 never share a
  member, nor the FTSE 100, 250 and SmallCap). A replay leaves some in two: a leaver with no join event is dated a
  member since the window's start, and a joiner with no leave event a member until today. What a vendor's events and
  today's member list say is kept; a date the replay inferred gives way to it.
* :func:`with_first_members`, :func:`without_undated_joins`, :func:`moves_events_miss`, :func:`with_moves` - the open
  spells are today's member lists: a move the vendor's events lack is found by comparing the two, dated by the caller
  from past lists (:func:`first_day`, tried on the index providers' :func:`review_days`) and written into the replay.
* :func:`clip_to_first_trade` - no spell starts before the listing first traded. A vendor that replays today's
  members backwards dates a member with no join event to the start of its window: for a company that did not exist
  yet, the first day it traded is the earliest it can have joined.
* :func:`rank_segments` / :func:`segment_spells` - indices no vendor supplies, derived by a size rule
  (:class:`RankRule`: India's top 100 / next 150 / next 250 by free-float value, monthly, with buffers) from the
  market's own prices and share counts, as membership spells.
* :func:`tier_members` / :func:`within` - an index's members cut into cost tiers by size each month (the Nifty 500's
  by our free-float value), the tiers' months kept to the days each stock was a member.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas._libs.tslibs.nattype import NaTType

KEY = ["index_id", "listing_id"]
#: a spell is clipped only when it starts this much before the first trade (a listing's first bar can lag a day or two)
CLIP_TOLERANCE_DAYS = 7


def coalesce(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` (``index_id, listing_id, start_date, end_date`` + other columns) with overlapping spells merged.

    ``end_date`` is exclusive and NaT means still a member; the merged spell keeps the other columns of its first row.
    """
    if rows.empty:
        return rows
    df = rows.assign(
        start_date=pd.to_datetime(rows["start_date"]),
        end_date=pd.to_datetime(rows["end_date"]),
    ).sort_values([*KEY, "start_date"], kind="stable")
    far = pd.Timestamp.max.normalize()
    end = df["end_date"].fillna(far)
    # the latest end of the earlier spells of the same listing: a spell starting after it opens a new membership
    reach = end.groupby([df[k] for k in KEY]).transform(lambda s: s.cummax().shift(1))
    new = reach.isna() | (df["start_date"] > reach)
    group = new.cumsum()
    out = df.groupby(group, sort=False).agg({c: "first" for c in df.columns if c != "end_date"})
    out["end_date"] = df.groupby(group, sort=False)["end_date"].agg(_last_end)
    return out.reset_index(drop=True)[rows.columns]


def _last_end(ends: pd.Series) -> pd.Timestamp | NaTType:
    """The merged spell's end: the latest, or NaT (still a member) when any spell is still open."""
    return pd.Timestamp(ends.max()) if ends.notna().all() else pd.NaT


@dataclass
class _Spell:
    row: int
    index_id: int
    start: pd.Timestamp
    end: pd.Timestamp | None
    start_inferred: bool  # no join event: dated to the replay window's start
    end_inferred: bool  # no leave event, and not a member today
    pieces: list[tuple[pd.Timestamp, pd.Timestamp | None]] = field(default_factory=list)


def disjoint(
    rows: pd.DataFrame,
    origin: str | pd.Timestamp,
    members_today: set[tuple[int, int]],
    priority: Mapping[int, int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """``(rows, counts)``: coalesced spells of one market's indices, a listing in at most one of them on any day.

    ``origin`` is the replay window's start (a spell starting there had no join event); ``members_today`` the
    ``(index_id, listing_id)`` in today's member lists (an open spell of one ended with no leave event only if it is
    not). Where a listing's spells in two indices overlap:

    1. a start the replay inferred moves to the latest end of the listing's other spells before its own end - it
       joined after it left them (Enterprise Inns: FTSE 100 until 2008-09, then 250 until 2011-09, then SmallCap);
    2. an inferred open end moves to the earliest start of its other spells after its own start - it left when it
       joined them;
    3. an inferred start against an inferred end - one move neither event dates - meet halfway through their overlap,
       and the days are counted (a move to the index the share is in today is dated from lists instead:
       :func:`without_undated_joins`);
    4. what is left (two events contradicting) goes to the index first in ``priority`` (0 first), and is counted.

    ``counts``: ``moved`` spells whose dates the events changed, ``halved`` and ``by_priority`` listing-days settled
    by rules 3 and 4.
    """
    if rows.empty:
        return rows, {"moved": 0, "halved": 0, "by_priority": 0}
    df = rows.assign(start_date=pd.to_datetime(rows["start_date"]), end_date=pd.to_datetime(rows["end_date"]))
    df = df.reset_index(drop=True)
    first = pd.Timestamp(origin)
    moved = halved = by_priority = 0
    out: list[pd.DataFrame] = []
    for _, group in df.groupby("listing_id", sort=False):
        listing_id = int(group["listing_id"].iloc[0])
        if group["index_id"].nunique() < 2:
            out.append(group)
            continue
        spells = [
            _Spell(
                row=int(i),
                index_id=int(ix),
                start=pd.Timestamp(s),
                end=None if pd.isna(e) else pd.Timestamp(e),
                start_inferred=pd.Timestamp(s) <= first,
                end_inferred=pd.isna(e) and (int(ix), listing_id) not in members_today,
            )
            for i, ix, s, e in zip(
                group.index.tolist(), group["index_id"].tolist(), group["start_date"], group["end_date"], strict=True
            )
        ]
        before = [(sp.start, sp.end) for sp in spells]
        _follow_events(spells)
        moved += sum(1 for sp, was in zip(spells, before, strict=True) if (sp.start, sp.end) != was)
        halved += _halve(spells)
        by_priority += _by_priority(spells, priority)
        out += [_dated(group.loc[[sp.row]], s, e) for sp in spells for s, e in sp.pieces]
    result = pd.concat(out, ignore_index=True) if out else df.iloc[0:0]
    return result.sort_values([*KEY, "start_date"], kind="stable").reset_index(drop=True)[rows.columns], {
        "moved": moved,
        "halved": halved,
        "by_priority": by_priority,
    }


#: an open spell's days are counted to this day
_TODAY = pd.Timestamp.today().normalize()


def _follow_events(spells: list[_Spell]) -> None:
    """Rules 1 and 2: inferred starts and open ends moved to what the listing's other spells' dates say."""
    for _ in range(len(spells) + 1):  # each pass moves dates towards the events; a few settle them
        changed = False
        for a in spells:
            others = [b for b in spells if b.index_id != a.index_id]
            if a.start_inferred:
                ends = [b.end for b in others if b.end is not None and b.end > a.start and _before(b.end, a.end)]
                if ends:
                    a.start, changed = max(ends), True
            if a.end_inferred:
                starts = [b.start for b in others if b.start > a.start]
                if starts and (a.end is None or min(starts) < a.end):
                    a.end, changed = min(starts), True
        if not changed:
            return


def _halve(spells: list[_Spell]) -> int:
    """Rule 3: an inferred start and another index's inferred end meet halfway; the days they shared."""
    days = 0
    for a in (sp for sp in spells if sp.start_inferred):
        for b in (sp for sp in spells if sp.end_inferred and sp.index_id != a.index_id):
            begin = max(a.start, b.start)
            stop = min(_TODAY if a.end is None else a.end, _TODAY if b.end is None else b.end)
            if begin < stop:
                days += (stop - begin).days
                a.start = b.end = begin + pd.Timedelta(days=(stop - begin).days // 2)
    return days


def _by_priority(spells: list[_Spell], priority: Mapping[int, int]) -> int:
    """Rule 4: each spell's ``pieces`` - its days no higher-priority spell has; the days given away."""
    days = 0
    taken: list[tuple[pd.Timestamp, pd.Timestamp | None]] = []
    for sp in sorted(spells, key=lambda sp: priority.get(sp.index_id, len(priority))):
        whole = [(sp.start, sp.end)] if sp.end is None or sp.end > sp.start else []
        pieces = whole
        for t in taken:
            pieces = [q for piece in pieces for q in _minus(piece, t)]
        days += sum(_days(*q) for q in whole) - sum(_days(*q) for q in pieces)
        sp.pieces = pieces
        taken += pieces
    return days


def _dated(row: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.DataFrame:
    out = row.copy()
    out["start_date"] = start
    out["end_date"] = pd.NaT if end is None else end
    return out


def _before(end: pd.Timestamp, other_end: pd.Timestamp | None) -> bool:
    return other_end is None or end <= other_end


def _days(start: pd.Timestamp, end: pd.Timestamp | None) -> int:
    return max(0, ((end if end is not None else _TODAY) - start).days)


def _minus(
    piece: tuple[pd.Timestamp, pd.Timestamp | None], taken: tuple[pd.Timestamp, pd.Timestamp | None]
) -> list[tuple[pd.Timestamp, pd.Timestamp | None]]:
    """``piece`` without the days of ``taken`` (ends exclusive, None open): nothing, one piece or two."""
    (s, e), (ts, te) = piece, taken
    if (te is not None and te <= s) or (e is not None and e <= ts):
        return [piece]  # no overlap
    out: list[tuple[pd.Timestamp, pd.Timestamp | None]] = []
    if s < ts:
        out.append((s, ts))
    if te is not None and (e is None or te < e):
        out.append((te, e))
    return out


def with_first_members(
    rows: pd.DataFrame, origin: str | pd.Timestamp, first_members: set[tuple[int, int]]
) -> pd.DataFrame:
    """``rows`` with a spell since ``origin`` for each of ``first_members`` the replay has none for in that index.

    ``first_members``: the ``(index_id, listing_id)`` in the first member lists ever landed. A replay starts from
    today's lists, so a member since before the window that leaves with no event is in neither: its whole membership,
    a quarter of a century, would be gone the day after.
    """
    held = set(zip(rows["index_id"].astype(int), rows["listing_id"].astype(int), strict=True))
    lost = sorted(first_members - held)
    if not lost:
        return rows
    dates = {"start_date": pd.Timestamp(origin), "end_date": pd.Timestamp("NaT")}
    back = [rows.iloc[[0]].assign(index_id=index_id, listing_id=listing_id, **dates) for index_id, listing_id in lost]
    return pd.concat([rows, *back], ignore_index=True)


def without_undated_joins(
    rows: pd.DataFrame, origin: str | pd.Timestamp, members_today: set[tuple[int, int]]
) -> pd.DataFrame:
    """``rows`` without the open spells of today's members that no event dates, where another index's is open too.

    The share is in today's list and has no event there, so the replay has it a member since the window's start, while
    the index it came from never saw it leave (C&C, of the FTSE 250 since 2019 and the SmallCap's today). Taken out,
    the move is one the events miss (:func:`moves_events_miss`). Until 2026-12-27 it was put halfway: C&C's in 2023.
    """
    key = pd.Series(list(zip(rows["index_id"].astype(int), rows["listing_id"].astype(int), strict=True)), rows.index)
    today = key.isin(members_today)
    still = rows["end_date"].isna()
    elsewhere = rows["listing_id"].isin(set(rows.loc[still & ~today, "listing_id"]))
    undated = today & still & elsewhere & (pd.to_datetime(rows["start_date"]) <= pd.Timestamp(origin))
    return rows[~undated].reset_index(drop=True)


@dataclass(frozen=True)
class Move:
    """A share that today's member lists have in another index than the replayed events do."""

    listing_id: int
    left: int | None  # the index of its open spell; None: in none
    joined: int | None  # the index whose list names it today; None: in none
    since: pd.Timestamp  # the last day the events say anything of it: its open spell's start, else its last spell's end


def moves_events_miss(rows: pd.DataFrame, members_today: set[tuple[int, int]], retired: set[int]) -> list[Move]:
    """The shares whose replayed spells (:func:`disjoint`) do not end where today's lists have them.

    ``members_today``: the ``(index_id, listing_id)`` in the lists. LSEG's events have nothing of the FTSE review of
    June 2026: until 2026-12-27 seven London shares stayed members that no longer were, seven were missing and twelve
    stood in the wrong index. ``retired`` listings are left out: their spells end at their last trade
    (:func:`close_at_delisting`).
    """
    index_today = {listing_id: index_id for index_id, listing_id in members_today}
    out = []
    for key, group in rows.groupby("listing_id"):
        listing_id = int(str(key))
        now = index_today.get(listing_id)
        still = group[group["end_date"].isna()]
        was = int(still["index_id"].iloc[0]) if len(still) else None
        if was == now or listing_id in retired:
            continue
        since = pd.Timestamp(still["start_date"].iloc[0] if len(still) else group["end_date"].max())
        out.append(Move(listing_id, was, now, since))
    return out


def with_moves(rows: pd.DataFrame, moved: Sequence[tuple[Move, pd.Timestamp]]) -> pd.DataFrame:
    """``rows`` with each :class:`Move` made on its day: the spell it left ended, one in the index it joined opened.

    One that joined on the very day its last spell there ended never left: the two become one spell.
    """
    if not moved:
        return rows
    out = rows.assign(start_date=pd.to_datetime(rows["start_date"]), end_date=pd.to_datetime(rows["end_date"]))
    joined = []
    for move, day in moved:
        out.loc[(out["listing_id"] == move.listing_id) & out["end_date"].isna(), "end_date"] = day
        if move.joined is not None:
            joined.append(
                out.iloc[[0]].assign(
                    index_id=move.joined, listing_id=move.listing_id, start_date=day, end_date=pd.Timestamp("NaT")
                )
            )
    out = out[out["end_date"].isna() | (out["end_date"] > out["start_date"])]
    return coalesce(pd.concat([out, *joined], ignore_index=True))


def review_days(after: pd.Timestamp, until: pd.Timestamp) -> list[pd.Timestamp]:
    """The days in ``(after, until]`` a quarterly review of the S&P and FTSE indices took effect.

    Both take effect on the Monday after the third Friday of March, June, September and December.
    """
    months = pd.date_range(after.replace(day=1), until, freq="MS")
    fridays = [m + pd.offsets.WeekOfMonth(week=2, weekday=4) for m in months if m.month % 3 == 0]
    return [day for f in fridays if after < (day := f + pd.Timedelta(days=3)) <= until]


def first_day(days: Sequence[pd.Timestamp], holds: Callable[[pd.Timestamp], bool]) -> pd.Timestamp | None:
    """The first of ``days`` (ascending) from which ``holds`` is true to the last of them; None if not on the last.

    ``holds`` may cost a request, so it is asked of few: backwards from the newest in doubling steps until it is not
    true, then halfway between - a change at the last review takes two questions, one twenty years ago eight.
    """
    not_yet, held, step = -1, len(days), 1
    while held - not_yet > 1:
        i = max(len(days) - step, 0) if not_yet < 0 else (not_yet + held) // 2
        step *= 2
        if holds(days[i]):
            held = i
        else:
            not_yet = i
    return days[held] if held < len(days) else None


def clip_to_first_trade(rows: pd.DataFrame, first_trade: pd.Series) -> tuple[pd.DataFrame, int]:
    """``(rows, spells clipped)``: each spell starting no earlier than its listing's first trade.

    ``first_trade``: ``listing_id`` -> day. A listing with no price yet is left as it is; a spell that would end
    before it starts is dropped.
    """
    first = pd.to_datetime(rows["listing_id"].map(first_trade))
    start = pd.to_datetime(rows["start_date"])
    early = first.notna() & (start < first - pd.Timedelta(days=CLIP_TOLERANCE_DAYS))
    out = rows.assign(start_date=start.where(~early, first))
    end = pd.to_datetime(out["end_date"])
    keep = end.isna() | (end > out["start_date"])
    return out[keep].reset_index(drop=True), int(early.sum())


def close_at_delisting(rows: pd.DataFrame, last_day: pd.Series) -> tuple[pd.DataFrame, int]:
    """``(rows, spells closed)``: an open spell of a listing that stopped trading ends the day after its last trade.

    ``last_day``: ``listing_id`` -> its last trading day, for delisted listings only. A vendor whose membership is a
    daily 1 / 0 series (Norgate) stops the series on a delisted share's last day, still at 1 - the spell would stay
    open for ever and count a company bought years ago as a member today. A vendor whose event list misses a leaver
    (LSEG: a company bought) replays the spell open on every run; closing it here, before it is written, makes the
    replay say what the database already holds, so a repeated load writes nothing. A spell starting after the last
    trade is left alone (it cannot end before it starts).
    """
    end = pd.to_datetime(rows["end_date"])
    last = pd.to_datetime(rows["listing_id"].map(last_day))
    shut = end.isna() & last.notna() & (pd.to_datetime(rows["start_date"]) <= last)
    out = rows.assign(end_date=end.where(~shut, last + pd.Timedelta(days=1)))
    return out, int(shut.sum())


# ---------------------------------------------------------------- indices derived by a rule (India)


@dataclass(frozen=True)
class RankRule:
    """A size rule that derives a market's indices from its own prices and share counts (India, which LSEG has none of).

    ``segments``: ``(index code, size)`` from the largest - disjoint indices filled in turn by rank. A member keeps its
    index while its rank stays within ``buffer`` beyond the index's far edge (110 for the top 100), so a company
    hovering at an edge does not move every month. Eligible at a month end: a share with prices for ``history_days``
    trading days that traded on ``traded_share`` of them, and among the ``liquid_cut`` most traded (median daily value
    over those days). Ranked by free-float value, or - in a month where free floats are known for fewer than
    ``float_coverage`` of the eligible - by full value, so the two are never mixed in one ranking. The first month end
    ranked is the first whose outstanding counts are known for ``count_coverage`` of the eligible: a count is used from
    the day after its date and a build asks them from its first month, so its first month end has hardly any (India's
    2000-01-31: 4 %, ranking 32 shares); once started, a month ranks what is known.
    """

    segments: tuple[tuple[str, int], ...]
    buffer: float = 0.10
    history_days: int = 126
    traded_share: float = 0.90
    liquid_cut: int = 1000
    float_coverage: float = 0.90
    count_coverage: float = 0.90

    @property
    def size(self) -> int:
        """Members in all segments together."""
        return sum(n for _, n in self.segments)


def assign_segments(
    rank: pd.Series, previous: Mapping[int, str], segments: Sequence[tuple[str, int]], buffer: float
) -> dict[int, str]:
    """``{listing_id: index code}`` for one month: each segment in turn takes its members from those not yet taken.

    ``rank``: ``listing_id -> rank`` (1 the largest) of the eligible; ``previous``: last month's ``{listing_id: code}``.
    A segment keeps last month's members still ranked within its far edge plus ``buffer`` (the best-ranked, if more than
    it holds), then is filled to its size with the best-ranked of the rest.
    """
    order = rank.sort_values(kind="stable")
    out: dict[int, str] = {}
    edge = 0
    for code, size in segments:
        edge += size
        reach = edge * (1.0 + buffer)
        pool = [int(i) for i in order.index if int(i) not in out]
        keep = [i for i in pool if previous.get(i) == code and order[i] <= reach][:size]
        kept = set(keep)
        fill = [i for i in pool if i not in kept][: size - len(keep)]
        out |= dict.fromkeys(keep + fill, code)
    return out


def rank_segments(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    own: pd.DataFrame,
    floated: pd.DataFrame,
    *,
    month_ends: Sequence[pd.Timestamp],
    rule: RankRule,
) -> pd.DataFrame:
    """``[date, listing_id, index, rank, value, basis]``: each month end's members by :class:`RankRule`.

    ``close``, ``volume``: ``day x listing_id`` (a day without a trade: no close, or no volume); ``own``, ``floated``:
    ``month end x listing_id`` share counts in the shares of that day (outstanding, free float). ``basis`` says which
    the month ranked by (``float`` or ``full``). A month end with too short a history before it is skipped, and so is
    one before the first whose outstanding counts cover ``rule.count_coverage`` of the eligible.
    """
    cols = ["date", "listing_id", "index", "rank", "value", "basis"]
    days = pd.DatetimeIndex(close.index)
    listings = close.columns
    c = close.to_numpy(dtype=float)
    v = volume.reindex(index=days, columns=listings).to_numpy(dtype=float)
    traded = ~np.isnan(c) & (np.nan_to_num(v) > 0)
    worth = np.where(traded, np.nan_to_num(c) * np.nan_to_num(v), 0.0)
    last_close = close.ffill().to_numpy(dtype=float)
    priced = ~np.isnan(c)
    first = np.where(priced.any(axis=0), priced.argmax(axis=0), len(days))
    counted = np.vstack([np.zeros(len(listings)), np.cumsum(traded, axis=0)])
    need = int(np.ceil(rule.traded_share * rule.history_days))
    rows: list[pd.DataFrame] = []
    previous: dict[int, str] = {}
    for when in month_ends:
        t = int(days.searchsorted(pd.Timestamp(when), side="right")) - 1
        lo = t - rule.history_days + 1
        if t < 0 or lo < 0:
            continue
        eligible = ((counted[t + 1] - counted[lo]) >= need) & (first <= lo)
        if not eligible.any():
            continue
        liquidity = pd.Series(np.median(worth[lo : t + 1][:, eligible], axis=0), index=listings[eligible])
        liquid = liquidity.rank(ascending=False, method="first") <= rule.liquid_cut
        names = liquidity.index[liquid.to_numpy()]
        px = pd.Series(last_close[t], index=listings)[names]
        full = px * own.reindex(index=[when], columns=names).iloc[0]
        free = px * floated.reindex(index=[when], columns=names).iloc[0]
        if not rows and full.notna().mean() < rule.count_coverage:
            continue  # counts not yet known for most: the index starts a month they are
        basis = "float" if free.notna().mean() >= rule.float_coverage else "full"
        value = (free if basis == "float" else full).dropna()
        value = value[value > 0]
        if value.empty:
            continue
        rank = value.rank(ascending=False, method="first").astype(int)
        chosen = assign_segments(rank, previous, rule.segments, rule.buffer)
        previous = chosen
        ids = list(chosen)
        rows.append(
            pd.DataFrame(
                {
                    "date": pd.Timestamp(when),
                    "listing_id": ids,
                    "index": [chosen[i] for i in ids],
                    "rank": rank[ids].to_numpy(),
                    "value": value[ids].to_numpy(),
                    "basis": basis,
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.concat(rows, ignore_index=True)[cols]


def segment_spells(assigned: pd.DataFrame, month_ends: Sequence[pd.Timestamp], last_trade: pd.Series) -> pd.DataFrame:
    """``[index, listing_id, start_date, end_date]``: :func:`rank_segments`' months as membership spells.

    A month end's members hold from the day after it until the day after the next month end (``end_date`` exclusive);
    the latest month's are still members (NaT). Months in a row in one index make one spell. A listing that stopped
    trading (``last_trade``: ``listing_id`` -> its last day, retired listings only) is a member until the day after its
    last trade; a spell that would start after it is dropped.
    """
    cols = ["index", "listing_id", "start_date", "end_date"]
    if assigned.empty:
        return pd.DataFrame(columns=cols)
    ends = sorted(pd.Timestamp(m) for m in month_ends)
    after = {m: (ends[i + 1] if i + 1 < len(ends) else None) for i, m in enumerate(ends)}
    one_day = pd.Timedelta(days=1)
    spells: list[tuple[str, int, pd.Timestamp, pd.Timestamp | None]] = []
    a = assigned.assign(date=pd.to_datetime(assigned["date"])).sort_values(["listing_id", "date"])
    for keys, group in a.groupby(["listing_id", "index"], sort=False):
        listing_id, code = keys
        dates = list(group["date"])
        start = prev = dates[0]
        for d in [*dates[1:], None]:
            if d is not None and after.get(prev) == d:
                prev = d
                continue
            nxt = after.get(prev)
            spells.append((str(code), int(str(listing_id)), start + one_day, None if nxt is None else nxt + one_day))
            if d is not None:
                start = prev = d
    out = pd.DataFrame(spells, columns=cols)
    out["end_date"] = pd.to_datetime(out["end_date"])
    last = pd.to_datetime(out["listing_id"].map(last_trade)) + one_day
    stop = last.notna() & (out["end_date"].isna() | (out["end_date"] > last))
    out["end_date"] = out["end_date"].where(~stop, last)
    out = out[out["end_date"].isna() | (out["end_date"] > out["start_date"])]
    return out.sort_values(["index", "listing_id", "start_date"]).reset_index(drop=True)


def tier_members(
    members: pd.DataFrame,
    value: pd.DataFrame,
    *,
    month_ends: Sequence[pd.Timestamp],
    tiers: Sequence[tuple[str, int | None]],
) -> pd.DataFrame:
    """``[date, listing_id, index, rank, value]``: an index's members cut into tiers by size at each month end.

    ``members``: the index's spells ``[listing_id, start_date, end_date]`` (``end_date`` exclusive, NaT open);
    ``value``: ``month end x listing_id``, each member's size that day (NaN unknown). At a month end the members are
    those held at any time until the next month end - a stock joining mid-month needs its tier from the day it joins
    - ranked by value, the largest first and an unknown value last; ``tiers`` (``(index code, members)``, the last's
    ``None``: every member left) take them in turn. Pure ranking: no buffers, as a tier sets a cost, not a membership.
    """
    cols = ["date", "listing_id", "index", "rank", "value"]
    ends = sorted(pd.Timestamp(m) for m in month_ends)
    if members.empty or not ends:
        return pd.DataFrame(columns=cols)
    starts = pd.to_datetime(members["start_date"])
    stops = pd.to_datetime(members["end_date"])
    rows: list[pd.DataFrame] = []
    for k, when in enumerate(ends):
        upto = ends[k + 1] if k + 1 < len(ends) else when + pd.offsets.MonthEnd(1)
        held = (starts <= upto + pd.Timedelta(days=1)) & (stops.isna() | (stops > when + pd.Timedelta(days=1)))
        ids = sorted({int(i) for i in members.loc[held, "listing_id"]})
        if not ids:
            continue
        size = value.reindex(index=[when], columns=ids).iloc[0] if when in value.index else pd.Series(np.nan, ids)
        order = size.astype(float).rank(ascending=False, method="first", na_option="bottom").astype(int)
        order = order.sort_values(kind="stable")
        codes: list[str] = []
        for code, count in tiers:
            codes += [code] * (len(order) - len(codes) if count is None else min(count, len(order) - len(codes)))
        rows.append(
            pd.DataFrame(
                {
                    "date": when,
                    "listing_id": order.index.astype(int),
                    "index": codes[: len(order)],
                    "rank": order.to_numpy(),
                    "value": size.reindex(order.index).to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def within(spells: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    """``spells`` (``[index, listing_id, start_date, end_date]``) cut to the days ``bounds`` hold the same listing.

    ``bounds``: ``[listing_id, start_date, end_date]`` - a tier's months kept to the days its stock was a member.
    """
    cols = ["index", "listing_id", "start_date", "end_date"]
    if spells.empty or bounds.empty:
        return pd.DataFrame(columns=cols)
    far = pd.Timestamp("2262-01-01")
    merged = spells.merge(bounds[["listing_id", "start_date", "end_date"]], on="listing_id", suffixes=("", "_b"))
    lo = pd.concat([pd.to_datetime(merged["start_date"]), pd.to_datetime(merged["start_date_b"])], axis=1).max(axis=1)
    a_end = pd.to_datetime(merged["end_date"]).fillna(far)
    b_end = pd.to_datetime(merged["end_date_b"]).fillna(far)
    hi = pd.concat([a_end, b_end], axis=1).min(axis=1)
    out = pd.DataFrame({"index": merged["index"], "listing_id": merged["listing_id"], "start_date": lo, "end_date": hi})
    out = out[out["end_date"] > out["start_date"]]
    out["end_date"] = out["end_date"].where(out["end_date"] < far)
    return out.sort_values(["index", "listing_id", "start_date"]).reset_index(drop=True)[cols]
