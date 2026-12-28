import numpy as np
import pandas as pd

from equity_research.ingest.membership import (
    Move,
    RankRule,
    assign_segments,
    clip_to_first_trade,
    close_at_delisting,
    coalesce,
    disjoint,
    first_day,
    moves_events_miss,
    rank_segments,
    review_days,
    segment_spells,
    with_first_members,
    with_moves,
    without_undated_joins,
)


def missing(value: object) -> bool:
    """A missing value (NaN, NaT, None) - typed ``object`` so the checker does not narrow what a frame holds."""
    return bool(pd.isna(value))  # type: ignore[call-overload]


def _spells(*rows: tuple[int, str, str | None]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "index_id": 1,
            "listing_id": [r[0] for r in rows],
            "start_date": pd.to_datetime([r[1] for r in rows]),
            "end_date": pd.to_datetime(pd.Series([r[2] for r in rows], dtype="object")),
            "vendor_id": 1,
        }
    )


def test_overlapping_spells_of_one_listing_become_one() -> None:
    # Anteon: one RIC's spell 2005-01-01..2006-06-09, the other's 2005-05-02..2006-03-13 - one share line
    out = coalesce(_spells((7, "2005-01-01", "2006-06-09"), (7, "2005-05-02", "2006-03-13")))
    assert len(out) == 1
    assert (out.loc[0, "start_date"], out.loc[0, "end_date"]) == (
        pd.Timestamp("2005-01-01"),
        pd.Timestamp("2006-06-09"),
    )


def test_an_open_spell_keeps_the_merged_one_open() -> None:
    out = coalesce(_spells((7, "2005-01-01", None), (7, "2015-10-02", None)))
    assert len(out) == 1 and missing(out.loc[0, "end_date"])


def test_spells_apart_and_other_listings_stay_apart() -> None:
    out = coalesce(_spells((7, "2005-01-01", "2006-01-01"), (7, "2008-01-01", None), (8, "2005-06-01", None)))
    assert len(out) == 3
    touching = coalesce(_spells((7, "2005-01-01", "2006-01-01"), (7, "2006-01-01", None)))  # end is exclusive
    assert len(touching) == 1


def test_no_spell_starts_before_the_listing_traded() -> None:
    spells = _spells(
        (1, "2005-01-01", None), (2, "2005-01-01", None), (3, "2005-01-01", "2006-01-01"), (4, "2005-01-01", None)
    )
    first = pd.Series({1: pd.Timestamp("2005-01-03"), 2: pd.Timestamp("2018-11-01"), 3: pd.Timestamp("2010-01-04")})
    out, clipped = clip_to_first_trade(spells, first)
    starts = dict(zip(out["listing_id"], out["start_date"], strict=True))
    assert starts[1] == pd.Timestamp("2005-01-01")  # within a week of its first trade: left alone
    assert starts[2] == pd.Timestamp("2018-11-01")  # Arcosa: a member from its first day, not from 2005
    assert 3 not in starts  # a spell that ended before the listing traded at all
    assert starts[4] == pd.Timestamp("2005-01-01")  # no price yet: nothing to clip against
    assert clipped == 2


def test_a_delisted_shares_open_spell_ends_the_day_after_its_last_trade() -> None:
    spells = _spells((1, "2024-10-24", None), (2, "2024-10-24", None), (3, "2024-10-24", "2025-03-01"))
    out, closed = close_at_delisting(spells, pd.Series({1: pd.Timestamp("2024-11-21"), 3: pd.Timestamp("2025-06-30")}))
    ends = dict(zip(out["listing_id"], out["end_date"], strict=True))
    assert ends[1] == pd.Timestamp("2024-11-22")  # Marathon Oil: bought, its last trade on 2024-11-21
    assert missing(ends[2])  # still trading: still a member
    assert ends[3] == pd.Timestamp("2025-03-01")  # a spell that had ended keeps its end
    assert closed == 1


FTSE100, FTSE250, SMALLCAP = 4, 5, 6
PRIORITY = {FTSE100: 0, FTSE250: 1, SMALLCAP: 2}


def _in(*rows: tuple[int, str, str | None]) -> pd.DataFrame:
    """Spells of listing 7: ``(index_id, start, end)``."""
    return pd.DataFrame(
        {
            "index_id": [r[0] for r in rows],
            "listing_id": 7,
            "start_date": pd.to_datetime([r[1] for r in rows]),
            "end_date": pd.to_datetime(pd.Series([r[2] for r in rows], dtype="object")),
            "vendor_id": 1,
        }
    )


def _dates(out: pd.DataFrame) -> list[tuple[int, str, str | None]]:
    return [
        (int(i), pd.Timestamp(s).date().isoformat(), None if missing(e) else pd.Timestamp(e).date().isoformat())
        for i, s, e in zip(out["index_id"], out["start_date"], out["end_date"], strict=True)
    ]


def test_the_replay_ends_where_todays_lists_have_each_share() -> None:
    day = pd.Timestamp
    spells = pd.concat(
        [
            _in((FTSE250, "2020-03-23", None)).assign(listing_id=1),  # moved down with no event
            _in((SMALLCAP, "2018-06-18", None)).assign(listing_id=2),  # left for no index
            _in((SMALLCAP, "2010-06-21", "2026-04-17")).assign(listing_id=3),  # said to have left, and in the list
            _in((FTSE100, "2017-09-18", None)).assign(listing_id=4),  # as the list has it
            _in((SMALLCAP, "2017-09-18", None)).assign(listing_id=5),  # bought: its spell ends at its last trade
        ],
        ignore_index=True,
    )
    today = {(SMALLCAP, 1), (SMALLCAP, 3), (FTSE100, 4)}
    moves = moves_events_miss(spells, today, retired={5})
    assert moves == [
        Move(1, FTSE250, SMALLCAP, day("2020-03-23")),
        Move(2, SMALLCAP, None, day("2018-06-18")),
        Move(3, None, SMALLCAP, day("2026-04-17")),
    ]
    out = with_moves(spells, list(zip(moves, [day("2026-06-22"), day("2026-06-22"), moves[2].since], strict=True)))
    assert _dates(out[out["listing_id"] == 1]) == [
        (FTSE250, "2020-03-23", "2026-06-22"),
        (SMALLCAP, "2026-06-22", None),
    ]
    assert _dates(out[out["listing_id"] == 2]) == [(SMALLCAP, "2018-06-18", "2026-06-22")]
    assert _dates(out[out["listing_id"] == 3]) == [(SMALLCAP, "2010-06-21", None)]  # it never left
    assert not moves_events_miss(out, today, retired={5}) and len(out) == 6
    assert with_moves(spells, []) is spells


def test_a_member_today_with_no_event_does_not_hide_the_index_it_came_from() -> None:
    # C&C: in the FTSE 250 since 2019 by the events, in the SmallCap's list today with no event there
    spells = _in((FTSE250, "2019-12-23", None), (SMALLCAP, "2005-01-01", None))
    left = without_undated_joins(spells, "2005-01-01", {(SMALLCAP, 7)})
    assert _dates(left) == [(FTSE250, "2019-12-23", None)]
    # one that has been in its only index all along keeps its spell, and so does one an event dates
    alone = _in((SMALLCAP, "2005-01-01", None))
    assert without_undated_joins(alone, "2005-01-01", {(SMALLCAP, 7)}).equals(alone)
    dated = _in((FTSE100, "2023-09-18", None), (FTSE250, "2026-03-23", None))
    assert len(without_undated_joins(dated, "2005-01-01", {(FTSE250, 7)})) == 2


def test_a_member_since_the_start_that_leaves_unseen_keeps_its_history() -> None:
    spells = _in((FTSE100, "2017-09-18", None))
    out = with_first_members(spells, "2005-01-01", {(FTSE100, 7), (SMALLCAP, 8)})
    assert _dates(out[out["listing_id"] == 8]) == [(SMALLCAP, "2005-01-01", None)] and len(out) == 2
    assert with_first_members(spells, "2005-01-01", {(FTSE100, 7)}) is spells


def test_the_reviews_take_effect_on_the_monday_after_the_third_friday() -> None:
    day = pd.Timestamp
    assert review_days(day("2026-03-23"), day("2026-12-27")) == [
        day("2026-06-22"),
        day("2026-09-21"),
        day("2026-12-21"),
    ]
    assert review_days(day("2024-03-17"), day("2024-03-18")) == [day("2024-03-18")]  # the 1st was a Friday itself
    assert review_days(day("2026-12-21"), day("2026-12-27")) == []


def test_the_first_day_is_found_in_few_questions() -> None:
    days = review_days(pd.Timestamp("2000-01-01"), pd.Timestamp("2026-12-27"))
    asked: list[pd.Timestamp] = []

    def since(first: pd.Timestamp) -> pd.Timestamp | None:
        def holds(day: pd.Timestamp) -> bool:
            asked.append(day)
            return day >= first

        asked.clear()
        return first_day(days, holds)

    assert len(days) == 108
    assert since(days[-1]) == days[-1] and len(asked) == 2
    assert since(days[0]) == days[0] and len(asked) == 8  # there from the start
    assert since(days[61]) == days[61] and len(asked) <= 12
    assert since(pd.Timestamp("2027-01-01")) is None and len(asked) == 1
    assert first_day([], lambda d: True) is None


def test_an_inferred_start_follows_the_other_indices_the_listing_left() -> None:
    # Enterprise Inns: three leavers and no joiners, so the replay has it in all three since 2005
    spells = _in(
        (FTSE100, "2005-01-01", "2008-09-22"),
        (FTSE250, "2005-01-01", "2011-09-19"),
        (SMALLCAP, "2005-01-01", "2012-12-24"),
        (FTSE250, "2012-12-24", None),
    )
    out, counts = disjoint(spells, "2005-01-01", {(FTSE250, 7)}, PRIORITY)
    assert _dates(out) == [
        (FTSE100, "2005-01-01", "2008-09-22"),
        (FTSE250, "2008-09-22", "2011-09-19"),
        (FTSE250, "2012-12-24", None),
        (SMALLCAP, "2011-09-19", "2012-12-24"),
    ]
    assert counts == {"moved": 2, "halved": 0, "by_priority": 0}


def test_an_inferred_open_end_closes_when_the_listing_joins_another_index() -> None:
    # joined the SmallCap in 2010 with no leave event since, then joined the FTSE 250 (today's member) in 2015
    out, counts = disjoint(
        _in((SMALLCAP, "2010-03-22", None), (FTSE250, "2015-06-22", None)), "2005-01-01", {(FTSE250, 7)}, PRIORITY
    )
    assert _dates(out) == [(FTSE250, "2015-06-22", None), (SMALLCAP, "2010-03-22", "2015-06-22")]
    assert counts["by_priority"] == 0


def test_a_move_neither_event_dates_is_put_halfway() -> None:
    # Computacenter: joined the FTSE 250 in 2009 with no leave event, in the FTSE 100 today with no join event
    out, counts = disjoint(
        _in((FTSE100, "2005-01-01", None), (FTSE250, "2009-03-23", None), (SMALLCAP, "2007-06-18", "2009-03-23")),
        "2005-01-01",
        {(FTSE100, 7)},
        PRIORITY,
    )
    halfway = pd.Timestamp("2009-03-23") + pd.Timedelta(
        days=(pd.Timestamp.today().normalize() - pd.Timestamp("2009-03-23")).days // 2
    )
    assert _dates(out) == [
        (FTSE100, halfway.date().isoformat(), None),
        (FTSE250, "2009-03-23", halfway.date().isoformat()),
        (SMALLCAP, "2007-06-18", "2009-03-23"),
    ]
    assert counts["by_priority"] == 0 and counts["halved"] > 6000


def test_what_the_events_cannot_settle_goes_to_the_larger_index_and_is_counted() -> None:
    # 3i: a SmallCap leaver in 2011 with no joiner; the FTSE 250 spell beside it has both its events
    out, counts = disjoint(
        _in(
            (FTSE100, "2005-01-01", "2009-03-23"),
            (FTSE100, "2009-06-22", "2011-09-19"),
            (FTSE250, "2009-03-23", "2009-06-22"),
            (FTSE250, "2011-09-19", "2014-06-23"),
            (SMALLCAP, "2005-01-01", "2011-09-29"),
        ),
        "2005-01-01",
        set(),
        PRIORITY,
    )
    assert _dates(out) == [
        (FTSE100, "2005-01-01", "2009-03-23"),
        (FTSE100, "2009-06-22", "2011-09-19"),
        (FTSE250, "2009-03-23", "2009-06-22"),
        (FTSE250, "2011-09-19", "2014-06-23"),
    ]
    assert counts["by_priority"] == 10  # the SmallCap's last ten days, inside the FTSE 250 spell


def test_a_listing_in_one_index_and_a_member_today_are_left_alone() -> None:
    spells = _in((FTSE250, "2005-01-01", None))
    out, counts = disjoint(spells, "2005-01-01", {(FTSE250, 7)}, PRIORITY)
    assert _dates(out) == [(FTSE250, "2005-01-01", None)] and counts == {"moved": 0, "halved": 0, "by_priority": 0}


def test_a_spell_starting_after_the_last_trade_is_not_closed_before_it_starts() -> None:
    spells = _spells((1, "2024-12-02", None))
    out, closed = close_at_delisting(spells, pd.Series({1: pd.Timestamp("2024-11-21")}))
    assert missing(out["end_date"].iloc[0]) and closed == 0


# ---------------------------------------------------------------- indices derived by a rule (India)


def test_a_segment_keeps_its_members_within_the_buffer_and_fills_by_rank() -> None:
    segments = [("BIG", 2), ("MID", 2)]
    rank = pd.Series({1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
    first = assign_segments(rank, {}, segments, 0.5)
    assert first == {1: "BIG", 2: "BIG", 3: "MID", 4: "MID"}
    # 2 falls to rank 3 - inside BIG's buffer (2 x 1.5): it stays, and 3, now second, waits
    moved = assign_segments(pd.Series({1: 1, 3: 2, 2: 3, 4: 4, 5: 5}), first, segments, 0.5)
    assert moved[2] == "BIG" and moved[3] == "MID"
    # 2 falls to rank 5 - beyond BIG's reach (3): 3 takes its place; MID keeps 4 and fills by rank (5 before 2)
    fell = assign_segments(pd.Series({1: 1, 3: 2, 4: 3, 5: 4, 2: 5}), first, segments, 0.5)
    assert fell == {1: "BIG", 3: "BIG", 4: "MID", 5: "MID"}


def _market(days: pd.DatetimeIndex, sizes: dict[int, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = pd.DataFrame({lid: 10.0 for lid in sizes}, index=days)
    volume = pd.DataFrame({lid: 1000.0 for lid in sizes}, index=days)
    return close, volume


def test_the_rule_ranks_eligible_shares_by_free_float_value_each_month() -> None:
    days = pd.bdate_range("2015-01-01", "2015-12-31")
    sizes = {1: 300.0, 2: 200.0, 3: 100.0, 4: 50.0}
    close, volume = _market(days, sizes)
    close.loc[days[-60:], 4] = np.nan  # stopped trading in October: not eligible once a tenth of its days are missing
    month_ends = list(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    own = pd.DataFrame({lid: s for lid, s in sizes.items()}, index=pd.DatetimeIndex(month_ends))
    floated = own * 0.5
    floated[1] = 40.0  # most of company 1 is held by its promoters: by free float it is the smallest of the three
    rule = RankRule((("BIG", 1), ("SMALL", 2)), history_days=63)
    out = rank_segments(close, volume, own, floated, month_ends=month_ends, rule=rule)
    assert out["date"].min() == month_ends[2]  # the first month end with 63 days of history
    june = out[out["date"] == month_ends[5]].set_index("listing_id")
    assert june.loc[2, "index"] == "BIG" and june.loc[1, "rank"] == 3 and (june["basis"] == "float").all()
    december = out[out["date"] == month_ends[-1]]
    assert 4 not in set(december["listing_id"])


def test_a_month_without_enough_free_floats_ranks_everyone_by_full_value() -> None:
    days = pd.bdate_range("2015-01-01", "2015-06-30")
    sizes = {1: 300.0, 2: 200.0, 3: 100.0}
    close, volume = _market(days, sizes)
    month_ends = list(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    own = pd.DataFrame(sizes, index=pd.DatetimeIndex(month_ends))
    floated = own.assign(**{"1": np.nan}).drop(columns="1") * 0.5
    floated[1] = np.nan  # two thirds known: under the 90 % the rule asks for
    rule = RankRule((("ALL", 3),), history_days=63)
    out = rank_segments(close, volume, own, floated, month_ends=month_ends, rule=rule)
    assert (out["basis"] == "full").all() and set(out["listing_id"]) == {1, 2, 3}


def test_the_index_starts_the_first_month_its_share_counts_are_known() -> None:
    days = pd.bdate_range("2015-01-01", "2015-08-31")
    sizes = {1: 300.0, 2: 200.0, 3: 100.0}
    close, volume = _market(days, sizes)
    month_ends = list(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    own = pd.DataFrame(sizes, index=pd.DatetimeIndex(month_ends))
    own.loc[month_ends[:4], [2, 3]] = np.nan  # a build's first counts are dated its first month end, used the day after
    own.loc[month_ends[6], [2, 3]] = np.nan  # a later gap does not stop an index that has started
    rule = RankRule((("ALL", 3),), history_days=63)
    out = rank_segments(close, volume, own, own, month_ends=month_ends, rule=rule)
    assert out["date"].min() == month_ends[4]  # March has the history, but counts for a third of the eligible
    assert set(out.loc[out["date"] == month_ends[6], "listing_id"]) == {1}


def test_months_in_one_index_become_one_spell_ended_by_the_last_trade() -> None:
    ends = [pd.Timestamp(d) for d in ("2015-01-30", "2015-02-27", "2015-03-31", "2015-04-30")]
    assigned = pd.DataFrame(
        {
            "date": [ends[0], ends[1], ends[2], ends[3], ends[0], ends[1], ends[3]],
            "listing_id": [1, 1, 1, 1, 2, 2, 2],
            "index": ["BIG", "BIG", "MID", "MID", "MID", "MID", "MID"],
        }
    )
    spells = segment_spells(assigned, ends, pd.Series({2: pd.Timestamp("2015-05-12")}))
    one = spells[spells["listing_id"] == 1].set_index("index")
    assert one.loc["BIG", "start_date"] == pd.Timestamp("2015-01-31")  # the day after the month end
    assert one.loc["BIG", "end_date"] == pd.Timestamp("2015-04-01") and missing(one.loc["MID", "end_date"])
    two = spells[spells["listing_id"] == 2].sort_values("start_date")
    assert two["end_date"].iloc[0] == pd.Timestamp("2015-04-01")  # out at the March rebalance: a gap, a new spell
    assert two["end_date"].iloc[1] == pd.Timestamp("2015-05-13")  # the day after its last trade
