"""What trading in each segment costs: an all-in assumption that covers the broker's commission."""

from __future__ import annotations

from equity_research.ingest import reference as ref

#: Interactive Brokers' fixed commission in basis points (read 2026-11-12): $0.005 a share at the segments' median
#: share prices of 2024 in New York; 0.05 % of the trade in London.
#: India's brokerage is taken as London's 0.05 %; its securities transaction tax (0.1 % of each side, a tax, not a
#: commission) comes on top - on our rule's segments and on the Nifty 500's cost tiers alike.
INDIA = ("IN100", "INMID150", "INSMALL250", "N500LARGE", "N500MID", "N500SMALL")
IBKR_BPS = {
    "SP500": 0.5,
    "SP400": 0.75,
    "SP600": 1.5,
    "FTSE100": 5.0,
    "FTSE250": 5.0,
    "FTSESC": 5.0,
    **dict.fromkeys(INDIA, 5.0),
}
TRANSACTION_TAX_BPS = dict.fromkeys(INDIA, 10.0)


def test_each_segments_cost_covers_the_brokers_commission_with_room_for_the_spread() -> None:
    components = {c.index: c for u in ref.UNIVERSES for c in u.components}
    assert set(components) == set(IBKR_BPS)
    for index, c in components.items():
        # the commission is at most half of the all-in cost beside the taxes on every trade
        assert c.cost_bps >= TRANSACTION_TAX_BPS.get(index, 0.0) + 2 * IBKR_BPS[index], index


def test_smaller_companies_cost_more_to_trade_and_to_borrow() -> None:
    for large, mid, small in (
        (ref.LARGE, ref.MID, ref.SMALL),
        (ref.UK_LARGE, ref.UK_MID, ref.UK_SMALL),
        (ref.IN_LARGE, ref.IN_MID, ref.IN_SMALL),
    ):
        assert large.cost_bps < mid.cost_bps < small.cost_bps
        assert large.borrow_bps < mid.borrow_bps < small.borrow_bps


def test_the_nifty_500s_tiers_cost_what_the_india_500s_segments_of_the_same_size_cost() -> None:
    for tier, segment in ((ref.NSE_LARGE, ref.IN_LARGE), (ref.NSE_MID, ref.IN_MID), (ref.NSE_SMALL, ref.IN_SMALL)):
        assert (tier.cost_bps, tier.borrow_bps, tier.priority) == (
            segment.cost_bps,
            segment.borrow_bps,
            segment.priority,
        )
    assert [code for code, _ in ref.NSE_TIERS] == ["N500LARGE", "N500MID", "N500SMALL"]
    assert sum(n for _, n in ref.NSE_TIERS if n is not None) == 250  # the rest: every member left


def test_indias_indices_are_the_rules_segments_and_its_universes_name_their_levels() -> None:
    assert [code for code, _ in ref.IN_RULE.segments] == ["IN100", "INMID150", "INSMALL250"]
    assert ref.IN_RULE.size == 500
    indices = {i.code: i for i in ref.INDEXES}
    assert all(indices[code].country == "IN" and indices[code].currency == "INR" for code, _ in ref.IN_RULE.segments)
    assert ("RIC", ".NIF500TRI") in ref.level_codes("IN") and ("RIC", ".NIF500TRI") not in ref.level_codes("GB")
