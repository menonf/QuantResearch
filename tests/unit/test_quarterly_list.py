from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from equity_research.strategies import quarterly_list as ql
from equity_research.strategies.qgarp import QGARP_WEIGHTS, REVISIONS_1_MTH

#: A hundred members, 1 the best: the best fifth is 1-20, the best 30 % is 1-30.
SCORE = pd.Series(np.arange(100.0, 0.0, -1.0), index=range(1, 101))
PRICE = pd.Series(100.0, index=range(1, 101))
NONE = pd.Series(dtype=int)


def _of(orders: pd.DataFrame, action: str) -> list[int]:
    return orders.loc[orders["action"] == action, "listing_id"].tolist()


def test_a_new_account_buys_the_best_names_in_equal_whole_shares() -> None:
    orders, account, cash = ql.make_orders(SCORE, PRICE, NONE, 10_050.0, names=10)
    assert _of(orders, "buy") == list(range(1, 11)) and account == 10_050.0
    buys = orders[orders["action"] == "buy"]
    assert buys["shares"].tolist() == [10] * 10  # 1,005 rupees a name, 100 a share
    assert cash == pytest.approx(10_050 - 10_000 - buys["charges"].sum()) and cash >= 0
    assert _of(orders, "reserve") == [11, 12, 13, 14, 15]  # the next in line, to replace one that cannot be bought


def test_the_charges_are_paid_from_the_account_never_borrowed() -> None:
    orders, _, cash = ql.make_orders(SCORE, PRICE, NONE, 10_000.0, names=10)
    bought = orders[orders["action"] == "buy"]
    assert len(bought) == 10 and set(bought["shares"]) == {9, 10}  # ten shares of each would leave nothing for them
    assert cash == pytest.approx(10_000 - bought["value"].sum() - bought["charges"].sum()) and cash >= 0


def test_a_holding_is_kept_until_it_leaves_the_best_thirty_percent() -> None:
    held = pd.Series({25: 10, 30: 10, 31: 10, 999: 10})  # 999 left the index: it has no score, but still a price
    price = pd.concat([PRICE, pd.Series({999: 50.0})])
    orders, account, _ = ql.make_orders(SCORE, price, held, 0.0, names=4)
    assert _of(orders, "keep") == [25, 30] and _of(orders, "sell") == [31, 999]
    assert _of(orders, "buy") == [1, 2]  # paid for by the sales alone
    assert account == 3_500.0
    notes = orders.set_index("listing_id")["note"]
    assert "out of the best 30%" in notes[31] and "no longer in the India 500" in notes[999]


def test_what_is_kept_is_not_traded_back_to_its_equal_share() -> None:
    held = pd.Series({1: 90, 2: 10})
    orders, _, _ = ql.make_orders(SCORE, PRICE, held, 0.0, names=2)
    assert _of(orders, "keep") == [1, 2] and not _of(orders, "sell") and not _of(orders, "buy")


def test_a_person_may_remove_a_name_and_the_next_takes_its_place() -> None:
    held = pd.Series({5: 10, 6: 10})
    out = {1: "pending_deal", 5: "data_error", 6: "cannot_trade"}
    orders, _, _ = ql.make_orders(SCORE, PRICE, held, 1_000.0, names=3, removed=out)
    assert _of(orders, "removed") == [1] and _of(orders, "sell") == [5]
    assert _of(orders, "keep") == [6]  # what cannot trade cannot be sold either
    assert _of(orders, "buy") == [2, 3]  # neither 1 nor 5 comes back
    with pytest.raises(ValueError, match="unknown reasons"):
        ql.make_orders(SCORE, PRICE, NONE, 1_000.0, removed={1: "I do not like it"})


def test_a_share_too_dear_or_not_traded_is_passed_over_and_said_so() -> None:
    price = PRICE.drop(2)
    price[1] = 5_000.0
    orders, _, _ = ql.make_orders(SCORE, price, NONE, 3_050.0, names=3)
    assert _of(orders, "passed over") == [1, 2] and _of(orders, "buy") == [3, 4, 5]
    notes = orders.set_index("listing_id")["note"]
    assert "one share costs more" in notes[1] and "did not trade" in notes[2]


def test_a_holding_without_a_price_is_sold_but_its_proceeds_are_not_spent() -> None:
    orders, account, cash = ql.make_orders(SCORE, PRICE.drop(90), pd.Series({90: 10}), 0.0, names=2)
    assert _of(orders, "sell") == [90] and not _of(orders, "buy")
    assert account == 0.0 and cash == 0.0


def test_charges_by_account() -> None:
    resident, nri = ql.ACCOUNTS["resident"], ql.ACCOUNTS["nri"]
    assert resident.buying(5_000.0) == pytest.approx(5.925)  # tax, stamp duty and fees; no brokerage
    assert resident.selling(5_000.0) == pytest.approx(5.175 + 15.34)  # and the depository's fee
    assert nri.buying(5_000.0) - resident.buying(5_000.0) == pytest.approx(25 * 1.18)  # 0.5 %...
    assert nri.buying(50_000.0) - resident.buying(50_000.0) == pytest.approx(50 * 1.18)  # ...or 50 rupees
    assert resident.buying(0.0) == resident.selling(0.0) == 0.0


def test_a_list_is_made_only_from_a_quarter_that_is_over_and_loaded() -> None:
    day = pd.Timestamp
    end = day("2026-12-31")
    assert ql.signal_end(day("2027-01-01 09:00"), end) == end
    assert ql.signal_end(day("2027-01-08"), day("2027-01-07")) == end  # a late start trades the same signal
    with pytest.raises(ql.NotReadyError, match="eqr refresh"):
        ql.signal_end(day("2027-01-01"), day("2026-12-22"))  # the refresh has not run, or a gate stopped it
    with pytest.raises(ql.NotReadyError, match="31 December 2026"):
        ql.signal_end(day("2026-12-26"), day("2026-12-22"))  # September's is too old; it says when the next is
    with pytest.raises(ql.NotReadyError, match="too long ago"):
        ql.signal_end(end, end)  # the quarter's last day is not over yet
    # 31 December 2028 is a Sunday: the Friday before is the quarter's last close
    assert ql.signal_end(day("2029-01-02"), day("2028-12-29")) == day("2028-12-31")


def test_holdings_are_read_from_the_brokers_symbols(tmp_path: Path) -> None:
    file = tmp_path / "holdings.csv"
    file.write_text('Ticker, Shares\n pnb ,35\nINFY,"1,004"\n', encoding="utf-8")
    assert ql.read_holdings(file).to_dict() == {"PNB": 35, "INFY": 1004}
    for wrong, why in (
        ("ticker,shares\nPNB,3.5\n", "whole number"),
        ("ticker,shares\nPNB,\n", "whole number"),
        ("ticker,shares\nPNB,3\npnb,4\n", "more than once"),
        ("symbol,quantity\nPNB,3\n", "needs the columns"),
    ):
        file.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match=why):
            ql.read_holdings(file)


def test_a_code_is_the_current_symbol_or_any_isin_and_an_unknown_one_is_refused() -> None:
    old, still = pd.Timestamp("2020-01-01"), pd.NaT
    codes = pd.DataFrame(
        [
            (1, "TICKER", "BAJAJAUTO", old),  # a renamed company's old symbol...
            (2, "TICKER", "BAJAJAUTO", still),  # ...now another's
            (1, "ISIN", "INE1OLD", old),
            (1, "ISIN", "INE1NEW", still),
            (3, "TICKER", "GONE", old),
        ],
        columns=["listing_id", "id_type", "value", "valid_to"],
    )
    assert ql.listings_of(codes, ["BAJAJAUTO", "INE1OLD"]) == {"BAJAJAUTO": 2, "INE1OLD": 1}
    with pytest.raises(ValueError, match="GONE"):
        ql.listings_of(codes, ["GONE"])
    with pytest.raises(ValueError, match="same share"):
        ql.listings_of(codes, ["INE1OLD", "INE1NEW"])
    assert ql.listings_of(codes, []) == {}


def test_a_demerger_is_flagged_and_a_split_or_an_old_one_is_not() -> None:
    day = pd.Timestamp("2026-12-22")
    actions = pd.DataFrame(
        [
            (1, "split", "2026-04-30", 2.66179),  # Vedanta's demerger, filed as a split
            (2, "split", "2026-03-20", 4.0),
            (3, "split", "2026-06-24", 5.999988),  # a true 6-for-1, as LSEG rounds it
            (4, "split", "2026-06-12", 1.333333),  # a 1:3 bonus
            (5, "spinoff", "2026-05-27", 1.006829),  # too small to matter
            (6, "spinoff", "2026-07-02", 1.170337),
            (7, "split", "2025-08-01", 2.09),  # its accounts have been its own for a year since
            (8, "split", "2026-12-30", 2.09),  # not yet
            (9, "cash_dividend", "2026-10-14", np.nan),
        ],
        columns=["listing_id", "action_type", "ex_date", "ratio"],
    )
    flags = ql.split_ups(actions, day)
    assert sorted(flags.index) == [1, 6] and "30 Apr 2026" in flags[1]
    assert ql.split_ups(actions.iloc[:0], day).empty


def test_a_price_that_jumped_with_no_split_on_file_is_flagged() -> None:
    closes = pd.DataFrame(
        [
            (1, "2026-12-22", 54_735.0),  # Bosch: one share became twenty, and it was not on file
            (1, "2026-12-23", 2_741.5),
            (2, "2026-10-01", 900.0),  # the same with the split on file, two days from the price's fall
            (2, "2026-10-05", 182.0),
            (3, "2026-10-01", 100.0),  # a bad day
            (3, "2026-10-02", 81.0),
            (4, "2025-06-02", 100.0),  # too long ago for the scores to read
            (4, "2025-06-03", 10.0),
            (5, "2026-10-01", 100.0),  # a bonus is on file, but the price fell far more
            (5, "2026-10-02", 10.0),
            (6, "2027-01-04", 100.0),  # not yet
            (6, "2027-01-05", 10.0),
        ],
        columns=["listing_id", "trade_date", "close"],
    )
    actions = pd.DataFrame(
        [
            (2, "split", "2026-10-03", 5.0),
            (5, "split", "2026-10-02", 2.0),
            (1, "cash_dividend", "2026-12-23", np.nan),
        ],
        columns=["listing_id", "action_type", "ex_date", "ratio"],
    )
    flags = ql.unfiled_jumps(closes, actions, pd.Timestamp("2027-01-01"))
    assert sorted(flags.index) == [1, 5]
    assert flags[1] == "CHECK: price went from 54,735.00 to 2,741.50 on 23 Dec 2026 with no split on file"
    assert len(ql.unfiled_jumps(closes, actions.iloc[:0], pd.Timestamp("2027-01-01"))) == 3
    assert ql.unfiled_jumps(closes.iloc[:0], actions, pd.Timestamp("2027-01-01")).empty


def test_the_list_is_the_tested_strategy_without_the_revisions_it_never_had() -> None:
    settings = ql.config()
    assert settings.universe == "IN500" and settings.rules == "gems-2026-11"
    assert dict(settings.qgarp_weights) == {n: w for n, w in QGARP_WEIGHTS if n != REVISIONS_1_MTH}


def test_the_page_says_what_to_do_and_marks_a_preview() -> None:
    orders, account, cash = ql.make_orders(SCORE, PRICE, pd.Series({5: 10, 50: 7}), 1_000.0, names=3)
    orders = orders.assign(
        ticker=[f"T{i}" for i in orders["listing_id"]], name="A company", isin="INE0", sector="Energy"
    )
    made = ql.QuarterlyList(orders, pd.Timestamp("2026-12-31"), pd.Timestamp("2027-01-01"), account, cash, names=3)
    page = ql.describe(made)
    assert page.index("SELL") < page.index("BUY") < page.index("KEEP")  # sales first: they pay for the purchases
    assert "31 December 2026" in page and "01 January 2027" in page and "3 names" in page
    assert "PREVIEW" not in page and "limit order" in page and "LOOK AT THESE FIRST" not in page
    doubtful = made.orders.assign(note=[f"{ql.CHECK}no split on file" if i == 5 else "" for i in orders["listing_id"]])
    warned = ql.describe(ql.QuarterlyList(doubtful, made.signal, made.priced, account, cash, names=3))
    assert warned.index("LOOK AT THESE FIRST (1)") < warned.index("T5 (keep)") < warned.index("SELL")
    preview = ql.describe(ql.QuarterlyList(orders, made.signal, made.priced, account, cash, names=3, preview=True))
    assert preview.startswith("PREVIEW") and "limit order" not in preview
