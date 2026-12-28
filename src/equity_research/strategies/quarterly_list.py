"""The quarter's orders for a small India QGARP account: what to sell, keep and buy, in whole shares.

    today = quarterly_list(ResearchCache(), cash=100_000)                       # a new account
    today = quarterly_list(cache, cash=1_200, holdings=read_holdings(path))     # the next quarter
    print(describe(today))

Notebook 3.5's book holds about 120 names, which an account of a lakh cannot buy: Indian shares trade whole, and the
account would have some 800 rupees a name. This is the same strategy held in fewer names, by rules fixed before the
first order (2026-12-26):

1. **the signal** is the last trading day of the calendar quarter: every member of the India 500 scored by notebook
   3.5's settings, except that analysts' revisions are left out - they are live only from November 2026, so the
   backtest never had them, and leaving an input out orders the names exactly as counting it as the middle does;
2. **sell** a holding once it is out of the best :data:`EXIT`, or no longer a member;
3. **buy** the best-scored names not held, from the best :data:`ENTER`, until the account holds :data:`NAMES`: each
   gets an equal share of the account, rounded down to whole shares. A name dearer than its share is passed over;
4. **what is kept is not traded back** to an equal weight: on a small account the charges cost more than it is worth;
5. **a person may only remove** a name, for one of :data:`REASONS`; the next-best name takes its place.

Nothing here writes to a database, places an order or registers a run: it reads the research cache. ``eqr refresh``
brings the cache up to date and stops before it when a quality gate fails, so prices that end before the quarter does
(:func:`signal_end`) mean the refresh has not run or did not pass - and no list is made from them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from equity_research.data.cache import ResearchCache
from equity_research.data.reads import corporate_actions, id_list
from equity_research.data.sectors import listing_sectors
from equity_research.strategies.markets import full_configs
from equity_research.strategies.qgarp import QGARP_WEIGHTS, REVISIONS_1_MTH, QgarpConfig, weighted_ranks
from equity_research.strategies.runs import snapshot

NAMES = 20
ENTER, EXIT = 0.20, 0.30
#: The exchange the account trades on, and the vendor whose closes size its orders (the backtest's).
EXCHANGE, PRICE_VENDOR = "XNSE", "refinitiv"
#: Why a person may take a name out (docs/ARCHITECTURE.md section 7): anything else would be another strategy.
REASONS: dict[str, str] = {
    "pending_deal": "a takeover, merger or delisting is under way",
    "restatement": "the accounts the score reads are being restated or doubted",
    "data_error": "the score rests on a figure that is wrong",
    "news_event": "news since the accounts that changes the company",
    "cannot_trade": "suspended, at its price limit or restricted by the exchange or the broker",
}
#: How old a signal may be: a week late cost the full book half a point a year, a quarter late is another strategy.
MAX_SIGNAL_AGE = pd.Timedelta(days=31)
#: Fewer NSE closes than this on a day are a holiday's stray prints, not a trading day.
MIN_CLOSES = 100
#: A demerger or rights issue is flagged when it cut the price by this factor or more (13 %), for as long as four
#: quarters of accounts from before it may still be in the score (they are published within three months).
SPLIT_UP_RATIO, SPLIT_UP_MONTHS = 1.15, pd.DateOffset(months=15)
#: A close this many times the last one, or so much less, is a split until shown otherwise: NSE lets most shares move
#: 20 % a day. The scores read a year of prices, so one is flagged for as long as a demerger is; a split on file this
#: near the day explains it.
UNFILED_JUMP, FILED_WITHIN = 1.25, pd.Timedelta(days=5)
#: How a note begins that a person must act on before trading.
CHECK = "CHECK: "
#: How many names to show after the last one bought, to take the place of one that cannot be.
RESERVES = 5
ORDER_COLUMNS = ["action", "listing_id", "rank", "price", "shares", "value", "charges", "note"]


class NotReadyError(RuntimeError):
    """No list can be made now; the message says what to do about it."""


@dataclass(frozen=True)
class Charges:
    """What a delivery order costs, in rupees, beside the price it gets (rates of December 2026: check the broker's).

    Transaction tax 0.1 % each way, exchange and regulator fees with their GST 0.0035 %, stamp duty 0.015 % on
    purchases, and the depository's flat fee for each holding sold.
    """

    brokerage: float = 0.0  # of the order's value
    brokerage_cap: float = 0.0  # rupees an order
    buy: float = 0.001185
    sell: float = 0.001035
    per_sale: float = 15.34
    gst: float = 0.18  # on the brokerage

    def _broker(self, value: float) -> float:
        return min(self.brokerage * value, self.brokerage_cap) * (1 + self.gst)

    def buying(self, value: float) -> float:
        """The charges on buying ``value`` rupees of one share."""
        return self.buy * value + self._broker(value) if value > 0 else 0.0

    def selling(self, value: float) -> float:
        """The charges on selling ``value`` rupees of one share."""
        return self.sell * value + self._broker(value) + self.per_sale if value > 0 else 0.0


#: A resident's account pays no brokerage on delivery orders at a discount broker; a non-resident's (NRO, non-PIS)
#: pays 0.5 % or 50 rupees an order, whichever is lower.
ACCOUNTS: dict[str, Charges] = {
    "resident": Charges(),
    "nri": Charges(brokerage=0.005, brokerage_cap=50.0),
}


@dataclass(frozen=True)
class QuarterlyList:
    """The orders of one quarter, and what they were made from."""

    #: one row per name (:data:`ORDER_COLUMNS`, then ticker, name, isin, sector): sell, keep, buy, removed, passed
    #: over, reserve
    orders: pd.DataFrame
    signal: pd.Timestamp
    priced: pd.Timestamp
    account: float
    cash_after: float
    names: int
    #: made for a day the user named rather than the quarter's end: to look at, not to trade
    preview: bool = False


# ---------------------------------------------------------------- the rules (pure)


def signal_end(today: pd.Timestamp, last_close: pd.Timestamp) -> pd.Timestamp:
    """The quarter end whose list ``today`` should trade, or :class:`NotReadyError` saying what is missing.

    The quarter must be over, not long over, and its last trading day loaded: a close after the quarter's end proves
    it, or one on its last weekday (when that is a holiday, the next day's close is needed to tell).
    """
    today = today.normalize()
    end = (today - pd.offsets.QuarterEnd(1)).normalize()
    following = end + pd.offsets.QuarterEnd(1)
    if today - end > MAX_SIGNAL_AGE:
        raise NotReadyError(
            f"The last quarter ended on {end:%d %B %Y}, too long ago to trade on. The next list is made after the "
            f"close of {following:%d %B %Y}. To look at one before then, name a day: --on {last_close:%Y-%m-%d}."
        )
    if last_close < pd.offsets.BDay().rollback(end):
        raise NotReadyError(
            f"The prices here end on {last_close:%d %B %Y}, before the quarter did ({end:%d %B %Y}). Run `eqr refresh` "
            "with LSEG Workspace open. If it stopped at a failed check, that has to be put right first."
        )
    return end


def _place(score: pd.Series) -> pd.DataFrame:
    """``listing_id`` x ``[rank, best]``, best first: the place (1 = best) and the share of names at least as good."""
    ranked = score.dropna().sort_index().sort_values(ascending=False, kind="stable")
    return pd.DataFrame(
        {"rank": np.arange(1, len(ranked) + 1), "best": ranked.rank(ascending=False, pct=True)}, index=ranked.index
    )


def _why_sold(i: int, best: pd.Series, reason: str | None) -> str | None:
    """Why holding ``i`` is sold; ``None`` when it is kept. One that cannot trade cannot be sold."""
    if reason == "cannot_trade":
        return None
    if reason is not None:
        return f"removed: {reason}"
    if i not in best.index:
        return "no longer in the India 500, or no score"
    return f"out of the best {EXIT:.0%}" if best[i] > EXIT else None


def make_orders(
    score: pd.Series,
    price: pd.Series,
    held: pd.Series,
    cash: float,
    *,
    names: int = NAMES,
    charges: Charges = ACCOUNTS["resident"],
    removed: Mapping[int, str] | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """``(orders, account, cash_after)`` by the rules of the module docstring.

    ``score``: every member's, higher is better; ``price``: the latest close of each share that traded that day;
    ``held``: shares per listing; ``cash``: rupees not invested; ``removed``: listing -> one of :data:`REASONS`. A
    holding that ``cannot_trade`` is kept (it cannot be sold); one removed for any other reason is sold.
    """
    if names < 1 or cash < 0:
        raise ValueError("a book needs at least one name, and its cash cannot be below zero")
    out = dict(removed or {})
    unknown = sorted(set(out.values()) - set(REASONS))
    if unknown:
        raise ValueError(f"unknown reasons {unknown}; choose from {list(REASONS)}")
    place = _place(score)
    price = price[price > 0]
    held = held[held > 0]
    account = cash + float((held * price.reindex(held.index).fillna(0.0)).sum())
    kept, cash = _settle_held(held, place["best"], price, cash, charges=charges, out=out)
    wanted = [int(i) for i in place.index[place["best"] <= ENTER] if i not in held.index]
    free = max(names - sum(row["action"] == "keep" for row in kept), 0)
    bought, cash = _fill(wanted, price, cash, equal=account / names, free=free, charges=charges, out=out)
    orders = pd.DataFrame([*kept, *bought], columns=[c for c in ORDER_COLUMNS if c not in {"rank", "price", "value"}])
    orders["rank"] = place["rank"].reindex(orders["listing_id"]).to_numpy()
    orders["price"] = price.reindex(orders["listing_id"]).to_numpy()
    orders["value"] = orders["shares"] * orders["price"]
    return orders[ORDER_COLUMNS], account, cash


def _order(action: str, i: int, shares: int = 0, charges: float = 0.0, note: str = "") -> dict[str, object]:
    return {"action": action, "listing_id": i, "shares": shares, "charges": charges, "note": note}


def _settle_held(
    held: pd.Series, best: pd.Series, price: pd.Series, cash: float, *, charges: Charges, out: Mapping[int, str]
) -> tuple[list[dict[str, object]], float]:
    """Each holding sold or kept, and the cash once the sales are paid for."""
    rows = []
    for i, shares in zip(held.index.astype(int), held.astype(int), strict=True):
        why = _why_sold(i, best, out.get(i))
        if why is None:
            rows.append(_order("keep", i, shares, note="cannot trade: kept" if i in out else ""))
        elif i not in price.index:  # nothing to size its proceeds by, so none are spent
            rows.append(_order("sell", i, shares, note=f"{why}; no price that day: proceeds not counted"))
        else:
            value = float(shares * price[i])
            cost = charges.selling(value)
            cash += value - cost
            rows.append(_order("sell", i, shares, cost, why))
    return rows, max(cash, 0.0)


def _fill(
    wanted: list[int],
    price: pd.Series,
    cash: float,
    *,
    equal: float,
    free: int,
    charges: Charges,
    out: Mapping[int, str],
) -> tuple[list[dict[str, object]], float]:
    """The ``free`` places filled from ``wanted`` (best first), then :data:`RESERVES` more; and the cash left.

    A place is worth the equal share of the account, or an equal part of the cash when there is less of it (what is
    kept has grown past its share).
    """
    rows: list[dict[str, object]] = []
    reserves = 0
    for i in wanted:
        if not free and reserves == RESERVES:
            break
        if i in out:
            rows.append(_order("removed", i, note=out[i]))
            continue
        if i not in price.index:
            rows.append(_order("passed over", i, note="did not trade that day"))
            continue
        room = min(equal, cash / free) if free else equal
        shares = int(room // price[i])
        while free and shares and shares * price[i] + charges.buying(float(shares * price[i])) > cash:
            shares -= 1  # the last place must leave the charges their money
        if not shares:
            rows.append(_order("passed over", i, note=f"one share costs more than its {room:,.0f} rupees"))
            continue
        value = float(shares * price[i])
        rows.append(_order("buy" if free else "reserve", i, shares, charges.buying(value)))
        if free:
            cash -= value + charges.buying(value)
            free -= 1
        else:
            reserves += 1
    return rows, cash


def split_ups(actions: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """``listing_id -> note``: shares whose price was cut by a demerger or a large rights issue shortly before ``day``.

    After a demerger the trailing accounts still hold the business that left while the price does not, so the company
    scores as cheap when it may not be (Vedanta, 30 April 2026: the price fell 65 % and it ranked among the best
    until its new accounts filled a year). The score is left as tested; a person looks, and removes the name for
    ``data_error`` if its accounts are the old company's.

    LSEG files a demerger as a split or a spin-off with the factor the price fell by. A real split or bonus is a ratio
    of small whole numbers (2, 5, 1.5); a demerger is not (2.66179).
    """
    ex = pd.to_datetime(actions["ex_date"])
    ratio = actions["ratio"].astype(float)
    whole = [r > 0 and abs(float(Fraction(r).limit_denominator(10)) / r - 1) < 1e-4 for r in ratio.fillna(0.0)]
    odd = (actions["action_type"] == "spinoff") | ((actions["action_type"] == "split") & ~np.array(whole, dtype=bool))
    recent = (ex > day - SPLIT_UP_MONTHS) & (ex <= day)
    hit = actions.assign(ex=ex)[odd & recent & (ratio >= SPLIT_UP_RATIO)].sort_values("ex", kind="stable")
    hit = hit.drop_duplicates("listing_id", keep="last").set_index("listing_id")
    return pd.Series(
        [f"{CHECK}demerger or rights issue {d:%d %b %Y}, accounts may be the old company's" for d in hit["ex"]],
        index=hit.index,
        dtype=object,
    )


def unfiled_jumps(closes: pd.DataFrame, actions: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """``listing_id -> note``: shares whose price jumped in a day shortly before ``day`` with no split on file.

    Until its split is on file, a share cut into 20 looks 20 times cheaper than it is: Bosch, on 23 December 2026,
    went from 251st to 9th, as our requests did not reach the split. The score is left as it is; a person looks, and
    removes the name for ``data_error`` when it was a split.

    ``closes``: ``[listing_id, trade_date, close]``, unadjusted. A share's largest jump is the one named.
    """
    c = closes.assign(on=pd.to_datetime(closes["trade_date"])).sort_values(["listing_id", "on"])
    c = c.assign(before=c.groupby("listing_id")["close"].shift())
    c = c.assign(move=np.log(c["close"] / c["before"]))[(c["on"] > day - SPLIT_UP_MONTHS) & (c["on"] <= day)]
    jumped = c[c["move"].abs() > np.log(UNFILED_JUMP)]
    filed = actions[actions["action_type"].isin(["split", "spinoff"]) & (actions["ratio"].astype(float) > 0)]
    near = jumped.reset_index(names="jump").merge(
        filed.assign(ex=pd.to_datetime(filed["ex_date"]), size=np.log(filed["ratio"].astype(float)))[
            ["listing_id", "ex", "size"]
        ],
        on="listing_id",
    )
    near = near[(near["ex"] - near["on"]).abs() <= FILED_WITHIN]
    left = jumped["move"].add(near.groupby("jump")["size"].sum(), fill_value=0.0).loc[jumped.index].abs()
    hit = jumped.assign(left=left)[left > np.log(UNFILED_JUMP)].sort_values("left", ascending=False, kind="stable")
    hit = hit.drop_duplicates("listing_id").set_index("listing_id")
    return pd.Series(
        [
            f"{CHECK}price went from {b:,.2f} to {n:,.2f} on {d:%d %b %Y} with no split on file"
            for b, n, d in zip(hit["before"], hit["close"], hit["on"], strict=True)
        ],
        index=hit.index,
        dtype=object,
    )


# ---------------------------------------------------------------- reading the holdings and the cache


def read_holdings(path: Path) -> pd.Series:
    """``code -> shares`` from a CSV with the columns ``ticker`` (the NSE symbol, or the ISIN) and ``shares``."""
    table = pd.read_csv(path, dtype=str, skipinitialspace=True).rename(columns=lambda c: str(c).strip().lower())
    if not {"ticker", "shares"} <= set(table.columns):
        raise ValueError(f"{path} needs the columns ticker and shares; it has {list(table.columns)}")
    table = table.dropna(how="all")
    codes = table["ticker"].fillna("").str.strip().str.upper()
    shares = pd.to_numeric(table["shares"].str.replace(",", "", regex=False), errors="coerce")
    wrong = table[(codes == "") | shares.isna() | (shares < 0) | (shares % 1 != 0)]
    if len(wrong):
        raise ValueError(
            f"{path}: every row needs a ticker and a whole number of shares; look at {wrong.to_dict('records')}"
        )
    if codes.duplicated().any():
        raise ValueError(f"{path} names {sorted(codes[codes.duplicated()].unique())} more than once")
    return pd.Series(shares.astype(int).to_numpy(), index=pd.Index(codes, name="ticker"), name="shares")


def listings_of(codes: pd.DataFrame, wanted: list[str]) -> dict[str, int]:
    """``{code: listing_id}`` for NSE symbols and ISINs, from ``codes`` (``[listing_id, id_type, value, valid_to]``).

    A symbol must be the share's current one (NSE gives a renamed company's old symbol to another); an ISIN may be an
    old one, which only ever meant one company. A code nothing answers to is refused: a holding left out quietly
    would be bought again.
    """
    usable = codes[(codes["id_type"] == "ISIN") | codes["valid_to"].isna()]
    found: dict[str, int] = {}
    wrong = []
    for code in wanted:
        ids = usable.loc[usable["value"] == code, "listing_id"].unique()
        if len(ids) == 1:
            found[code] = int(ids[0])
        else:
            wrong.append(code)
    if wrong:
        raise ValueError(f"no single NSE share answers to {wrong}: check the spelling, or give the ISIN instead")
    twice = pd.Series(found).duplicated(keep=False)
    if twice.any():
        raise ValueError(f"{sorted(twice.index[twice])} are the same share: give it one row")
    return found


def config() -> QgarpConfig:
    """Notebook 3.5's settings for India without analysts' revisions (rule 1 of the module docstring)."""
    tested = full_configs("India")["3.5 QGARP"]
    assert isinstance(tested, QgarpConfig)
    return replace(tested, qgarp_weights=tuple((n, w) for n, w in QGARP_WEIGHTS if n != REVISIONS_1_MTH))


def _codes(cache: ResearchCache) -> pd.DataFrame:
    return cache.query(
        "SELECT i.entity_id AS listing_id, i.id_type, i.value, i.valid_from, i.valid_to FROM core.identifier i "
        "JOIN core.listing l ON l.listing_id = i.entity_id "
        "WHERE i.entity_type = 'listing' AND i.id_type IN ('TICKER', 'ISIN') AND l.exchange_mic = ?",
        [EXCHANGE],
    )


def _closes_on(cache: ResearchCache, day: pd.Timestamp | None) -> tuple[pd.Timestamp, pd.Series]:
    """The last trading day up to ``day`` (the newest by default) and every NSE share's close on it, unadjusted."""
    until = pd.Timestamp.max.normalize() if day is None else day
    source = "FROM equity.price_bar b JOIN core.listing l USING (listing_id) WHERE l.exchange_mic = ? AND b.vendor = ?"
    days = cache.query(
        f"SELECT b.trade_date {source} AND b.trade_date <= ? GROUP BY 1 HAVING count(*) >= {MIN_CLOSES} "
        "ORDER BY 1 DESC LIMIT 1",
        [EXCHANGE, PRICE_VENDOR, until.date()],
    )
    if days.empty:
        raise NotReadyError("There are no Indian prices in the research cache. Run `eqr refresh` first.")
    last = pd.Timestamp(days["trade_date"].iloc[0])
    bars = cache.query(
        f"SELECT b.listing_id, b.close {source} AND b.trade_date = ?", [EXCHANGE, PRICE_VENDOR, last.date()]
    )
    return last, bars.set_index("listing_id")["close"].astype(float)


def quarterly_list(
    cache: ResearchCache,
    *,
    cash: float,
    holdings: pd.Series | None = None,
    names: int = NAMES,
    account: str = "resident",
    removed: Mapping[str, str] | None = None,
    on: str | pd.Timestamp | None = None,
    today: pd.Timestamp | None = None,
) -> QuarterlyList:
    """This quarter's orders for an account of ``cash`` and ``holdings`` (:func:`read_holdings`).

    ``removed``: ticker or ISIN -> reason. ``on`` scores the names on that day instead of the quarter's end: a
    preview, with that day's prices. Otherwise the orders are sized by the newest close, not the signal day's.
    """
    named = pd.Timestamp(on).normalize() if on is not None else None
    priced_on, price = _closes_on(cache, named)
    end = named if named is not None else signal_end(today or pd.Timestamp.today(), priced_on)
    codes = _codes(cache)
    held = holdings if holdings is not None else pd.Series(dtype=int)
    asked = {code.strip().upper(): reason for code, reason in (removed or {}).items()}
    ids = listings_of(codes, [str(c) for c in held.index])
    taken_out = {i: asked[c] for c, i in listings_of(codes, list(asked)).items()}

    scored = snapshot(cache, config(), on=end)
    settings = config()
    total = weighted_ranks(
        scored.parts,
        pd.Series(scored.day, index=scored.parts.index),
        weights=settings.qgarp_weights,
        fix_revisions_direction=settings.fix_revisions_direction,
    )
    orders, worth, left = make_orders(
        -total,
        price,
        pd.Series(held.to_numpy(), index=[ids[str(c)] for c in held.index], dtype=int),
        cash,
        names=names,
        charges=ACCOUNTS[account],
        removed=taken_out,
    )
    return QuarterlyList(
        orders=_described(cache, codes, orders, scored.day, priced_on),
        signal=scored.day,
        priced=priced_on,
        account=worth,
        cash_after=left,
        names=names,
        preview=named is not None,
    )


def _described(
    cache: ResearchCache, codes: pd.DataFrame, orders: pd.DataFrame, day: pd.Timestamp, priced: pd.Timestamp
) -> pd.DataFrame:
    """``orders`` with each share's current symbol, name, ISIN and sector: an order is checked by its ISIN.

    What a person must look at first joins its note: :func:`split_ups`, and :func:`unfiled_jumps` to the day ``priced``.
    """
    listed = pd.Index(orders["listing_id"])
    current = (
        codes[codes["valid_to"].isna()]
        .sort_values("valid_from")
        .drop_duplicates(["listing_id", "id_type"], keep="last")
    )
    by_type = {kind: g.set_index("listing_id")["value"] for kind, g in current.groupby("id_type")}
    name = cache.query(f"SELECT listing_id, name FROM core.listing WHERE listing_id IN ({id_list(listed)})")
    empty = pd.Series(dtype=object)
    actions = corporate_actions(cache, listed)
    actions = actions[actions["vendor"] == PRICE_VENDOR]
    closes = cache.query(
        f"SELECT listing_id, trade_date, close FROM equity.price_bar WHERE listing_id IN ({id_list(listed)}) "
        "AND vendor = ? AND trade_date > ?",
        [PRICE_VENDOR, (day - SPLIT_UP_MONTHS - pd.DateOffset(months=1)).date()],
    )
    demerged = split_ups(actions, day).reindex(listed)
    jumped = unfiled_jumps(closes, actions, priced).reindex(listed)
    kept = orders["action"].isin(["buy", "keep", "reserve"])  # an old company's accounts do not matter to a sale
    looked_at = kept | (orders["action"] == "sell")  # a missing split does: the holding is worth many times more
    notes = [
        "; ".join(str(part) for part in (note, d if k else None, j if s else None) if part and pd.notna(part))
        for note, d, j, k, s in zip(orders["note"], demerged, jumped, kept, looked_at, strict=True)
    ]
    return orders.assign(
        note=notes,
        ticker=by_type.get("TICKER", empty).reindex(listed).to_numpy(),
        name=name.set_index("listing_id")["name"].reindex(listed).to_numpy(),
        isin=by_type.get("ISIN", empty).reindex(listed).to_numpy(),
        sector=listing_sectors(cache, listed, day).reindex(listed).to_numpy(),
    )


# ---------------------------------------------------------------- the page


SECTIONS = (
    ("sell", "SELL - all the shares held, before buying"),
    ("buy", "BUY"),
    ("keep", "KEEP - no order"),
    ("reserve", "NEXT IN LINE - only to replace a name above that cannot be bought"),
    ("removed", "REMOVED BY YOU"),
    ("passed over", "PASSED OVER"),
)


def describe(made: QuarterlyList) -> str:
    """The list as a page of text, for the person who places the orders."""
    o = made.orders
    lines = []
    if made.preview:
        lines += ["PREVIEW - made for a day you named, not for the quarter's end. Do not trade it.", ""]
    lines += [
        f"India QGARP, {made.names} names: scored at the close of {made.signal:%d %B %Y}, "
        f"priced at the close of {made.priced:%d %B %Y}",
        f"The account is worth Rs {made.account:,.0f}, so an equal share is Rs {made.account / made.names:,.0f}.",
    ]
    doubtful = o[o["note"].str.contains(CHECK, regex=False)]
    if len(doubtful):
        lines += ["", f"LOOK AT THESE FIRST ({len(doubtful)}) - the figures behind their score may be wrong"]
        lines += [
            f"  {ticker} ({action}): {note}"
            for ticker, action, note in zip(doubtful["ticker"], doubtful["action"], doubtful["note"], strict=True)
        ]
        lines += [
            "If one is, run this again with --remove TICKER=data_error: the next name takes its place. If a holding",
            "was split, first put its new number of shares in your file; a holding removed for data_error is sold.",
        ]
    for action, title in SECTIONS:
        rows = o[o["action"] == action]
        if rows.empty:
            continue
        lines += ["", f"{title} ({len(rows)})"]
        shown = pd.DataFrame(
            {
                "ticker": rows["ticker"].fillna("?"),
                "name": rows["name"].fillna("?").str.slice(0, 34),
                "ISIN": rows["isin"].fillna("?"),
                "sector": rows["sector"].fillna("?"),
                "rank": rows["rank"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
                "close": rows["price"].map(lambda v: "-" if pd.isna(v) else f"{v:,.2f}"),
                "shares": rows["shares"].map(lambda v: f"{v:,}" if v else "-"),
                "rupees": [
                    f"{v:,.0f}" if s and pd.notna(v) else "-"
                    for v, s in zip(rows["value"], rows["shares"], strict=True)
                ],
                "note": rows["note"],
            }
        )
        lines.append(shown.to_string(index=False))
    traded = o[o["action"].isin(["sell", "buy"])]
    held = int(o["action"].isin(["keep", "buy"]).sum())
    lines += [
        "",
        f"After these orders: {held} names, about Rs {made.cash_after:,.0f} in cash; charges about "
        f"Rs {traded['charges'].sum():,.0f}, before tax on any gains.",
    ]
    if held < made.names:
        lines.append(f"Only {held} of {made.names} places could be filled: the rest stays in cash.")
    if not made.preview:
        lines += [
            "Before each order: match the ISIN, use a limit order near the last price, and check the share is not "
            "suspended,",
            "under exchange surveillance (ASM / GSM) or in a takeover. If one is, run this again with --remove, so the "
            "reason is kept.",
        ]
    return "\n".join(lines)
