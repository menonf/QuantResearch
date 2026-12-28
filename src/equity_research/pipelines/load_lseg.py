"""Load everything LSEG supplies, from nothing or as a daily top-up - and resume where LSEG's daily limit stopped it.

    report = load_lseg(engine)                       # the whole history from START (several days within LSEG limits)
    report = load_lseg(engine, since=date(2026, 10, 1))   # a refresh: only what changed since then
    report = load_lseg(engine, market="UK")          # London: the FTSE 100, 250 and SmallCap (:data:`MARKETS`)
    report = load_lseg(engine, market="IN")          # India: NSE's shares, the universe derived by our rule

Steps, in dependency order (each later step needs the listings of the first):

1. ``universe`` - today's members and every joiner / leaver of the S&P 500, 400 and 600 since ``start``; the
   listings - one per share line: RICs with the same ISIN are one security whose code changed
   (:func:`~equity_research.ingest.vendors.refinitiv.normalize.share_lines`), so they share a listing and its
   history, and a share that leaves the market keeps its own (:meth:`LsegLoad._follow_retired`) - their companies
   and codes (ISIN, CUSIP, SEDOL, ticker, every RIC), today's GICS sector; our indices and universes
   (:mod:`equity_research.ingest.reference`); membership, whose open spells are today's member lists
   (:meth:`LsegLoad._as_listed_today`: LSEG's events miss whole reviews).
2. ``prices`` - unadjusted daily closes and volumes, in 11-year windows (LSEG counts one request per RIC per
   window), for every listing from 400 days before it joined an index (momentum needs a year of history) until it
   left; index levels for the whole span. A refresh asks its few days by ``get_data`` instead: one request per
   call of 50 RICs, where histories would cost one per RIC - ~50 requests a day rather than ~1,600; a share whose
   closes no longer equal the stored ones (they come adjusted for a split or special dividend since) is asked by
   history. A build then
   replays step 1 from the raw zone (no requests): only now are there first trades to start its spells on.
3. ``actions`` - dividends; splits (confirmed by the price, else by the share count) and spin-offs. A build replays
   it after step 4 (no requests), when there are share counts to confirm a split by.
4. ``shares`` - monthly share counts per share class, and the free float.
5. ``statements`` - quarterly statements and the day each quarter was first announced.
``fx`` (London, India) - after ``actions``: the daily exchange rates of every currency the market's dividends are
   declared in, as ``fx`` listings (one unit of the currency, in US dollars) - research converts such dividends on
   their ex-date.
``quotes`` (London) - after ``shares``: each bar's currency: some lines change the currency they are quoted in, which
   LSEG's histories do not say (:func:`~.normalize.quote_currencies`); the share counts tell a consolidation LSEG has
   no action for from such a change.
6. ``annuals`` - yearly statement items LSEG answers only one field at a time (cash flows, depreciation, inventories,
   unusual items, bank items: ``fields.ANNUAL_ITEMS``), dated by the fiscal year's announcement from step 5.

``discover`` (India) - before ``universe``: LSEG has no Indian index membership, so the listings come from a screen of
   the exchange and a search of its retired RICs; the candidates are the largest companies at any month end.
``members`` (India) - last: the universe derived from the prices, share counts and floats just loaded
   (:func:`~equity_research.ingest.membership.rank_segments`), stored under vendor ``repository``.

A refresh asks every share for its last weeks - and a share that has just joined an index for all a build would have
asked it (:meth:`LsegLoad.asks`, :meth:`LsegLoad._history_missing`), so it is held like any other member.

A load covers one market (:class:`Market`): the US (the S&P indices), London (the FTSE UK indices: official closes in
pence, half-yearly statements as first reported in pounds) or India (NSE: official closes in rupees, quarters as first
reported). Only the US has an ``annuals`` step: the others' statements carry those items.
Each market's requests name only its own listings, so loading one never changes the other's request descriptions.

Every request is landed in the raw zone under a description of exactly what was asked (dataset, fields, parameters,
RICs). A request already landed is read back, not asked again - so after :class:`ThrottledError` (LSEG's daily
limit) or :class:`RunawayRequestError` (a request LSEG left unanswered twice), running the load again continues where
it stopped. :mod:`~equity_research.pipelines.probe_lseg` asks first whether LSEG still answers what a load relies on.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Connection, Engine

from equity_research.data import schema
from equity_research.data.panels import latest_counts
from equity_research.ingest.classification import record as record_classification
from equity_research.ingest.membership import (
    Move,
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
from equity_research.ingest.reference import IN_RULE, INDEXES, RULE_VERSION, level_codes, write_reference
from equity_research.ingest.vendors.refinitiv import VENDOR, rics
from equity_research.ingest.vendors.refinitiv import fields as f
from equity_research.ingest.vendors.refinitiv import normalize as norm
from equity_research.ingest.vendors.refinitiv.client import (
    LsegClient,
    RequestShapeError,
    RunawayRequestError,
    ThrottledError,
)
from equity_research.quality.checks import CUT_SHORT
from research_core.data import ops
from research_core.data.calendars import rebalance_dates, trading_days
from research_core.data.db import schema as core_schema
from research_core.data.db.schema import vendor_id
from research_core.data.db.upsert import UpsertResult, stacked, upsert
from research_core.data.identity import OPEN_START, add_identifiers, anchor_map, ensure_listings, merge_listings
from research_core.data.raw_store import dataset_batches, find_batch, get_batch, land_frame, mark, read_frame, status

log = logging.getLogger(__name__)

#: The first day a build asks for. LSEG answers members, prices (London's official closes too), actions, statements,
#: estimates and exchange rates from January 2000 - but its S&P 400 and 600 histories begin 2001-07-20 and 2001-01-16
#: (all their members "join" that day): before then the S&P 1500 is the S&P 500 alone (checked live 2026-11-15).
START = "2000-01-01"
#: A listing is retired when every RIC it ever had is retired (a renamed share line keeps its old RIC as an alias and
#: is still live).
RETIRED_LISTINGS = """
    SELECT l.listing_id FROM core.listing l
    WHERE EXISTS (SELECT 1 FROM core.identifier i WHERE i.entity_type = 'listing' AND i.entity_id = l.listing_id
                  AND i.id_type = 'RIC' AND CHARINDEX('^', i.value) > 0)
      AND NOT EXISTS (SELECT 1 FROM core.identifier i WHERE i.entity_type = 'listing'
                      AND i.entity_id = l.listing_id AND i.id_type = 'RIC' AND CHARINDEX('^', i.value) = 0)
"""
#: A step replayed (the same day: from the raw zone, no requests) once a later step has given it what it reads:
#: members are clipped to their listing's first trade and closed at a leaver's last, splits confirmed by the share
#: count. A refresh replays them too: the first refresh after five weeks without one (2026-12-23) wrote 17 spells
#: and an action again on its repeat, as the replay before the prices had not seen the new listings' first trades.
REPLAYED_AFTER = {"prices": "universe", "shares": "actions"}
HISTORY_DAYS = 400
STEPS = ("universe", "prices", "actions", "shares", "statements", "annuals")
#: Requests per dataset: RICs are spread over a fixed number of buckets by a hash of their code, so a RIC added or
#: removed changes only its own bucket - every other request keeps its description and is read back, not asked
#: again. Sized for LSEG: ~165 RICs per instrument request, ~40 per price year, ~40 per action, ~20 per share or
#: statement request.
BUCKETS = {"instruments": 20, "actions": 80, "shares": 170, "statements": 170, "annuals": 10}
#: Price windows: LSEG returns about 3,000 days per history request and counts one request per RIC, so a window of
#: 11 years (~2,770 trading days) costs a RIC one request where calendar years cost eleven. Windows start from the
#: first year of the build (2003-2013, 2014-2024, 2025-...), so a build resumed on another day asks the same windows.
PRICE_WINDOW_YEARS = 11
#: RICs per price call: a history costs one request per RIC (the chunk only groups what is landed); a refresh's
#: get_data costs one per call, and 50 RICs over a month or so stays a modest answer
PRICE_CHUNK = 50
#: Rows per company-value request (RICs x month ends): a build's ~4,800 RICs since 2000 in ~150 requests.
CAP_ROWS = 10_000
DONE_TOLERANCE_DAYS = 14
#: How long after a share left the market a refresh still asks for its missing last weeks.
LEFT_LATELY_DAYS = 100
#: How long before a refresh's first day a share may have joined its first index and still be asked for its whole
#: history. Not only once: a refresh that LSEG's limit stops half way must be able to finish the next day, and the
#: whole set costs ~30 requests a day.
JOINED_LATELY_DAYS = 100
#: RICs per request of whole histories: as many as a share or statement bucket of a build holds.
JOINER_CHUNK = 20
#: Listings per query where a step reads its market's rows by listing: SQL Server takes at most 2,100 parameters a
#: statement, and India's build has ~2,800 listings (its first members step stopped there, 2026-12-23).
ID_CHUNK = 1_000
REQUEST_COLUMN = "_request"


@dataclass(frozen=True)
class Market:
    """What one market's load asks LSEG for and how it stores the answers."""

    code: str
    country: str  # our indices' country (``reference``)
    chains: Mapping[str, str]  # our index code -> the chain listing its members
    #: its listings' exchanges; ``None``: every exchange no other market claims (and listings without one)
    exchanges: frozenset[str] | None
    history_fields: tuple[str, ...]
    price_currency: str  # its shares' prices as stored (``GBX``: pence)
    level_currency: str  # its index levels' and accounts' currency
    dividend_fields: tuple[str, ...]
    steps: tuple[str, ...]
    buckets: Mapping[str, int]
    company_fields: bool = False  # PermID, incorporation and TRBC industry asked with the listings
    #: statements as first reported by this interim period (``FS`` London's half-years, ``FQ`` India's quarters) and by
    #: fiscal year; None: quarterly, LSEG's latest (the US's, where the SEC supplies first-reported accounts)
    statement_frequency: str | None = None
    #: fields asked before HISTORY_FIELDS was narrowed, whose landed answers are reused
    history_also_from: tuple[tuple[str, ...], ...] = ()
    #: the currency estimates are asked in (``Curn``); None: as LSEG quotes them (the US's, in dollars)
    estimate_currency: str | None = None
    #: capital changes asked by this date (London: the ex-date), and the trading days after it a price may confirm on
    capital_change_fields: tuple[str, ...] = tuple(f.CAPITAL_CHANGE_FIELDS)
    capital_change_columns: Mapping[str, str] = field(default_factory=lambda: dict(f.CAPITAL_CHANGE_COLUMNS))
    split_days_after: int = 1
    #: currencies its shares have been quoted in besides its own, whose rates the fx step always loads
    quote_currencies: tuple[str, ...] = ()
    #: a refresh's prices (``get_data``); London's with the currency each is quoted in today
    daily_fields: tuple[str, ...] = tuple(f.DAILY_FIELDS)
    #: the listings come from a screen of the exchange and a search of its retired RICs, not from index chains: those
    #: among the ``candidate_cut`` largest companies at some month end (the ``discover`` step); India
    discovery: bool = False
    candidate_cut: int = 0
    #: the one-day move a split the count alone confirms must make (``normalize.confirm_by_share_count``)
    split_jump: float = norm.JUMP
    #: the share of its ratio (logs) the price must move a split's way on the day that confirms it
    #: (``normalize.capital_changes``); 0: any day within the tolerance does
    split_confirm_share: float = 0.0


US = Market(
    "US",
    "US",
    f.MEMBERSHIP_CHAINS,
    None,
    tuple(f.HISTORY_FIELDS),
    "USD",
    "USD",
    tuple(f.DIVIDEND_FIELDS),
    STEPS,
    BUCKETS,
    history_also_from=(tuple(f.HISTORY_FIELDS_FULL),),
)
#: London: ~1,400 RICs since 2005 against the US's ~3,300, so fewer buckets keep requests about as full.
UK = Market(
    "UK",
    "GB",
    f.UK_MEMBERSHIP_CHAINS,
    frozenset({"XLON"}),
    tuple(f.UK_HISTORY_FIELDS),
    norm.PENCE,
    "GBP",
    tuple(f.DIVIDEND_CURRENCY_FIELDS),
    # shares before quotes: a consolidation LSEG has no action for is told from a change of quote currency by its count
    ("universe", "prices", "actions", "fx", "shares", "quotes", "statements"),
    {"instruments": 10, "actions": 35, "shares": 70, "statements": 40},
    company_fields=True,
    statement_frequency="FS",
    estimate_currency="GBP",  # else per-share estimates come in the reporting currency: Vodafone euros, Shell dollars
    capital_change_fields=tuple(f.UK_CAPITAL_CHANGE_FIELDS),
    capital_change_columns=f.UK_CAPITAL_CHANGE_COLUMNS,
    split_days_after=3,  # a rights issue's ex-date can lead its price's fall by days (Hammerson, 2020)
    quote_currencies=("GBP", "USD", "EUR"),
    daily_fields=tuple(f.PRICE_CURRENCY_FIELDS),
)
#: India: the National Stock Exchange's ordinary shares among the 1,200 largest companies at some month end since the
#: start (~3,370 of ~4,800 listed and retired). No index chains: the universe is derived (the ``members`` step). The cut
#: must leave room below the derived 500's smallest member, which is often far down the list as many shares trade too
#: little to be eligible: 1,000 did not in 12 months of 2000-2003 (the smallest ranked 1,108th by company value) and
#: had little to spare after (973rd), so a month's refresh could have stopped on it (2026-12-23).
IN = Market(
    "IN",
    "IN",
    {},
    frozenset({"XNSE", "XBOM"}),  # BSE's RICs are never asked, but are India's should one turn up (not the US's)
    tuple(f.IN_HISTORY_FIELDS),
    "INR",
    "INR",
    tuple(f.DIVIDEND_CURRENCY_FIELDS),
    ("discover", "universe", "prices", "actions", "fx", "shares", "statements", "members"),
    {"instruments": 20, "actions": 70, "shares": 140, "statements": 140, "isin_history": 20},
    company_fields=True,
    statement_frequency="FQ",
    estimate_currency="INR",
    capital_change_fields=tuple(f.UK_CAPITAL_CHANGE_FIELDS),
    capital_change_columns=f.UK_CAPITAL_CHANGE_COLUMNS,
    split_days_after=3,
    discovery=True,
    candidate_cut=1200,
    split_jump=float(np.log(1.25)),  # a 1:1 bonus halves the price; NSE's daily band is 20 %
    split_confirm_share=0.5,  # with three days to look in, a flat day must not confirm a bonus (Tech Mahindra, 2015)
)
MARKETS = {m.code: m for m in (US, UK, IN)}
#: Names of levels that are benchmarks, not one of our indices.
LEVEL_NAMES = {
    ".SPCOMP": "S&P Composite 1500",
    ".FTASXGBPT": "FTSE All-Share Total Return",
    ".FTASXXMGBPT": "FTSE All-Share ex Investment Trusts Total Return",
    ".NIF500TRI": "Nifty 500 Total Return",
    ".NIFTY500": "Nifty 500",
}


@dataclass
class StepReport:
    """What one step did."""

    requests: int = 0
    reused: int = 0
    rows: dict[str, UpsertResult] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    def add(self, what: str, result: UpsertResult) -> None:
        """Count rows written under ``what``."""
        self.rows[what] = self.rows.get(what, UpsertResult()) + result

    def as_dict(self) -> dict[str, Any]:
        """For the job log and notebooks."""
        return {
            "requests": self.requests,
            "reused": self.reused,
            **{k: v.__dict__ for k, v in self.rows.items()},
            **self.notes,
        }


def _last_month_end(day: str | dt.date | pd.Timestamp) -> pd.Timestamp:
    """The last month end on or before ``day``."""
    return (pd.Timestamp(day) + pd.Timedelta(days=1)).normalize() - pd.offsets.MonthEnd(1)


def price_windows(first: pd.Timestamp, last: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """``[(lo, hi)]``: :data:`PRICE_WINDOW_YEARS`-year windows from ``first``'s year to ``last``, clipped to both."""
    out = []
    for year in range(first.year, last.year + 1, PRICE_WINDOW_YEARS):
        lo = max(first, pd.Timestamp(year, 1, 1))
        hi = min(last, pd.Timestamp(year + PRICE_WINDOW_YEARS - 1, 12, 31))
        out.append((lo, hi))
    return out


def buckets(items: Sequence[str], n: int) -> list[list[str]]:
    """``items`` in ``n`` stable groups: an item's group depends only on the item itself."""
    groups: dict[int, list[str]] = {}
    for item in sorted(set(items)):
        groups.setdefault(int(hashlib.sha1(item.encode()).hexdigest()[:8], 16) % n, []).append(item)
    return [groups[k] for k in sorted(groups)]


def _with_request(answer: pd.DataFrame, key: str) -> pd.DataFrame:
    """The answer with its request in every row, so two requests answered alike stay two batches.

    An empty answer (common: no dividends in a window) becomes one row holding just the request; it reads back as an
    empty frame once the request column is dropped.
    """
    return answer.assign(**{REQUEST_COLUMN: key}) if not answer.empty else pd.DataFrame({REQUEST_COLUMN: [key]})


def request_key(dataset: str, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any]) -> str:
    """A stable description of one request: what was asked of whom (the RIC list as a hash and a count)."""
    digest = hashlib.sha1("|".join(universe).encode()).hexdigest()[:12]
    spec = json.dumps({"fields": list(fields_), "params": params}, sort_keys=True)
    return f"lseg:{dataset}:{spec}:{len(universe)} RICs {digest}"[:1024]


def market_levels(market: Market) -> list[str]:
    """The RICs of ``market``'s index levels and benchmarks (``reference``)."""
    return [value for id_type, value in level_codes(market.country) if id_type == "RIC"]


def market_rics(engine: Engine, market: Market) -> dict[str, int]:
    """``{RIC: listing_id}`` of ``market``'s listings: on its exchanges, and index levels not another market's.

    Each market's requests name only its own RICs, so loading London never changes a US request's description (a
    resumed US load still reads back what it landed) and a US request never asks for London's shares.
    """
    with engine.connect() as conn:
        every = anchor_map(conn, "listing", "RIC")
        mics = dict(conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.exchange_mic)).all())
    foreign = {v for t, v in level_codes() if t == "RIC"} - set(market_levels(market))
    claimed = frozenset().union(*(m.exchanges or frozenset() for m in MARKETS.values()))

    def here(ric: str, listing_id: int) -> bool:
        if ric in foreign or rics.is_fx(ric):  # exchange rates are every market's: the fx step keeps them
            return False
        if rics.is_index(ric):
            return True
        mic = mics.get(listing_id)
        return mic in market.exchanges if market.exchanges is not None else mic not in claimed

    return {r: i for r, i in every.items() if here(r, i)}


def joiner_rics(engine: Engine, market: Market, since: dt.date, *, start: str = START) -> list[str]:
    """Every RIC of ``market``'s shares whose first index membership began at most :data:`JOINED_LATELY_DAYS` before.

    Before ``since``, or after it. A share an index already held on the load's first day did not join it.
    """
    m = schema.index_membership
    with engine.connect() as conn:
        began = conn.execute(sa.select(m.c.listing_id, sa.func.min(m.c.start_date)).group_by(m.c.listing_id)).all()
    lately = pd.Timestamp(since) - pd.Timedelta(days=JOINED_LATELY_DAYS)
    joined = {int(i) for i, day in began if pd.Timestamp(day) >= lately and pd.Timestamp(day) > pd.Timestamp(start)}
    return sorted(r for r, i in market_rics(engine, market).items() if i in joined and not rics.is_index(r))


class LsegLoad:
    """The steps of the module docstring over one engine and client."""

    def __init__(self, engine: Engine, client: LsegClient, *, start: str, end: str, market: Market = US) -> None:
        self.engine = engine
        self.client = client
        self.start = start
        self.end = end
        self.market = market

    # ------------------------------------------------------------ requests, landed

    def fetch(
        self,
        dataset: str,
        universe: Sequence[str],
        fields_: Sequence[str],
        params: dict[str, Any],
        report: StepReport,
        *,
        as_of: str | None = None,
        history: bool = False,
        also_from: Sequence[Sequence[str]] = (),
    ) -> tuple[int, pd.DataFrame]:
        """``(batch_id, LSEG's answer)``: from the raw zone when this exact request was landed before.

        ``as_of`` dates a request whose answer changes from day to day although its parameters do not (today's
        member list): it is part of the description, never sent to LSEG. ``history`` asks ``get_history`` (params
        ``start`` and ``end``) instead of ``get_data``. ``also_from``: wider field lists whose landed answers hold
        everything asked for (a request made before the fields were narrowed), reused rather than asked again.
        """
        p = params if as_of is None else {**params, "as_of": as_of}
        key = request_key(dataset, universe, fields_, p)
        wider = [request_key(dataset, universe, w, p) for w in also_from]

        def ask() -> pd.DataFrame:
            if history:
                return self.client.get_history(universe, fields_, params["start"], params["end"])
            return self.client.get_data(universe, fields_, params)

        return self._landed(dataset, key, ask, report, also=wider, lone=universe[0] if len(universe) == 1 else None)

    def search(
        self, dataset: str, filter_: str, report: StepReport, *, as_of: str | None = None
    ) -> tuple[int, pd.DataFrame]:
        """``(batch_id, LSEG's search answer)`` (:data:`~.fields.IN_SEARCH_FILTER`), landed and read back as fetches."""
        params = {"filter": filter_, "top": f.SEARCH_TOP, **({"as_of": as_of} if as_of else {})}
        key = request_key(dataset, [f.IN_SEARCH_VIEW], [f.IN_SEARCH_SELECT], params)

        def ask() -> pd.DataFrame:
            return self.client.search(f.IN_SEARCH_VIEW, f.IN_SEARCH_SELECT, filter_, f.SEARCH_TOP)

        return self._landed(dataset, key, ask, report)

    def _landed(
        self,
        dataset: str,
        key: str,
        ask: Any,
        report: StepReport,
        *,
        also: Sequence[str] = (),
        lone: str | None = None,
    ) -> tuple[int, pd.DataFrame]:
        """``(batch_id, answer)``: the batch landed under ``key`` (or one of ``also``), else ``ask()``'s, landed now.

        ``lone``: the request's only RIC - LSEG refusing it leaves nothing to keep, and it is asked again next time.
        """
        with self.engine.connect() as conn:
            found = find_batch(conn, vendor=VENDOR, dataset=dataset, source=key)
            for other in also:
                if found is None:
                    found = find_batch(conn, vendor=VENDOR, dataset=dataset, source=other)
        if found is not None:
            report.reused += 1
            return found.batch_id, read_frame(found).drop(columns=REQUEST_COLUMN, errors="ignore")
        skipped_before = len(self.client.skipped)
        answer = ask()
        report.requests += 1
        if len(self.client.skipped) > skipped_before and lone is not None:
            raise RuntimeError(f"LSEG refused {dataset} for {lone} - see the log for its message")
        with self.engine.begin() as conn:
            batch = land_frame(conn, vendor=VENDOR, dataset=dataset, source=key, frame=_with_request(answer, key))
        return batch.batch_id, answer

    def listing_ids(self) -> dict[str, int]:
        """``{RIC: listing_id}`` of this market's listings (:func:`market_rics`)."""
        return market_rics(self.engine, self.market)

    def levels(self) -> list[str]:
        """The RICs of this market's index levels and benchmarks."""
        return market_levels(self.market)

    def bucket_count(self, dataset: str) -> int:
        """How many requests a dataset's RICs are spread over, for this market."""
        return self.market.buckets[dataset] if dataset in self.market.buckets else BUCKETS[dataset]

    def asks(
        self, n: int, since: dt.date | None, *, years_before: int = 0, days_before_start: int = 0
    ) -> list[tuple[list[str], str]]:
        """``[(RICs, first day)]``: whom a step asks, and from when.

        A build asks every share from the start (``days_before_start`` earlier); a refresh from ``years_before`` years
        before ``since`` (nobody, if the load ends before it), and the shares that joined lately from the start
        (:func:`joiner_rics`): until 2026-12-27 they were asked for the last weeks only, so 19 shares that joined in
        November and December 2026 had two months of share counts and no dividend before them.
        """
        start = (pd.Timestamp(self.start) - pd.Timedelta(days=days_before_start)).date().isoformat()
        everyone = buckets(self.equities(), n)
        if since is None:
            return [(chunk, start) for chunk in everyone]
        lately = (pd.Timestamp(since) - pd.DateOffset(years=years_before)).date().isoformat()
        new = joiner_rics(self.engine, self.market, since, start=self.start)
        whole = [(new[i : i + JOINER_CHUNK], start) for i in range(0, len(new), JOINER_CHUNK)]
        return ([(chunk, lately) for chunk in everyone] if since.isoformat() <= self.end else []) + whole

    # ------------------------------------------------------------ 0. discovery (India)

    def discover(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """The exchange's shares, listed and retired, and each one's company value at every month end (India).

        Lands what later steps read back at no cost: the screen of the shares listed today and the search of those
        retired since the start (:meth:`discovered`; both dated by the month, so asked again in a new month), and
        ``TR.CompanyMarketCap`` at each month end - a build's from the start for every share, a refresh's for the two
        latest month ends of the shares listed then (dated by those months: a rerun reads them back). The candidates
        are the shares among the market's ``candidate_cut`` largest at some month end (:meth:`candidates`).
        """
        report = report or StepReport()
        shares = self.discovered(report)
        last = _last_month_end(self.end)
        if since is None:
            lo, wanted = pd.Timestamp(self.start), shares
        else:  # the month ends since the one before the last: a rerun in the same month asks nothing new
            lo = (last - pd.offsets.MonthEnd(1)).replace(day=1)
            ended = shares["ric"].map(lambda r: rics.retired_on(str(r)))
            wanted = shares[ended.isna() | (pd.to_datetime(ended) >= lo)]
        months = max(1, len(pd.date_range(lo, last, freq="ME")))
        window = {"SDate": lo.date().isoformat(), "EDate": last.date().isoformat(), **f.MONTHLY}
        n = max(1, -(-len(wanted) * months // CAP_ROWS))  # requests of about CAP_ROWS rows each
        for chunk in buckets(list(wanted["ric"]), n):
            batch_id, _ = self.fetch("company_values", chunk, f.IN_CAP_FIELDS, window, report)
            with self.engine.begin() as conn:
                mark(conn, batch_id, "normalized")  # read back by candidates(), never written to a table
        spans = self.candidates()
        report.notes |= {
            "listed": int((~shares["ric"].map(rics.is_retired)).sum()),
            "retired": int(shares["ric"].map(rics.is_retired).sum()),
            "candidates": len(spans),
        }
        return report

    def discovered(self, report: StepReport) -> pd.DataFrame:
        """``[ric, isin, ticker, name]``: the ordinary shares listed today and those retired since the start.

        Read back once landed this month (:meth:`discover`). The search of retired shares covers ``start`` to today,
        not to ``end``: a trial ending in 2016 still needs the shares that were alive then and retired since. One
        search answers it all (1,478 retired 1999-2026; the limit is :data:`~.fields.SEARCH_TOP` rows); one that fills
        the limit is asked again by year, then by month.
        """
        month = dt.date.today().strftime("%Y-%m")
        screen_id, screen = self.fetch("nse_screen", [f.IN_SCREEN], f.IN_SCREEN_FIELDS, {}, report, as_of=month)
        frames = [norm.nse_shares(screen)]
        used = [screen_id]
        windows = [(pd.Timestamp(self.start), pd.Timestamp.today().normalize() + pd.offsets.MonthBegin(1))]
        while windows:
            lo, hi = windows.pop(0)
            filter_ = f.IN_SEARCH_FILTER.format(lo=lo.date().isoformat(), hi=hi.date().isoformat())
            batch_id, raw = self.search("retired_shares", filter_, report, as_of=month)
            used.append(batch_id)
            if len(raw) >= f.SEARCH_TOP:
                if (hi - lo).days <= 31:
                    raise RuntimeError(f"LSEG's search of retired shares fills {f.SEARCH_TOP} rows in {lo:%Y-%m} alone")
                step = "YS" if (hi - lo).days > 366 else "MS"
                edges = [*pd.date_range(lo, hi, freq=step, inclusive="neither"), hi]
                windows = [*zip([lo, *edges[:-1]], edges, strict=True), *windows]
                continue
            frames.append(norm.delisted_shares(raw))
        with self.engine.begin() as conn:
            for read in used:
                mark(conn, read, "normalized")
        return pd.concat(frames, ignore_index=True).drop_duplicates("ric").reset_index(drop=True)

    def company_values_held(self) -> pd.DataFrame:
        """``[ric, as_of_date, value]``: every company value the discover steps landed, from ``start`` to ``end``.

        Read from the raw zone - a build's and each refresh's answers together; never stored in a table, as only the
        choice of what to load reads them.
        """
        with self.engine.connect() as conn:
            batches = dataset_batches(conn, vendor=VENDOR, dataset="company_values")
        frames = [norm.company_values(read_frame(b).drop(columns=REQUEST_COLUMN, errors="ignore")) for b in batches]
        if not frames:
            return pd.DataFrame(columns=["ric", "as_of_date", "value"])
        out = pd.concat(frames, ignore_index=True).drop_duplicates(["ric", "as_of_date"], keep="last")
        inside = (out["as_of_date"] >= pd.Timestamp(self.start)) & (out["as_of_date"] <= pd.Timestamp(self.end))
        return out[inside].reset_index(drop=True)

    def candidates(self) -> pd.DataFrame:
        """``[ric, first, last]``: the shares to load and the days each is needed (:func:`~.normalize.candidate_spans`).

        A retired share is needed until its RIC retired at the latest (its suffix's month), however long after its last
        month among the largest.
        """
        out = norm.candidate_spans(self.company_values_held(), self.market.candidate_cut, HISTORY_DAYS)
        named = self.named_candidates()
        if len(named):
            out = pd.concat([out, named], ignore_index=True)
            out = out.groupby("ric", as_index=False).agg(first=("first", "min"), last=("last", "max"))
        ended = pd.to_datetime(out["ric"].map(lambda r: rics.retired_on(str(r)))) + pd.offsets.MonthEnd(0)
        return out.assign(last=out["last"].where(ended.isna() | (out["last"] <= ended), ended))

    def named_candidates(self) -> pd.DataFrame:
        """``[ric, first, last]``: shares another source needs loaded, whatever their company value.

        The Nifty 500's members we hold no listing for, with LSEG's RIC and the days each is needed (dataset
        ``member_rics`` of vendor ``nse``, the latest :mod:`~equity_research.pipelines.load_nse` landed). LSEG has no
        company values for some retired shares (JB Chemicals', a member 1998-2026), so the screen alone misses them.
        """
        cols = ["ric", "first", "last"]
        with self.engine.begin() as conn:
            batches = dataset_batches(conn, vendor="nse", dataset="member_rics")
            if not batches:
                return pd.DataFrame(columns=cols)
            frame = read_frame(batches[-1]).dropna(subset=["ric"])
            mark(conn, batches[-1].batch_id, "normalized")  # read: its RICs join the candidates
        lo, hi = pd.Timestamp(self.start), pd.Timestamp(self.end)
        first, last = pd.to_datetime(frame["first"]), pd.to_datetime(frame["last"])
        frame = frame.assign(first=first.where(first > lo, lo), last=last.where(last < hi, hi))
        return frame.loc[frame["last"] > frame["first"], cols].reset_index(drop=True)

    # ------------------------------------------------------------ 1. universe

    def universe(self, report: StepReport | None = None) -> StepReport:
        """Members, listings, codes, sectors, our indices and universes, memberships."""
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        if self.market.discovery:
            return self._discovered_universe(report)
        today = dt.date.today().isoformat()
        intervals: dict[str, tuple[int, pd.DataFrame, list[str]]] = {}  # index -> (events batch, spells, members)
        used: list[int] = []  # every batch this step reads: marked normalized once its rows are written
        for code, chain in self.market.chains.items():
            snap_id, snapshot = self.fetch("index_members", [f"0#{chain}"], f.SNAPSHOT_FIELDS, {}, report, as_of=today)
            events_id, events = self.fetch(
                "index_events", [chain], f.EVENT_FIELDS, {"SDATE": self.start, "EDATE": today, "IC": "B"}, report
            )
            intervals[code] = (events_id, norm.memberships(snapshot, events, self.start), norm.members_today(snapshot))
            used += [snap_id, events_id]
        members = sorted({r for _, frame, _ in intervals.values() for r in frame["ric"]})
        described = self._describe(sorted(set(members) | set(self.levels())), report)
        attr, classes, batch_of, class_batch_of, batch_id, also_read = described
        used += sorted(set(batch_of.values()) | set(class_batch_of.values()) | set(also_read))
        attr = self._follow_retired(attr, batch_of, report)
        self._follow_moved(attr, batch_of, report)
        lines = norm.share_lines(attr)  # every code -> the RIC anchoring its share line
        report.notes["codes_left_out"] = sorted(set(attr["ric"]) - set(lines))
        anchors = attr[attr["ric"].isin(set(lines.values()))]
        frame = norm.listings(anchors, classes)
        frame = frame.assign(batch_id=frame["anchor"].map(batch_of))
        with self.engine.begin() as conn:
            listing_ids, line_of = self._write_listings(conn, frame, lines, batch_id, report)
            self._classify(conn, frame.assign(batch_id=frame["anchor"].map(class_batch_of)), listing_ids, report)
            aliases = pd.DataFrame(
                [(code, "RIC", code) for code, anchor in lines.items() if code != anchor and rics.is_ric(code)],
                columns=["ric", "id_type", "value"],
            )
            codes = pd.concat([norm.listing_identifiers(anchors), aliases], ignore_index=True)
            codes = codes.assign(entity_id=codes["ric"].map(line_of), batch_id=codes["ric"].map(batch_of))
            columns = [
                "entity_type",
                "entity_id",
                "id_type",
                "value",
                "valid_from",
                "valid_to",
                "vendor_id",
                "batch_id",
            ]
            conflicts = add_identifiers(
                conn,
                codes.dropna(subset=["entity_id"]).assign(
                    entity_type="listing", valid_from=OPEN_START, valid_to=None, vendor_id=vendor_id(VENDOR)
                )[columns],
                batch_id=None,
            )
            report.notes["identifier_conflicts"] = len(conflicts)
            report.notes["codes_replaced"] = self._close_replaced_codes(conn, anchors, line_of)
            index_ids = write_reference(conn)
        spells, lists_read = self._replayed(intervals, index_ids, line_of, lines, report)
        used += lists_read
        with self.engine.begin() as conn:
            p = schema.price_bar
            first_trade = pd.Series(
                dict(
                    conn.execute(sa.select(p.c.listing_id, sa.func.min(p.c.trade_date)).group_by(p.c.listing_id)).all()
                )
            )
            retired_until = self._retired_last_days(conn)
            for code, (events_id, _, _) in intervals.items():
                index_id = index_ids[code]
                own = spells[spells["index_id"] == index_id]
                self._replace_memberships(conn, index_id, own, report, events_id, first_trade, retired_until)
            for used_id in sorted(set(used)):
                mark(conn, used_id, "normalized")
        return report

    def _replayed(
        self,
        intervals: Mapping[str, tuple[int, pd.DataFrame, list[str]]],
        index_ids: Mapping[str, int],
        line_of: Mapping[str, int],
        lines: Mapping[str, str],
        report: StepReport,
    ) -> tuple[pd.DataFrame, list[int]]:
        """``(spells by listing, batches read)`` of the market's indices: the events replayed, ending in today's lists.

        ``intervals``: each index's (events batch, :func:`~.normalize.memberships`, members today); ``line_of`` and
        ``lines`` name each code's listing and the RIC anchoring it. A market's indices never share a member: one the
        replay leaves in two is put in one (chains largest first). The moves the events miss are dated by
        :meth:`_MemberLists.day_of` and noted for a person to read.
        """
        ids = {**self.listing_ids(), **line_of}
        lists = _MemberLists(self, index_ids, ids, report)
        spells = [self._spells(index_ids[code], frame, line_of) for code, (_, frame, _) in intervals.items()]
        today = {(index_ids[code], line_of[r]) for code, (*_, now) in intervals.items() for r in now if r in line_of}
        priority = {index_ids[code]: rank for rank, code in enumerate(intervals)}
        rows = with_first_members(pd.concat(spells, ignore_index=True), self.start, lists.first_members())
        rows = without_undated_joins(rows, self.start, today)
        rows, counts = disjoint(rows, self.start, today, priority)
        report.notes["memberships_moved_by_events"] = counts["moved"]
        report.notes["membership_days_by_priority"] = counts["by_priority"]
        live = {line_of[code] for code, anchor in lines.items() if not rics.is_retired(anchor)}
        retired = set(line_of.values()) - live
        dated = [(move, lists.day_of(move)) for move in moves_events_miss(rows, today, retired)]
        code_of = {i: code for code, i in sorted(ids.items(), key=lambda known: not rics.is_retired(known[0]))}
        index_of = {index_id: code for code, index_id in index_ids.items()}
        report.notes["moves_events_miss"] = {
            code_of[m.listing_id]: " -> ".join("none" if i is None else index_of[i] for i in (m.left, m.joined))
            + f" {day:%Y-%m-%d}"
            for m, day in dated
        }
        return with_moves(rows, dated), sorted(lists.batches)

    def _close_replaced_codes(self, conn: Connection, anchors: pd.DataFrame, line_of: Mapping[str, int]) -> int:
        """End each live share's RIC, ISIN, CUSIP and SEDOL that is not today's; how many were open.

        A code is only ever added (a reverse split, a new country of registration, LSEG's history of a line that was
        renamed), so until 2026-12-27 ten live shares had two ISINs with no end, and Dalmia Bharat was listed under
        the one that had been retired. The old one ends the day the new took effect, where the new is dated later,
        else the day LSEG first gave the new. A RIC ends when LSEG's lists name the share by another and no longer by
        it (General Motors' ``GM.N`` when it moved to Nasdaq as ``GM.OQ``, 2026-11-17); a retired one says so itself.
        """
        live = anchors[~anchors["ric"].map(rics.is_retired)]
        now = live.assign(listing_id=live["ric"].map(line_of)).dropna(subset=["listing_id"])
        now = now.melt("listing_id", ["ric", "isin", "cusip", "sedol"], "id_type", "today").dropna(subset=["today"])
        now = now.assign(id_type=now["id_type"].str.upper(), listing_id=now["listing_id"].astype(int))
        now = now.drop_duplicates(["listing_id", "id_type"], keep=False)  # two live codes at once: neither is closed
        t = core_schema.identifier
        held = pd.DataFrame(
            conn.execute(
                sa.select(
                    t.c.identifier_id, t.c.entity_id, t.c.id_type, t.c.value, t.c.valid_from, t.c.loaded_at
                ).where(
                    t.c.entity_type == "listing",
                    t.c.id_type.in_(["RIC", "ISIN", "CUSIP", "SEDOL"]),
                    t.c.vendor_id == vendor_id(VENDOR),
                    t.c.valid_to.is_(None),
                )
            ).all(),
            columns=["identifier_id", "listing_id", "id_type", "value", "valid_from", "loaded_at"],
        )
        held = held.assign(valid_from=pd.to_datetime(held["valid_from"])).merge(now, on=["listing_id", "id_type"])
        current = held[held["value"] == held["today"]].sort_values("valid_from")
        current = current.drop_duplicates(["listing_id", "id_type"], keep="last")
        in_use = (held["id_type"] == "RIC") & (held["value"].map(rics.is_retired) | held["value"].isin(list(line_of)))
        old = held[(held["value"] != held["today"]) & ~in_use].merge(
            current[["listing_id", "id_type", "valid_from", "loaded_at"]],
            on=["listing_id", "id_type"],
            suffixes=("", "_new"),
        )
        if old.empty:
            return 0
        dated = old["valid_from_new"] > old["valid_from"]
        ends = old["valid_from_new"].where(dated, pd.to_datetime(old["loaded_at_new"]).dt.normalize())
        ends = ends.where(ends > old["valid_from"], old["valid_from"] + pd.Timedelta(days=1))
        conn.execute(
            sa.update(t)
            .where(t.c.identifier_id == sa.bindparam("row"))
            .values(valid_to=sa.bindparam("ends"), loaded_at=sa.func.sysutcdatetime()),
            [{"row": int(i), "ends": d.date()} for i, d in zip(old["identifier_id"], ends, strict=True)],
        )
        return len(old)

    def _discovered_universe(self, report: StepReport) -> StepReport:
        """India's candidates as listings, with their codes, companies and sectors; our indices. No memberships.

        Candidates are described as the US's members are, but grouped into share lines by every ISIN each RIC ever had
        (:func:`~.normalize.isin_groups`): a symbol change retires the RIC and keeps the ISIN, a face-value split
        changes the ISIN and keeps the RIC. The ISINs are stored dated (:func:`~.normalize.dated_isins`); a retired
        line keeps the NSE symbol it had, dated over its life once its prices are in (a build replays this step after
        them).
        """
        shares = self.discovered(report)
        candidates = sorted(set(self.candidates()["ric"]))
        report.notes["candidates"] = len(candidates)
        described = self._describe(sorted(set(candidates) | set(self.levels())), report)
        attr, classes, batch_of, class_batch_of, batch_id, also_read = described
        searched = shares.set_index("ric")["ticker"]
        attr["ticker"] = attr["ticker"].where(attr["ticker"].notna(), attr["ric"].map(searched))
        attr = self._follow_retired(attr, batch_of, report)
        history, history_batch = self._isin_history(candidates, report)
        history = norm.own_isins(attr, history)
        used = sorted(
            set(batch_of.values()) | set(class_batch_of.values()) | set(also_read) | set(history_batch.values())
        )
        grouped = attr.assign(isin=attr["ric"].map(norm.isin_groups(attr, history)))
        lines = norm.share_lines(grouped)
        anchors = attr[attr["ric"].isin(set(lines.values()))]
        frame = norm.listings(anchors, classes)
        frame = frame.assign(batch_id=frame["anchor"].map(batch_of))
        with self.engine.begin() as conn:
            listing_ids, line_of = self._write_listings(conn, frame, lines, batch_id, report)
            self._classify(conn, frame.assign(batch_id=frame["anchor"].map(class_batch_of)), listing_ids, report)
            codes = norm.listing_identifiers(anchors)
            codes = codes[codes["id_type"] != "ISIN"].assign(valid_from=None, valid_to=None)
            aliases = pd.DataFrame(
                [(c, "RIC", c, None, None) for c, a in lines.items() if c != a and rics.is_ric(c)],
                columns=["ric", "id_type", "value", "valid_from", "valid_to"],
            )
            isins = norm.dated_isins(attr[attr["ric"].map(rics.is_ric)], history).assign(id_type="ISIN")
            codes = stacked([codes, aliases, isins])
            batches = pd.Series(batch_of) if not history_batch else pd.Series({**batch_of, **history_batch})
            codes = codes.assign(
                entity_type="listing",
                entity_id=codes["ric"].map(line_of),
                vendor_id=vendor_id(VENDOR),
                batch_id=codes["ric"].map(batch_of).where(codes["id_type"] != "ISIN", codes["ric"].map(batches)),
            )
            columns = [
                "entity_type",
                "entity_id",
                "id_type",
                "value",
                "valid_from",
                "valid_to",
                "vendor_id",
                "batch_id",
            ]
            conflicts = add_identifiers(conn, codes.dropna(subset=["entity_id"])[columns], batch_id=None)
            report.notes["identifier_conflicts"] = len(conflicts)
            report.notes["codes_replaced"] = self._close_replaced_codes(conn, anchors, line_of)
            retired = anchors[anchors["ric"].map(rics.is_retired)].set_index("ric")["ticker"].dropna()
            report.notes["retired_tickers_dated"] = self._date_retired_tickers(conn, retired, listing_ids, batch_of)
            write_reference(conn)
            for used_id in used:
                mark(conn, used_id, "normalized")
        return report

    def _isin_history(self, wanted: list[str], report: StepReport) -> tuple[pd.DataFrame, dict[str, int]]:
        """``(norm.isin_history, {RIC: its batch})``: each candidate's ISINs since the prices begin, to this month."""
        first = (pd.Timestamp(self.start) - pd.Timedelta(days=HISTORY_DAYS)).date().isoformat()
        window = {"SDate": first, "EDate": pd.Timestamp.today().replace(day=1).date().isoformat()}
        frames: list[pd.DataFrame] = []
        batch_of: dict[str, int] = {}
        for chunk in buckets(wanted, self.bucket_count("isin_history")):
            batch_id, raw = self.fetch("isin_history", chunk, f.ISIN_HISTORY_FIELDS, window, report)
            frames.append(norm.isin_history(raw))
            batch_of |= dict.fromkeys(chunk, batch_id)
        empty = pd.DataFrame(columns=["ric", "isin", "valid_from", "valid_to"])
        return (pd.concat(frames, ignore_index=True) if frames else empty), batch_of

    @staticmethod
    def _date_retired_tickers(
        conn: Connection, tickers: pd.Series, listing_ids: dict[str, int], batch_of: dict[str, int]
    ) -> int:
        """Each retired line's NSE symbol, valid from its first price to the day after its last; how many are new.

        Symbols are reused, so an undated one would name today's holder in another vendor's past (the bhavcopy's): a
        line without prices yet (a build's first pass) gets its symbol on the replay after them.
        """
        if tickers.empty:
            return 0
        ids = pd.Series({r: listing_ids[r] for r in tickers.index if r in listing_ids}, dtype="Int64")
        p = schema.price_bar
        lives = pd.DataFrame(
            [
                tuple(row)
                for chunk in _id_chunks(ids.dropna())
                for row in conn.execute(
                    sa.select(p.c.listing_id, sa.func.min(p.c.trade_date), sa.func.max(p.c.trade_date))
                    .where(p.c.vendor_id == vendor_id(VENDOR), p.c.listing_id.in_(chunk))
                    .group_by(p.c.listing_id)
                ).all()
            ],
            columns=["listing_id", "first_day", "last_day"],
        )
        if lives.empty:
            return 0
        rows = pd.DataFrame({"ric": ids.index, "listing_id": ids.to_numpy()}).merge(lives, on="listing_id")
        i = core_schema.identifier
        held = {
            row
            for chunk in _id_chunks(rows["listing_id"])
            for row in conn.execute(
                sa.select(i.c.entity_id, i.c.value).where(
                    i.c.entity_type == "listing", i.c.id_type == "TICKER", i.c.entity_id.in_(chunk)
                )
            ).all()
        }
        out = pd.DataFrame(
            {
                "entity_type": "listing",
                "entity_id": rows["listing_id"].astype(int),
                "id_type": "TICKER",
                "value": rows["ric"].map(tickers),
                "valid_from": pd.to_datetime(rows["first_day"]),
                "valid_to": pd.to_datetime(rows["last_day"]) + pd.Timedelta(days=1),
                "vendor_id": vendor_id(VENDOR),
                "batch_id": rows["ric"].map(batch_of),
            }
        )
        new = out[~out[["entity_id", "value"]].apply(tuple, axis=1).isin(held)]
        add_identifiers(conn, new, batch_id=None)
        return len(new)

    def _describe(
        self, everything: list[str], report: StepReport
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, int], int | None, list[int]]:
        """``(attributes, classification, {RIC: instruments batch}, {RIC: classification batch}, a batch, others)``.

        Codes, names, domicile (and, where the market asks, PermID, incorporation and TRBC industry) of every RIC, in
        buckets; ``others`` are the other batches read. A RIC LSEG describes not at all stays as a bare listing, so its
        prices can still load. Names and codes change (an ISIN at every reverse split), so they are asked again each
        month: until 2026-12-27 a bucket kept its first answer until a RIC joined it.
        """
        month = dt.date.today().replace(day=1).isoformat()
        attrs, classes, homes, firms, batch_id = [], [], [], [], None
        batch_of: dict[str, int] = {}
        class_batch_of: dict[str, int] = {}
        also_read: list[int] = []
        for chunk in buckets(everything, self.bucket_count("instruments")):
            batch_id, raw = self.fetch("instruments", chunk, f.INSTRUMENT_FIELDS, {}, report, as_of=month)
            attrs.append(norm.instruments(raw, level_currency=self.market.level_currency))
            batch_of |= dict.fromkeys(chunk, batch_id)
            class_id, raw = self.fetch("classification", chunk, f.CLASSIFICATION_FIELDS, {}, report)
            classes.append(norm.classification(raw))
            class_batch_of |= dict.fromkeys(chunk, class_id)
            home_id, home = self._domicile(chunk, report)
            homes.append(home)
            also_read += [home_id] if home_id is not None else []
            if self.market.company_fields:
                firm_id, firm = self.fetch("companies", chunk, f.UK_COMPANY_FIELDS, {}, report)
                firms.append(norm.companies(firm))
                also_read.append(firm_id)
        attr = pd.concat(attrs, ignore_index=True).drop_duplicates("ric")
        attr = attr.merge(pd.concat(homes, ignore_index=True).drop_duplicates("ric"), on="ric", how="left")
        if firms:
            attr = attr.merge(pd.concat(firms, ignore_index=True).drop_duplicates("ric"), on="ric", how="left")
        missing = sorted(set(everything) - set(attr["ric"]))
        if missing:
            attr = pd.concat([attr, pd.DataFrame({"ric": missing})], ignore_index=True)
        names = {v: i.name for i in INDEXES for t, v in i.levels if t == "RIC"} | LEVEL_NAMES
        attr["name"] = attr["name"].where(attr["name"].notna(), attr["ric"].map(names))
        return attr, pd.concat(classes, ignore_index=True), batch_of, class_batch_of, batch_id, also_read

    def _follow_retired(self, attr: pd.DataFrame, batch_of: dict[str, int], report: StepReport) -> pd.DataFrame:
        """A share that has left the market keeps its listing, which takes LSEG's new spelling of its RIC.

        Without this the new spelling (:func:`~.normalize.just_retired`) was loaded as a new share: it took the index
        memberships, the prices stayed with the old one, and the backtests lost the share's whole history - 26 of the
        US and London shares that left in November and December 2026 (found 2026-12-27). A second listing made so is
        folded into the first. Returns ``attr`` with the codes we hold where LSEG gives a retired RIC none, so that a
        share which only changed its ticker - its old RIC retired, its new one under the same ISIN - is one line too.
        """
        t = core_schema.identifier
        ric = (t.c.entity_type == "listing", t.c.id_type == "RIC")
        with self.engine.begin() as conn:
            held = pd.DataFrame(
                conn.execute(sa.select(t.c.value, t.c.entity_id, t.c.loaded_at).where(*ric)).all(),
                columns=["ric", "listing_id", "stored"],
            )
            retired = norm.just_retired(attr["ric"], held)
            if not retired:
                return attr
            holder = dict(zip(held["ric"], held["listing_id"].astype(int), strict=True))
            for live, code in retired.items():
                if code in holder:  # recorded twice, or both spellings on one listing: the live one goes
                    if holder[code] != holder[live]:
                        its_ticker = (t.c.entity_type == "listing", t.c.id_type == "TICKER")  # dated to its few weeks
                        conn.execute(sa.delete(t).where(*its_ticker, t.c.entity_id == holder[code]))
                        merge_listings(conn, holder[live], [holder[code]])
                    conn.execute(sa.delete(t).where(*ric, t.c.value == live))
                else:
                    respelled = {"value": code, "batch_id": batch_of[code], "loaded_at": sa.func.sysutcdatetime()}
                    conn.execute(sa.update(t).where(*ric, t.c.value == live).values(respelled))
            report.notes["retired"] = sorted(retired.values())
            listing_of = {code: holder[live] for live, code in retired.items()}
            ours = pd.DataFrame(
                [
                    tuple(row)
                    for chunk in _id_chunks(list(listing_of.values()))
                    for row in conn.execute(
                        sa.select(t.c.entity_id, t.c.id_type, t.c.value)
                        .where(t.c.entity_type == "listing", t.c.entity_id.in_(chunk))
                        .order_by(t.c.valid_from, t.c.loaded_at)
                    ).all()
                ],
                columns=["listing_id", "id_type", "value"],
            )
        lid = attr["ric"].map(listing_of)
        for column in ("isin", "cusip", "sedol"):
            latest = ours[ours["id_type"] == column.upper()].drop_duplicates("listing_id", keep="last")
            known = lid.map(dict(zip(latest["listing_id"], latest["value"], strict=True)))
            attr = attr.assign(**{column: attr[column].where(attr[column].notna(), known)})
        return attr

    def _follow_moved(self, attr: pd.DataFrame, batch_of: Mapping[str, int], report: StepReport) -> None:
        """A share that changed exchange keeps its listing, which gets its new RIC beside the old one.

        LSEG's lists and events name it by the new one alone from then on, its past included, and the old one is not
        retired (General Motors: ``GM.N``, then ``GM.OQ``). A new live RIC under the ISIN of a live share that nothing
        LSEG names any more is that share; loaded as a new one it would lose its history, as those that left did.
        """
        t = core_schema.identifier
        held = self.listing_ids()
        with self.engine.begin() as conn:
            isins = conn.execute(
                sa.select(t.c.value, t.c.entity_id).where(
                    t.c.entity_type == "listing",
                    t.c.id_type == "ISIN",
                    t.c.vendor_id == vendor_id(VENDOR),
                    t.c.valid_to.is_(None),
                )
            ).all()
            moved = norm.moved_shares(attr, held, {str(isin): int(i) for isin, i in isins})
            report.notes["moved_exchange"] = sorted(moved)
            if moved:
                rows = pd.DataFrame({"value": list(moved), "entity_id": list(moved.values())})
                rows = rows.assign(entity_type="listing", id_type="RIC", valid_from=OPEN_START, valid_to=None)
                rows = rows.assign(vendor_id=vendor_id(VENDOR), batch_id=rows["value"].map(batch_of))
                add_identifiers(conn, rows, batch_id=None)

    def _write_listings(
        self, conn: Connection, frame: pd.DataFrame, lines: dict[str, str], batch_id: int | None, report: StepReport
    ) -> tuple[dict[str, int], dict[str, int]]:
        """``({anchor RIC: listing_id}, {every code: listing_id})``: the listings and their companies, created or found.

        A company is named by its CUSIP; one without (London's, US-listed ones registered abroad) by LSEG's PermID
        where asked (:attr:`Market.company_fields`), else by its share's ISIN; a share LSEG gives none of these for
        (Arcosa) by the share's own RIC, until the SEC's CIK (matched by ticker) joins it to the right one - an equity
        listing never stands alone. A share we hold keeps the company it has (:meth:`_keep_companies`). Share lines
        recorded as separate listings before become one.
        """
        before = anchor_map(conn, "listing", "RIC")
        frame, housed = self._keep_companies(conn, frame, before, batch_id, report)
        t = core_schema.listing
        quoted = dict(conn.execute(sa.select(t.c.listing_id, t.c.currency).where(t.c.currency.is_not(None))).all())
        # what a share is quoted in is its prices' (the ``quotes`` step): the exchange's own would undo it every load
        frame = frame.assign(currency=frame["anchor"].map(before).map(quoted).fillna(frame["currency"]))
        listing_cols = frame.drop(
            columns=["sector", "industry_group", "industry", "issuer_isin", "issuer_permid", "incorporated"]
        )
        ids = ensure_listings(
            conn, listing_cols, anchor_type="RIC", issuer_anchor_type="CUSIP", vendor=VENDOR, batch_id=batch_id
        )
        by_permid = frame["issuer_permid"].notna()
        abroad = frame["issuer_isin"].notna()
        nameless = frame["issuer_anchor"].isna() & ~abroad & ~by_permid
        bare = nameless & ~housed & frame["instrument_type"].isin(["equity", "fund"])
        for rows, anchor_of, issuer_code in (
            (by_permid, frame["issuer_permid"], "PERMID"),
            (abroad, frame["issuer_isin"], "ISIN"),
            (bare, frame["anchor"], "RIC"),
        ):
            if rows.any():
                extra = ensure_listings(
                    conn,
                    listing_cols[rows].assign(issuer_anchor=anchor_of[rows]),
                    anchor_type="RIC",
                    issuer_anchor_type=issuer_code,
                    vendor=VENDOR,
                    batch_id=batch_id,
                )
                ids.issuers_created += extra.issuers_created
        line_of = {code: ids.listing_ids[anchor] for code, anchor in lines.items()}
        merged = 0
        for code, listing_id in line_of.items():
            if code in before and before[code] != listing_id:
                merge_listings(conn, listing_id, [before[code]])
                merged += 1
        report.notes |= {"listings": len(set(line_of.values())), "listings_created": ids.listings_created}
        report.notes |= {"issuers_created": ids.issuers_created, "listings_merged": merged}
        return ids.listing_ids, line_of

    @staticmethod
    def _keep_companies(
        conn: Connection, frame: pd.DataFrame, before: dict[str, int], batch_id: int | None, report: StepReport
    ) -> tuple[pd.DataFrame, pd.Series]:
        """``(frame, which rows' shares have a company)``, without the company codes of the shares that keep theirs.

        LSEG names a share's company anew when it reorganises under a holding company or moves abroad, and now and then
        passes over a share altogether. Either gave the share a second, new company and left its accounts with the
        first: the backtests lost Sysco's and IG Group's from 2026-12-23, and Innovex's on the 28th. So a share whose
        company is known by a code keeps it, and a code nobody has becomes one more of that company's. One known only
        by its share's RIC is a stand-in: the first code LSEG names it by replaces it.
        """
        kinds = {"issuer_anchor": "CUSIP", "issuer_permid": "PERMID", "issuer_isin": "ISIN"}
        t = core_schema.listing
        companies = dict(conn.execute(sa.select(t.c.listing_id, t.c.issuer_id).where(t.c.issuer_id.is_not(None))).all())
        company = frame["anchor"].map(before).map(companies)
        holders = {kind: anchor_map(conn, "issuer", kind) for kind in kinds.values()}
        keeps = company.isin({issuer for held in holders.values() for issuer in held.values()})
        renamed: list[str] = []
        for column, kind in kinds.items():
            answered = frame[keeps & frame[column].notna()]
            holder = answered[column].astype(str).map(holders[kind])
            renamed += answered.loc[holder != company[answered.index], "anchor"].tolist()
            new = answered[holder.isna()]
            codes = pd.DataFrame(
                {
                    "entity_type": "issuer",
                    "entity_id": company[new.index],
                    "id_type": kind,
                    "value": new[column].astype(str),
                    "valid_from": None,
                    "valid_to": None,
                    "vendor_id": vendor_id(VENDOR),
                }
            )
            add_identifiers(conn, codes, batch_id=batch_id)
        report.notes["companies_kept"] = sorted(renamed)[:50]
        without = frame[list(kinds)].mask(keeps, None)
        return frame.assign(**{column: without[column] for column in kinds}), company.notna()

    def _domicile(self, chunk: list[str], report: StepReport) -> tuple[int | None, pd.DataFrame]:
        """``(batch, [ric, domicile])``; empty (and noted) when LSEG does not know the field - it must not stop."""
        try:
            batch_id, raw = self.fetch("domicile", chunk, f.DOMICILE_FIELDS, {}, report)
        except RequestShapeError as exc:
            report.notes["domicile"] = f"not loaded: {exc}"[:300]
            return None, pd.DataFrame(columns=["ric", "domicile"])
        return batch_id, norm.domicile(raw)

    def _classify(
        self,
        conn: Connection,
        frame: pd.DataFrame,
        listing_ids: dict[str, int],
        report: StepReport,
    ) -> None:
        """Today's GICS classification and domicile of each company (from any of its listings).

        ``frame[batch_id]`` is the classification batch each row came from: each is recorded under its own.
        """
        lid = frame["anchor"].map(listing_ids)
        issuers = dict(conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.issuer_id)).all())
        rows = frame.assign(issuer_id=lid.map(issuers)).dropna(subset=["issuer_id"]).drop_duplicates("issuer_id")
        opened = closed = 0
        for batch_id, group in rows.dropna(subset=["sector"]).groupby("batch_id", dropna=False):
            recorded = record_classification(
                conn,
                group,
                vendor=VENDOR,
                on=pd.Timestamp(self.end).date(),
                batch_id=None if pd.isna(batch_id) else int(str(batch_id)),
            )
            opened, closed = opened + recorded.opened, closed + recorded.closed
        report.notes["classifications"] = {"opened": opened, "closed": closed}
        incorporated = rows.dropna(subset=["incorporated"])
        if not incorporated.empty:
            report.add(
                "incorporations",
                upsert(
                    conn,
                    core_schema.issuer,
                    incorporated[["issuer_id", "incorporated"]].rename(
                        columns={"incorporated": "incorporation_country"}
                    ),
                    key=["issuer_id"],
                ),
            )
        homes = rows.dropna(subset=["issuer_domicile"])
        if not homes.empty:
            report.add(
                "domiciles",
                upsert(
                    conn,
                    core_schema.issuer,
                    homes[["issuer_id", "issuer_domicile"]].rename(columns={"issuer_domicile": "domicile_country"}),
                    key=["issuer_id"],
                ),
            )

    @staticmethod
    def _spells(index_id: int, intervals: pd.DataFrame, listing_ids: Mapping[str, int]) -> pd.DataFrame:
        """The index's replayed spells by listing: spells of codes that turned out to be one share line merged."""
        rows = pd.DataFrame(
            {
                "index_id": index_id,
                "listing_id": intervals["ric"].map(listing_ids),
                "start_date": intervals["start_date"],
                "end_date": intervals["end_date"],
                "vendor_id": vendor_id(VENDOR),
            }
        ).dropna(subset=["listing_id"])
        return coalesce(rows.astype({"listing_id": int}))

    def _replace_memberships(  # noqa: PLR0917 - one index's replay and what it is checked against
        self,
        conn: Connection,
        index_id: int,
        rows: pd.DataFrame,
        report: StepReport,
        batch_id: int,
        first_trade: pd.Series,
        retired_until: pd.Series,
    ) -> None:
        """The index's membership as replayed today (a replay is the whole truth, so it replaces the stored one).

        No spell starts before the listing first traded (a member with no join event in the window is dated to its
        start - see ``ingest.membership``), and a retired listing's open spell ends the day after its last trade, as
        :meth:`_close_retired` ends it once prices are in. Only what changed is written: a spell the replay no longer
        has is deleted, the others upserted - so a repeated replay writes nothing (until 2026-11-17 a leaver LSEG's
        events miss was written open by every replay and closed again after the prices: two writes a run).
        """
        t = schema.index_membership
        rows, clipped = clip_to_first_trade(rows, first_trade)
        report.notes["memberships_clipped"] = int(report.notes.get("memberships_clipped", 0)) + clipped
        rows, closed = close_at_delisting(rows, retired_until)
        report.notes["memberships_closed_at_last_trade"] = (
            int(report.notes.get("memberships_closed_at_last_trade", 0)) + closed
        )
        mine = (t.c.index_id == index_id, t.c.vendor_id == vendor_id(VENDOR))
        held = {
            (int(i), pd.Timestamp(d)) for i, d in conn.execute(sa.select(t.c.listing_id, t.c.start_date).where(*mine))
        }
        replayed = {(int(i), pd.Timestamp(d)) for i, d in zip(rows["listing_id"], rows["start_date"], strict=True)}
        gone = [{"listing_id": i, "start_date": d.date()} for i, d in sorted(held - replayed)]
        if gone:
            conn.execute(
                sa.delete(t).where(
                    *mine, t.c.listing_id == sa.bindparam("listing_id"), t.c.start_date == sa.bindparam("start_date")
                ),
                gone,
            )
        report.notes["memberships_deleted"] = int(report.notes.get("memberships_deleted", 0)) + len(gone)
        written = upsert(conn, t, rows, key=["index_id", "listing_id", "start_date"], batch_id=batch_id)
        report.add("memberships", written)

    # ------------------------------------------------------------ 2. prices

    def spans(self) -> pd.DataFrame:
        """``[ric, listing_id, first, last]``: the days each listing's prices are needed for.

        A member's, from :data:`HISTORY_DAYS` before it joined until it left; India's candidates' from the company
        values (:meth:`candidates`, which allow for the history already). Each RIC a share line was ever called is
        asked for over the whole span, but one that was replaced: it still answers, with what trades on the exchange
        the share has left (a cent off, a tenth of the volume), and each refresh would write one over the other.
        """
        ids = self.listing_ids()
        t = core_schema.identifier
        with self.engine.connect() as conn:
            replaced = set(conn.scalars(sa.select(t.c.value).where(t.c.id_type == "RIC", t.c.valid_to.is_not(None))))
        codes = pd.DataFrame([(r, i) for r, i in ids.items() if r not in replaced], columns=["ric", "listing_id"])
        if self.market.discovery:
            c = self.candidates()
            c = c.assign(listing_id=c["ric"].map(ids)).dropna(subset=["listing_id"]).astype({"listing_id": int})
            m = c.groupby("listing_id").agg(first=("first", "min"), last=("last", "max")).reset_index()
            out = m.merge(codes, on="listing_id")
        else:
            t, d = schema.index_membership, schema.index_definition
            with self.engine.connect() as conn:
                rows = conn.execute(
                    sa.select(t.c.listing_id, t.c.start_date, t.c.end_date)
                    .join(d, d.c.index_id == t.c.index_id)
                    .where(d.c.code.in_(list(self.market.chains)))
                ).all()
            spells = pd.DataFrame(rows, columns=["listing_id", "start_date", "end_date"])
            spells["end_date"] = pd.to_datetime(spells["end_date"]).fillna(pd.Timestamp(self.end))  # still a member
            m = spells.groupby("listing_id").agg(first=("start_date", "min"), last=("end_date", "max")).reset_index()
            out = m.merge(codes, on="listing_id")
            out["first"] = pd.to_datetime(out["first"]) - pd.Timedelta(days=HISTORY_DAYS)
        out["first"] = pd.to_datetime(out["first"])
        out["last"] = pd.to_datetime(out["last"])
        levels = [value for value in self.levels() if value in ids]
        whole = pd.DataFrame(
            {
                "ric": levels,
                "listing_id": [ids[r] for r in levels],
                "first": pd.Timestamp(self.start),
                "last": pd.Timestamp(self.end),
            }
        )
        return pd.concat([out, whole], ignore_index=True).dropna(subset=["ric"])

    def prices(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Unadjusted daily bars in windows of :data:`PRICE_WINDOW_YEARS` (from ``since`` only, for a refresh).

        LSEG answers a history once per RIC, up to about 3,000 days a request - so each RIC is asked once per window,
        not once a year. In a build, a listing priced to the end of its part of a window is done and not asked again
        (a load stopped by the allowance resumes with the rest); a refresh asks every listing from ``since`` again
        (vendors correct recent days), by ``get_data`` - one request per call of :data:`PRICE_CHUNK` RICs, not one
        per RIC - except index levels, which stay histories (a handful of RICs), and a share whose closes no longer
        equal the stored ones (:func:`~.normalize.closes_agree`: a few a month). A refresh first asks the shares whose
        earlier prices were never asked for their history (:meth:`_history_missing`).
        """
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        spans = self.spans()
        ids = self.listing_ids()
        if since is not None:
            missing = self._history_missing(spans, since)
            report.notes["asked_their_history"] = int(missing["listing_id"].nunique())
            self._price_windows(missing, None, ids, report, again=True)
        self._price_windows(spans, since, ids, report)
        if since is not None:
            self._price_windows(self._last_weeks_missing(spans), None, ids, report)
        with self.engine.begin() as conn:
            self._close_retired(conn)
        return report

    def _history_missing(self, spans: pd.DataFrame, since: dt.date) -> pd.DataFrame:
        """The ``spans`` still needed on ``since`` whose prices before it LSEG was never asked for.

        A share that has just joined an index (in India: become a candidate) has none, and one back in an index after
        years out has none since it left. Until 2026-12-27 a refresh in New York and London asked such a share for its
        own few weeks only: those are found by where their prices begin (:data:`~equity_research.quality.checks.
        CUT_SHORT`) and asked again. A share suspended for a fortnight is asked too, at a request a refresh.
        """
        day = pd.Timestamp(since)
        slack = pd.Timedelta(days=DONE_TOLERANCE_DAYS)
        needed = spans[(spans["last"] >= day) & (spans["first"] < day - slack)]
        p = schema.price_bar
        with self.engine.connect() as conn:
            newest = {
                int(i): pd.Timestamp(last)
                for i, last in conn.execute(
                    sa.select(p.c.listing_id, sa.func.max(p.c.trade_date))
                    .where(p.c.vendor_id == vendor_id(VENDOR), p.c.trade_date < day.date())
                    .group_by(p.c.listing_id)
                ).all()
            }
            cut = {int(i) for (i,) in conn.execute(sa.text(CUT_SHORT + "SELECT listing_id FROM cut_short")).all()}
        held = pd.to_datetime(needed["listing_id"].map(newest))
        gap = needed[held.isna() | (held < day - slack)]
        gap = gap.assign(first=held[gap.index].fillna(gap["first"]))  # only what is missing of a history that stopped
        out = [gap, needed[needed["listing_id"].isin(cut - set(gap["listing_id"]))]]
        if self.market.discovery:  # a candidate no longer listed is loaded too: it may have been a member
            out.append(spans[~spans["listing_id"].isin(set(newest) | set(needed["listing_id"]))])
        return pd.concat(out, ignore_index=True)

    def _last_weeks_missing(self, spans: pd.DataFrame) -> pd.DataFrame:
        """The ``spans`` of members that left the market lately and whose prices stop before the month they left in.

        LSEG can have no prices under a RIC it has just respelled (MarketAxess and Iridium on 2026-12-23, weeks after
        their last bar here); a later refresh starts after the gap, so they are asked for a history until they have it:
        a week without a bar before that month is a gap.
        """
        month = pd.to_datetime(spans["ric"].map(lambda r: rics.retired_on(str(r))))
        end = pd.Timestamp(self.end)
        lately = spans[month >= end - pd.Timedelta(days=LEFT_LATELY_DAYS)]
        p = schema.price_bar
        with self.engine.connect() as conn:
            newest = {
                int(i): pd.Timestamp(day)
                for chunk in _id_chunks(lately["listing_id"].unique().tolist())
                for i, day in conn.execute(
                    sa.select(p.c.listing_id, sa.func.max(p.c.trade_date))
                    .where(p.c.vendor_id == vendor_id(VENDOR), p.c.listing_id.in_(chunk))
                    .group_by(p.c.listing_id)
                ).all()
            }
        held = pd.to_datetime(lately["listing_id"].map(newest))
        began = month[lately.index]
        missing = (lately["last"] >= held) & (held < began - pd.Timedelta(days=7))
        return lately[missing].assign(last=began[missing] + pd.offsets.MonthEnd(0))

    def _price_windows(
        self,
        spans: pd.DataFrame,
        since: dt.date | None,
        ids: dict[str, int],
        report: StepReport,
        *,
        again: bool = False,
    ) -> None:
        """:meth:`prices` for ``spans``: histories window by window (a build), else ``get_data`` from ``since``.

        ``again``: ask also a listing whose prices reach the end of its window, as what it lacks lies before them.
        """
        first = pd.Timestamp(since) if since else pd.Timestamp(self.start) - pd.Timedelta(days=HISTORY_DAYS)
        last = pd.Timestamp(self.end)
        for lo, hi in price_windows(first, last):
            alive = spans[(spans["first"] <= hi) & (spans["last"] >= lo)]
            window = {"start": lo.date().isoformat(), "end": hi.date().isoformat()}
            wanted = sorted(alive["ric"].unique())
            if since is None:
                done = set() if again else self._priced_through(lo, hi, alive)
                wanted = [r for r in wanted if ids.get(r) not in done]
            levels = [r for r in wanted if r.startswith(".")]  # index levels: no volume, asked apart
            shares = [r for r in wanted if not r.startswith(".")]
            chunks = [shares[i : i + PRICE_CHUNK] for i in range(0, len(shares), PRICE_CHUNK)]
            if since is None:
                requests = [(chunk, list(self.market.history_fields)) for chunk in chunks]
            else:  # a refresh's few days: get_data costs one request a call, a history one per RIC
                daily = {"SDate": window["start"], "EDate": window["end"], **f.DAILY_PARAMS}
                requests = []
                for chunk in chunks:
                    batch_id, raw = self.fetch("prices", chunk, list(self.market.daily_fields), daily, report)
                    bars = norm.daily_prices(raw, window["start"], window["end"])
                    held = self._closes_between(chunk, ids, lo, hi)
                    good = norm.closes_agree(bars[["ric", "trade_date", "close"]], held)
                    # a RIC with nothing new (a retired code of a live line) has nothing to verify or to ask
                    others = [r for r in chunk if r in set(bars["ric"]) and r not in good]
                    requests += [(others, list(self.market.history_fields))] if others else []
                    asked = int(report.notes.get("refreshed_by_history", 0))
                    report.notes["refreshed_by_history"] = asked + len(others)
                    self._write_new(bars[bars["ric"].isin(good)], ids, batch_id, report)
            requests += [(levels, f.LEVEL_HISTORY_FIELDS)] if levels else []
            for chunk, fields_ in requests:
                batch_id, raw = self.fetch(
                    "prices", chunk, fields_, window, report, history=True, also_from=self.market.history_also_from
                )
                self._write_new(norm.price_bars(raw), ids, batch_id, report)
            log.info("LSEG prices %s..%s: %d listings, %d RICs asked", lo.date(), hi.date(), len(alive), len(wanted))

    @staticmethod
    def _retired_last_days(conn: Connection) -> pd.Series:
        """``listing_id`` -> last trading day (``delisted_on``) of every retired listing that has one."""
        rows = conn.execute(
            sa.text(
                "SELECT listing_id, delisted_on FROM core.listing WHERE delisted_on IS NOT NULL "
                f"AND listing_id IN ({RETIRED_LISTINGS})"
            )
        ).all()
        return pd.Series({int(i): pd.Timestamp(d) for i, d in rows}, dtype="datetime64[ns]")

    def _close_retired(self, conn: Connection) -> None:
        """Retired listings get ``delisted_on`` and a ticker dated to their lifetime; live ones a ticker dated sooner.

        A listing is retired when every RIC it ever had is retired (a renamed share line keeps its old RIC as an
        alias and is still live). Its ticker is valid from its first price to its last, so another vendor naming the
        company by ticker and date (Norgate's ``LEH-200809``) finds it - and not today's holder of that ticker; one
        that has just retired held its ticker with no dates, and gets the same ones. A live
        listing's ticker that a retired one held before it is dated from the live one's first trade.
        """
        retired = RETIRED_LISTINGS
        own = ", ".join(f"'{m}'" for m in sorted(rics.OWN_TICKER_MICS))
        conn.execute(
            sa.text(
                "UPDATE l SET delisted_on = p.last_day FROM core.listing l JOIN ("
                "SELECT listing_id, MAX(trade_date) AS last_day FROM equity.price_bar WHERE vendor_id = :v "
                f"GROUP BY listing_id) p ON p.listing_id = l.listing_id WHERE l.listing_id IN ({retired}) "
                "AND (l.delisted_on IS NULL OR l.delisted_on <> p.last_day)"
            ),
            {"v": vendor_id(VENDOR)},
        )
        # a leaver LSEG's event list missed (a company bought: S&P 600 members most often) is a member until its last
        # trade, not for ever
        conn.execute(
            sa.text(
                "UPDATE m SET end_date = DATEADD(day, 1, l.delisted_on) FROM equity.index_membership m "
                "JOIN core.listing l ON l.listing_id = m.listing_id "
                f"WHERE m.vendor_id = :v AND m.end_date IS NULL AND l.listing_id IN ({retired}) "
                "AND l.delisted_on IS NOT NULL AND m.start_date <= l.delisted_on"
            ),
            {"v": vendor_id(VENDOR)},
        )
        conn.execute(
            sa.text(
                "UPDATE t SET valid_from = p.first_day, valid_to = DATEADD(day, 1, l.delisted_on) "
                "FROM core.identifier t JOIN core.listing l ON l.listing_id = t.entity_id JOIN ("
                "SELECT listing_id, MIN(trade_date) AS first_day FROM equity.price_bar WHERE vendor_id = :v "
                "GROUP BY listing_id) p ON p.listing_id = l.listing_id "
                "WHERE t.entity_type = 'listing' AND t.id_type = 'TICKER' AND t.valid_to IS NULL "
                f"AND l.listing_id IN ({retired}) AND l.delisted_on IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM core.identifier d WHERE d.id_type = 'TICKER' AND d.value = t.value "
                "AND d.market = t.market AND d.valid_from = p.first_day AND d.identifier_id <> t.identifier_id)"
            ),
            {"v": vendor_id(VENDOR)},
        )
        # one dated when only a part of its prices was in: a build in windows, last weeks that LSEG sent later
        conn.execute(
            sa.text(
                "UPDATE t SET valid_to = DATEADD(day, 1, l.delisted_on) FROM core.identifier t "
                "JOIN core.listing l ON l.listing_id = t.entity_id "
                "WHERE t.entity_type = 'listing' AND t.id_type = 'TICKER' AND t.vendor_id = :v "
                f"AND t.valid_to <= l.delisted_on AND l.listing_id IN ({retired}) "
                "AND NOT EXISTS (SELECT 1 FROM core.identifier d WHERE d.entity_type = 'listing' "
                "AND d.id_type = 'TICKER' AND d.entity_id = t.entity_id AND d.identifier_id <> t.identifier_id)"
            ),
            {"v": vendor_id(VENDOR)},
        )
        # an undated one beside the dated (Valaris, VAL since 2021 and Valspar's before) says nothing more
        conn.execute(
            sa.text(
                "DELETE t FROM core.identifier t WHERE t.entity_type = 'listing' AND t.id_type = 'TICKER' "
                f"AND t.valid_to IS NULL AND t.entity_id IN ({retired}) AND EXISTS (SELECT 1 FROM core.identifier d "
                "WHERE d.entity_type = 'listing' AND d.id_type = 'TICKER' AND d.entity_id = t.entity_id "
                "AND d.value = t.value AND d.market = t.market AND d.valid_to IS NOT NULL)"
            )
        )
        lives = pd.DataFrame(
            conn.execute(
                sa.text(
                    "SELECT l.listing_id, i.value AS ric, MIN(p.trade_date) AS first_day, l.delisted_on, "
                    "MAX(CASE WHEN p.trade_date = l.delisted_on THEN p.batch_id END) AS batch_id "
                    "FROM core.listing l JOIN core.identifier i ON i.entity_type = 'listing' "
                    "AND i.entity_id = l.listing_id AND i.id_type = 'RIC' "
                    "JOIN equity.price_bar p ON p.listing_id = l.listing_id AND p.vendor_id = :v "
                    f"WHERE l.listing_id IN ({retired}) AND l.instrument_type = 'equity' AND l.delisted_on IS NOT NULL "
                    f"AND (l.exchange_mic IS NULL OR l.exchange_mic NOT IN ({own})) "  # RICs that do not spell tickers
                    "GROUP BY l.listing_id, i.value, l.delisted_on"
                ),
                {"v": vendor_id(VENDOR)},
            ).all(),
            columns=["listing_id", "ric", "first_day", "delisted_on", "batch_id"],
        )
        if lives.empty:
            return
        lives = lives.sort_values("ric").drop_duplicates("listing_id", keep="last")  # one ticker per retired line
        add_identifiers(
            conn,
            pd.DataFrame(
                {
                    "entity_type": "listing",
                    "entity_id": lives["listing_id"],
                    "id_type": "TICKER",
                    "value": lives["ric"].map(rics.ticker),
                    "valid_from": pd.to_datetime(lives["first_day"]),
                    "valid_to": pd.to_datetime(lives["delisted_on"]) + pd.Timedelta(days=1),
                    "vendor_id": vendor_id(VENDOR),
                    "batch_id": lives["batch_id"],  # the answer that showed its last day
                }
            ),
            batch_id=None,
        )
        # a live share's ticker held by a retired one before it: valid from the live share's first trade, not for
        # ever (Valaris has been VAL since 2019; Valspar was VAL until 2017)
        conn.execute(
            sa.text(
                """
                UPDATE t SET valid_from = f.first_day
                FROM core.identifier t
                JOIN (SELECT listing_id, MIN(trade_date) AS first_day FROM equity.price_bar WHERE vendor_id = :v
                      GROUP BY listing_id) f ON f.listing_id = t.entity_id
                WHERE t.entity_type = 'listing' AND t.id_type = 'TICKER' AND t.valid_to IS NULL
                  AND t.valid_from < f.first_day
                  AND EXISTS (SELECT 1 FROM core.identifier o WHERE o.entity_type = 'listing' AND o.id_type = 'TICKER'
                              AND o.value = t.value AND o.market = t.market AND o.entity_id <> t.entity_id
                              AND o.valid_to IS NOT NULL AND o.valid_to <= f.first_day)
                  AND NOT EXISTS (SELECT 1 FROM core.identifier d WHERE d.id_type = 'TICKER' AND d.value = t.value
                                  AND d.market = t.market AND d.valid_from = f.first_day)
                """
            ),
            {"v": vendor_id(VENDOR)},
        )

    def _priced_through(self, lo: pd.Timestamp, hi: pd.Timestamp, alive: pd.DataFrame) -> set[int]:
        """Listings whose LSEG prices in ``[lo, hi]`` reach the end of their part of it (within a fortnight).

        A listing priced only for part of the window (a run of one-year windows stopped in 2014) is not done: its
        newest bar is too early. One that stopped trading before it left the index is asked again each build - a
        request per such listing.
        """
        p = schema.price_bar
        with self.engine.connect() as conn:
            newest = dict(
                conn.execute(
                    sa.select(p.c.listing_id, sa.func.max(p.c.trade_date))
                    .where(p.c.vendor_id == vendor_id(VENDOR), p.c.trade_date.between(lo.date(), hi.date()))
                    .group_by(p.c.listing_id)
                ).all()
            )
            # India: a retired line with prices in the window was asked for the whole of it - Indian shares are often
            # suspended for months before they are delisted, and each resumed build would ask them all again
            retired = (
                {int(i) for (i,) in conn.execute(sa.text(RETIRED_LISTINGS)).all()} if self.market.discovery else set()
            )
        needed = alive.groupby("listing_id")["last"].max().where(lambda d: d <= hi, hi)
        slack = pd.Timedelta(days=DONE_TOLERANCE_DAYS)
        return {
            lid
            for lid, day in zip(needed.index.astype(int), needed, strict=True)
            if lid in newest and (pd.Timestamp(newest[lid]) >= day - slack or lid in retired)
        }

    def _write_new(self, bars: pd.DataFrame, ids: dict[str, int], batch_id: int, report: StepReport) -> None:
        """Write a price answer unless it was written before (a resumed load does not rewrite what it wrote)."""
        with self.engine.connect() as conn:
            if status(conn, batch_id) == "normalized":
                return
        self._write_bars(bars, ids, batch_id, report)

    def _write_bars(self, bars: pd.DataFrame, ids: dict[str, int], batch_id: int, report: StepReport) -> None:
        level = bars["ric"].map(rics.is_index).astype(bool)
        currency = pd.Series(self.market.price_currency, index=bars.index).mask(level, self.market.level_currency)
        if "currency" in bars.columns:  # the answer says what each price is quoted in (London's refresh)
            currency = bars["currency"].where(bars["currency"].notna() & ~level, currency)
        rows = bars.assign(listing_id=bars["ric"].map(ids), vendor_id=vendor_id(VENDOR), currency=currency)
        rows = rows.dropna(subset=["listing_id"]).drop(columns="ric")
        with self.engine.begin() as conn:
            report.add(
                "price_bars",
                upsert(conn, schema.price_bar, rows, key=["listing_id", "vendor_id", "trade_date"], batch_id=batch_id),
            )
            mark(conn, batch_id, "normalized")

    # ------------------------------------------------------------ 3. dividends and splits

    def equities(self) -> list[str]:
        """Every share RIC of this market we hold a listing for (investment trusts too: they are index members)."""
        return sorted(r for r in self.listing_ids() if not rics.is_index(r))

    def actions(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Dividends; splits confirmed by the price (or the share count) and spin-offs.

        From the first price on (:data:`HISTORY_DAYS` before the start), not the start: a split or dividend in the
        prices' first year would otherwise be missing from the returns and momentum the start's research reads (until
        2026-11-14 they began at the start, and ten S&P 500 splits of January 2005 were booked as halvings). A refresh
        asks the last year again, at no more requests: LSEG's window goes by an earlier day than the ex-date, it seems
        the announcement's. Bosch's split of 2026-12-23 was in no answer asked from the first of that month, nor were
        four others and a spin-off (until 2026-12-27).
        """
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        ids = self.listing_ids()
        unverified = by_count = 0
        for chunk, first in self.asks(
            self.bucket_count("actions"), since, years_before=1, days_before_start=HISTORY_DAYS
        ):
            window = {"SDate": first, "EDate": self.end}
            batch_id, raw = self.fetch("dividends", chunk, list(self.market.dividend_fields), window, report)
            div = norm.dividends(raw).assign(action_type="cash_dividend", ratio=None)
            fields_ = list(self.market.capital_change_fields)
            changes_id, raw = self.fetch("capital_changes", chunk, fields_, window, report)
            closes = self._closes(chunk, ids)
            changes = norm.capital_changes(
                raw,
                closes,
                columns=self.market.capital_change_columns,
                days_after=self.market.split_days_after,
                confirm_share=self.market.split_confirm_share,
            )
            by_price = int(changes["verified"].sum())
            changes = norm.confirm_by_share_count(
                changes,
                closes,
                self._counts(chunk, ids),
                days_after=self.market.split_days_after,
                held=self._held_splits(chunk, ids),
                jump=self.market.split_jump,
            )
            by_count += int(changes["verified"].sum()) - by_price
            unverified += int((~changes["verified"]).sum())
            # a split the price does not confirm is not one: a real split always shows in unadjusted prices, and a
            # phantom one (Covidien's "100-for-1" of 2011-03-21) would multiply that day's return a hundredfold
            confirmed = changes[changes["verified"]].drop(columns="verified")
            rows = stacked([div, confirmed.assign(amount=None)])
            rows = rows.assign(listing_id=rows["ric"].map(ids), vendor_id=vendor_id(VENDOR)).dropna(
                subset=["listing_id"]
            )
            with self.engine.begin() as conn:
                report.add(
                    "corporate_actions",
                    upsert(
                        conn,
                        schema.corporate_action,
                        rows.drop(columns="ric"),
                        key=["listing_id", "vendor_id", "action_type", "ex_date"],
                        batch_id=batch_id,
                    ),
                )
                for read in (batch_id, changes_id):
                    mark(conn, read, "normalized")
        report.notes["splits_left_out_unconfirmed_by_price"] = unverified
        report.notes["splits_confirmed_by_share_count"] = by_count
        return report

    def _of_chunk(
        self, chunk: list[str], ids: dict[str, int], table: sa.Table, *columns: str, **where: object
    ) -> pd.DataFrame:
        """``[ric, *columns]``: LSEG's rows of ``table`` for the chunk's listings, under the chunk's codes."""
        listing = {ids[r]: r for r in chunk if r in ids}
        if not listing:
            return pd.DataFrame(columns=["ric", *columns])
        t = table
        query = sa.select(t.c.listing_id, *(t.c[c] for c in columns)).where(
            t.c.listing_id.in_(list(listing)),
            t.c.vendor_id == vendor_id(VENDOR),
            *(t.c[k] == v for k, v in where.items()),
        )
        with self.engine.connect() as conn:
            out = pd.DataFrame(conn.execute(query).all(), columns=["listing_id", *columns])
        return out.assign(ric=out["listing_id"].map(listing)).drop(columns="listing_id")

    def _closes(self, chunk: list[str], ids: dict[str, int]) -> pd.DataFrame:
        out = self._of_chunk(chunk, ids, schema.price_bar, "trade_date", "close")
        return out.assign(trade_date=pd.to_datetime(out["trade_date"]))

    def _closes_between(
        self, chunk: list[str], ids: dict[str, int], lo: pd.Timestamp, hi: pd.Timestamp
    ) -> pd.DataFrame:
        """``[ric, trade_date, close]``: the stored closes in ``[lo, hi]`` of each RIC's listing (aliases too)."""
        codes = pd.DataFrame([(r, ids[r]) for r in chunk if r in ids], columns=["ric", "listing_id"])
        p = schema.price_bar
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(p.c.listing_id, p.c.trade_date, p.c.close).where(
                    p.c.listing_id.in_(codes["listing_id"].unique().tolist() or [-1]),
                    p.c.vendor_id == vendor_id(VENDOR),
                    p.c.trade_date.between(lo.date(), hi.date()),
                )
            ).all()
        held = pd.DataFrame(rows, columns=["listing_id", "trade_date", "close"])
        out = codes.merge(held, on="listing_id")
        return out.assign(trade_date=pd.to_datetime(out["trade_date"]), close=out["close"].astype(float))[
            ["ric", "trade_date", "close"]
        ]

    def _counts(self, chunk: list[str], ids: dict[str, int]) -> pd.DataFrame:
        """``[ric, as_of_date, shares]`` outstanding - none yet on a build's first pass (``shares`` comes later)."""
        out = self._of_chunk(chunk, ids, schema.share_count, "as_of_date", "shares", kind="outstanding")
        return out.assign(as_of_date=pd.to_datetime(out["as_of_date"]), shares=out["shares"].astype(float))

    def _held_splits(self, chunk: list[str], ids: dict[str, int]) -> pd.DataFrame:
        """``[ric, ex_date, ratio]``: the splits and spin-offs already stored for the chunk's listings."""
        a = schema.corporate_action
        held = [
            self._of_chunk(chunk, ids, a, "ex_date", "ratio", action_type=kind)
            .dropna(subset=["ratio"])
            .astype({"ratio": float})
            for kind in ("split", "spinoff")
        ]
        return pd.concat([h for h in held if len(h)] or held[:1], ignore_index=True)

    def fx(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Daily exchange rates of the currencies this market's dividends are declared in, and of its own.

        Each is an ``fx`` listing - one unit of the currency, priced in US dollars - so research can turn a dividend
        into its universe's currency on the ex-date. A currency without a known RIC (:data:`~.fields.FX_RICS`) is
        noted, not guessed.
        """
        report = report or StepReport()
        a = schema.corporate_action
        mine = sorted(set(self.listing_ids().values()))
        with self.engine.connect() as conn:
            declared = {
                str(c)
                for c, listing in conn.execute(
                    sa.select(a.c.currency, a.c.listing_id)
                    .where(a.c.vendor_id == vendor_id(VENDOR), a.c.currency.is_not(None))
                    .distinct()
                ).all()
                if listing in mine
            }
        wanted = (declared | {self.market.level_currency} | set(self.market.quote_currencies)) - {"USD"}
        report.notes["fx_unknown_currencies"] = sorted(wanted - set(f.FX_RICS))
        quotes = {f.FX_RICS[c][0]: c for c in sorted(wanted & set(f.FX_RICS))}
        if not quotes:
            return report
        frame = pd.DataFrame(
            {
                "anchor": list(quotes),
                "issuer_anchor": None,
                "issuer_name": None,
                "name": [f"{c} in US dollars" for c in quotes.values()],
                "instrument_type": "fx",
                "currency": list(quotes.values()),
            }
        )
        in_dollars = {f.FX_RICS[c][0]: f.FX_RICS[c][1] for c in quotes.values()}
        first = pd.Timestamp(since) if since else pd.Timestamp(self.start) - pd.Timedelta(days=HISTORY_DAYS)
        ids: dict[str, int] = {}
        for lo, hi in price_windows(first, pd.Timestamp(self.end)):
            window = {"start": lo.date().isoformat(), "end": hi.date().isoformat()}
            batch_id, raw = self.fetch("fx", sorted(quotes), f.FX_HISTORY_FIELDS, window, report, history=True)
            if not ids:  # the listings name the first answer that priced them
                with self.engine.begin() as conn:
                    ids = ensure_listings(
                        conn, frame, anchor_type="RIC", issuer_anchor_type="CUSIP", vendor=VENDOR, batch_id=batch_id
                    ).listing_ids
            with self.engine.connect() as conn:
                if status(conn, batch_id) == "normalized":
                    continue
            bars = norm.fx_bars(raw, in_dollars)
            rows = bars.assign(listing_id=bars["ric"].map(ids), vendor_id=vendor_id(VENDOR), currency="USD")
            with self.engine.begin() as conn:
                report.add(
                    "fx_bars",
                    upsert(
                        conn,
                        schema.price_bar,
                        rows.dropna(subset=["listing_id"]).drop(columns="ric"),
                        key=["listing_id", "vendor_id", "trade_date"],
                        batch_id=batch_id,
                    ),
                )
                mark(conn, batch_id, "normalized")
        return report

    def pounds_per_unit(self) -> pd.DataFrame:
        """``date x currency``: the value of one unit in the market's currency, from the ``fx`` listings' rates.

        Its sub-unit too (pence: a hundredth); dollars from the market's own rate (each rate is in dollars per unit).
        """
        own = self.market.level_currency
        p, t = schema.price_bar, core_schema.listing
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(t.c.currency, p.c.trade_date, p.c.close)
                .join(t, t.c.listing_id == p.c.listing_id)
                .where(t.c.instrument_type == "fx")
            ).all()
        dollars = pd.DataFrame(rows, columns=["currency", "trade_date", "close"]).pivot_table(
            index="trade_date", columns="currency", values="close", aggfunc="last"
        )
        dollars.index = pd.DatetimeIndex(pd.to_datetime(dollars.index))
        if own not in dollars.columns:
            return pd.DataFrame()
        out = dollars.div(dollars[own], axis=0).assign(USD=1.0 / dollars[own])
        return out.assign(**{norm.PENCE: 0.01} if own == "GBP" else {}).sort_index().ffill()

    def quotes(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Each London bar's currency: today's quote (``CF_CURR``), and before a change of quote currency the earlier.

        Only listings that need it are read back: those quoted today in something else than the market's sub-unit, and
        those with a day's move over 5x (:func:`~.normalize.quote_currencies`). A listing's own currency becomes its
        latest bar's.
        """
        report = report or StepReport()
        ids = self.listing_ids()
        live = [r for r in self.equities() if not rics.is_retired(r)]
        today = dt.date.today().isoformat()
        now: dict[int, str] = {}
        used: list[int] = []
        for chunk in buckets(live, self.bucket_count("instruments")):
            batch_id, raw = self.fetch("quote_currency", chunk, f.QUOTE_CURRENCY_FIELDS, {}, report, as_of=today)
            used.append(batch_id)
            for ric, currency in norm.current_currencies(raw).itertuples(index=False):
                now[ids[ric]] = str(currency)
        rates = self.pounds_per_unit()
        if rates.empty:
            report.notes["quotes"] = "no exchange rates: run the fx step first"
            return report
        mine = set(ids.values())
        default = self.market.price_currency
        with self.engine.connect() as conn:
            jumpers = {
                int(i)
                for (i,) in conn.execute(
                    sa.text(
                        "SELECT DISTINCT listing_id FROM (SELECT listing_id, [close], LAG([close]) OVER "
                        "(PARTITION BY listing_id ORDER BY trade_date) AS prev FROM equity.price_bar "
                        "WHERE vendor_id = :v) x "
                        "WHERE prev > 0 AND [close] > 0 AND ABS(LOG([close] / prev)) > LOG(5.0)"
                    ),
                    {"v": vendor_id(VENDOR)},
                ).all()
            }
            t = core_schema.listing
            stored = {int(i): c for i, c in conn.execute(sa.select(t.c.listing_id, t.c.currency)).all() if i in mine}
        elsewhere = {i for i, c in now.items() if c != default or stored.get(i) != c}
        todo = sorted((jumpers | elsewhere) & mine)
        changed = 0
        p, a, s = schema.price_bar, schema.corporate_action, schema.share_count
        for listing_id in todo:
            with self.engine.connect() as conn:
                bars = pd.DataFrame(
                    conn.execute(
                        sa.select(p.c.trade_date, p.c.close, p.c.currency)
                        .where(p.c.listing_id == listing_id, p.c.vendor_id == vendor_id(VENDOR))
                        .order_by(p.c.trade_date)
                    ).all(),
                    columns=["trade_date", "close", "currency"],
                )
                quiet = {
                    pd.Timestamp(d)
                    for (d,) in conn.execute(
                        sa.select(a.c.ex_date).where(
                            a.c.listing_id == listing_id, a.c.action_type.in_(["split", "spinoff"])
                        )
                    ).all()
                }
                # a capital change LSEG has no action for still shows in the line's own share count
                counted = conn.execute(
                    sa.select(s.c.as_of_date, s.c.shares).where(
                        s.c.listing_id == listing_id, s.c.vendor_id == vendor_id(VENDOR), s.c.kind == "outstanding"
                    )
                ).all()
            if bars.empty:
                continue
            counts = pd.Series(
                [float(v) for _, v in counted], index=pd.DatetimeIndex([pd.Timestamp(d) for d, _ in counted])
            )
            found = norm.quote_currencies(bars, now.get(listing_id, default), rates, quiet, counts)
            moved = bars.assign(currency=found)[found != bars["currency"]]
            latest = str(found.iloc[-1])
            with self.engine.begin() as conn:
                if len(moved):
                    upsert(
                        conn,
                        schema.price_bar,
                        moved[["trade_date", "currency"]].assign(listing_id=listing_id, vendor_id=vendor_id(VENDOR)),
                        key=["listing_id", "vendor_id", "trade_date"],
                        batch_id=used[0] if used else None,
                    )
                if stored.get(listing_id) != latest:  # its bars may say so already: a refresh's come with their own
                    upsert(
                        conn,
                        core_schema.listing,
                        pd.DataFrame({"listing_id": [listing_id], "currency": [latest]}),
                        key=["listing_id"],
                    )
            changed += len(moved) > 0
        with self.engine.begin() as conn:
            for read in used:
                mark(conn, read, "normalized")
        report.notes["quotes"] = {"listings_read": len(todo), "listings_with_other_currencies": changed}
        return report

    # ------------------------------------------------------------ 4. share counts

    def shares(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Monthly share counts per share class and the free float."""
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        ids = self.listing_ids()
        for chunk, first in self.asks(self.bucket_count("shares"), since):
            window = {"SDate": first, "EDate": self.end, **f.MONTHLY}
            batch_id, shares_raw = self.fetch("shares_outstanding", chunk, f.SHARES_FIELDS, window, report)
            float_id, float_raw = self.fetch("free_float", chunk, f.FREE_FLOAT_FIELDS, window, report)
            counts = norm.share_counts(shares_raw, float_raw)
            rows = counts.assign(listing_id=counts["ric"].map(ids), vendor_id=vendor_id(VENDOR)).dropna(
                subset=["listing_id"]
            )
            with self.engine.begin() as conn:
                report.add(
                    "share_counts",
                    upsert(
                        conn,
                        schema.share_count,
                        rows.drop(columns="ric"),
                        key=["listing_id", "vendor_id", "kind", "as_of_date"],
                        batch_id=batch_id,
                    ),
                )
                for read in (batch_id, float_id):
                    mark(conn, read, "normalized")
        return report

    # ------------------------------------------------------------ 5. statements

    def statements(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Quarterly statements as company facts, dated by their first announcement (London: half-years)."""
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        if self.market.statement_frequency is not None:
            return self._first_reported(since, report)
        ids = self.listing_ids()
        with self.engine.connect() as conn:
            issuer_of = dict(
                conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.issuer_id)).all()
            )
        for chunk, first in self.asks(BUCKETS["statements"], since, years_before=1):
            window = {"SDate": first, "EDate": self.end, **f.QUARTERLY}
            in_dollars = {**window, **f.STATEMENT_PARAMS}
            announced_id, announced_raw = self.fetch("announcements", chunk, f.ANNOUNCEMENT_FIELDS, window, report)
            batch_id, raw = self.fetch("statements", chunk, f.STATEMENT_FIELDS, in_dollars, report)
            facts = norm.statements(raw, norm.announcements(announced_raw))
            facts = facts.assign(issuer_id=facts["ric"].map(ids).map(issuer_of), vendor_id=vendor_id(VENDOR))
            facts = facts.dropna(subset=["issuer_id"]).drop_duplicates(
                ["issuer_id", "item", "period_type", "period_end", "published_at"]  # two share classes, one company
            )
            with self.engine.begin() as conn:
                report.add(
                    "financial_facts",
                    upsert(
                        conn,
                        schema.financial_fact,
                        facts.drop(columns="ric"),
                        key=["issuer_id", "vendor_id", "item", "period_type", "period_end", "published_at"],
                        batch_id=batch_id,
                        insert_only=True,  # the first figure we saw stays: later restatements do not overwrite it
                    ),
                )
                for read in (batch_id, announced_id):
                    mark(conn, read, "normalized")
        return report

    def _first_reported(self, since: dt.date | None, report: StepReport) -> StepReport:
        """Interim periods (London's half-years, India's quarters) and fiscal years as first reported.

        In the market's currency at each period's rate. A period is inside a request's window by its announcement, so a
        refresh asks from a year before ``since``: a fiscal year announced months after it ended is still caught.
        """
        frequency = str(self.market.statement_frequency)
        interim = {"Period": f"{frequency}0", "Frq": frequency, "ReportingState": "Orig"}
        yearly = {"Period": "FY0", "Frq": "FY", "ReportingState": "Orig"}
        dataset, months = {"FS": ("statements_halves", 6), "FQ": ("statements_quarters", 3)}[frequency]
        ids = self.listing_ids()
        with self.engine.connect() as conn:
            issuer_of = dict(
                conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.issuer_id)).all()
            )
        currency = {"Curn": self.market.level_currency}
        for chunk, first in self.asks(self.bucket_count("statements"), since, years_before=1):
            window = {"SDate": first, "EDate": self.end}
            periods_id, periods = self.fetch(
                dataset, chunk, f.UK_STATEMENT_FIELDS, {**window, **interim, **currency}, report
            )
            years_id, years = self.fetch(
                "statements_years", chunk, f.UK_STATEMENT_FIELDS, {**window, **yearly, **currency}, report
            )
            facts = norm.first_reported_statements(periods, years, unit=self.market.level_currency, months=months)
            facts = facts.assign(issuer_id=facts["ric"].map(ids).map(issuer_of), vendor_id=vendor_id(VENDOR))
            facts = facts.dropna(subset=["issuer_id"]).drop_duplicates(
                ["issuer_id", "item", "period_type", "period_end", "published_at"]  # two share lines, one company
            )
            with self.engine.begin() as conn:
                report.add(
                    "financial_facts",
                    upsert(
                        conn,
                        schema.financial_fact,
                        facts.drop(columns="ric"),
                        key=["issuer_id", "vendor_id", "item", "period_type", "period_end", "published_at"],
                        batch_id=periods_id,
                        insert_only=True,
                    ),
                )
                for read in (periods_id, years_id):
                    mark(conn, read, "normalized")
        return report

    # ------------------------------------------------------------ 6. yearly statement items

    def announcements_held(self) -> pd.DataFrame:
        """``[ric, period_end, announced_at]``: when each period LSEG reported was first announced, from step 5's facts.

        Read from the facts already stored - asking LSEG again would cost a request per bucket.
        """
        fact = schema.financial_fact
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(fact.c.issuer_id, fact.c.period_end, sa.func.min(fact.c.published_at))
                .where(fact.c.vendor_id == vendor_id(VENDOR), fact.c.item == "revenue")
                .group_by(fact.c.issuer_id, fact.c.period_end)
            ).all()
            issuer_of = dict(
                conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.issuer_id)).all()
            )
        held = pd.DataFrame(rows, columns=["issuer_id", "period_end", "announced_at"])
        rics_of = pd.DataFrame(
            [(ric, issuer_of.get(listing)) for ric, listing in self.listing_ids().items()], columns=["ric", "issuer_id"]
        )
        out = rics_of.merge(held, on="issuer_id")[["ric", "period_end", "announced_at"]]
        return out.assign(
            period_end=pd.to_datetime(out["period_end"]), announced_at=pd.to_datetime(out["announced_at"])
        )

    # ------------------------------------------------------------ India: the derived indices

    def members(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """India's indices derived by our size rule from the prices and counts loaded (:func:`_rule_members`)."""
        return _rule_members(self, report or StepReport())

    def annuals(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Yearly statement items, one field per request, as company facts dated by their year's announcement."""
        report = report or StepReport()
        ids = self.listing_ids()
        with self.engine.connect() as conn:
            issuer_of = dict(
                conn.execute(sa.select(core_schema.listing.c.listing_id, core_schema.listing.c.issuer_id)).all()
            )
        announced = self.announcements_held()
        asks = self.asks(BUCKETS["annuals"], since, years_before=1)
        for field_ in f.ANNUAL_ITEMS:
            for chunk, first in asks:
                window = {"SDate": first, "EDate": self.end, **f.YEARLY_STATEMENT_PARAMS}
                batch_id, raw = self.fetch("annual_statements", chunk, f.annual_fields(field_), window, report)
                facts = norm.annual_statement(raw, field_, announced)
                facts = facts.assign(issuer_id=facts["ric"].map(ids).map(issuer_of), vendor_id=vendor_id(VENDOR))
                facts = facts.dropna(subset=["issuer_id"]).drop_duplicates(
                    ["issuer_id", "item", "period_type", "period_end", "published_at"]
                )
                with self.engine.begin() as conn:
                    report.add(
                        "financial_facts",
                        upsert(
                            conn,
                            schema.financial_fact,
                            facts.drop(columns="ric"),
                            key=["issuer_id", "vendor_id", "item", "period_type", "period_end", "published_at"],
                            batch_id=batch_id,
                            insert_only=True,
                        ),
                    )
                    mark(conn, batch_id, "normalized")
        return report


class _MemberLists:
    """Who was in a market's indices on a day: today's lists as each load landed them, and LSEG's lists of past days.

    A past day's list is asked once, ever: the ~20 that London took on 2026-12-27 are read back by every load since.
    """

    def __init__(
        self, load: LsegLoad, index_ids: Mapping[str, int], ids: Mapping[str, int], report: StepReport
    ) -> None:
        self.load = load
        self.report = report
        self.ids = ids  # every code -> its listing
        self.chain = {index_ids[code]: chain for code, chain in load.market.chains.items()}
        self.landed = {index_id: self._landed(chain) for index_id, chain in self.chain.items()}
        self.batches: set[int] = set()  # the past lists' batches
        self._read: dict[tuple[int, pd.Timestamp, bool], set[int]] = {}
        self._retired: dict[str, list[tuple[pd.Timestamp, int]]] = {}  # a RIC before it retired -> (when, listing)
        for code, listing_id in ids.items():
            if (ended := rics.retired_on(code)) is not None:
                self._retired.setdefault(code.split("^", 1)[0], []).append((ended, listing_id))

    def _landed(self, chain: str) -> dict[pd.Timestamp, int]:
        """``{day: batch}``: the ``index_members`` answers for ``chain``, each asked on its day."""
        whom = request_key("index_members", [f"0#{chain}"], f.SNAPSHOT_FIELDS, {}).rsplit(":", 1)[1]
        b = core_schema.batch
        with self.load.engine.connect() as conn:
            rows = conn.execute(
                sa.select(b.c.source, b.c.batch_id).where(
                    b.c.vendor_id == vendor_id(VENDOR), b.c.dataset == "index_members", b.c.source.like(f"%:{whom}")
                )
            ).all()
        days = [(re.search(r'"as_of": "([0-9-]{10})"', str(source)), int(batch_id)) for source, batch_id in rows]
        return {pd.Timestamp(day.group(1)): batch_id for day, batch_id in days if day is not None}

    def members(self, index_id: int, day: pd.Timestamp, *, past: bool) -> set[int]:
        """The listings in the index on ``day``: by LSEG's list of that past day, or by the list landed on it."""
        key = (index_id, day, past)
        if key not in self._read:
            if past:
                asked = {"SDate": day.date().isoformat()}
                batch_id, raw = self.load.fetch(
                    "past_members", [self.chain[index_id]], f.PAST_MEMBER_FIELDS, asked, self.report
                )
                self.batches.add(batch_id)
                codes = norm.past_members(raw)
            else:
                with self.load.engine.connect() as conn:
                    batch = get_batch(conn, self.landed[index_id][day])
                codes = norm.members_today(read_frame(batch).drop(columns=REQUEST_COLUMN, errors="ignore"))
            self._read[key] = {i for c in codes if (i := self._listing(c, day)) is not None}
        return self._read[key]

    def _listing(self, code: str, day: pd.Timestamp) -> int | None:
        """The listing a list of ``day`` calls ``code``: LSEG may have respelled it since (``AES.N^L26``)."""
        ended = [(on, i) for on, i in self._retired.get(code, []) if on >= day.replace(day=1)]
        return self.ids.get(code) if code in self.ids or not ended else min(ended)[1]

    def first_members(self) -> set[tuple[int, int]]:
        """The ``(index_id, listing_id)`` in the first list of each index a load landed: the build's day."""
        return {(i, m) for i, days in self.landed.items() if days for m in self.members(i, min(days), past=False)}

    def shows(self, move: Move, day: pd.Timestamp, *, past: bool) -> bool:
        """Whether the lists of ``day`` have the share where today's have it.

        In the index it joined, or no longer in the one it left: either says so, as one of the two can be as blind to
        the move as the events are (``.FTSE``'s past lists). An empty list says nothing.
        """
        if move.joined is not None and move.listing_id in self.members(move.joined, day, past=past):
            return True
        left = set() if move.left is None else self.members(move.left, day, past=past)
        return bool(left) and move.listing_id not in left

    def day_of(self, move: Move) -> pd.Timestamp:
        """The day the move took effect.

        The first landed list that shows it says by when, the one before it since when; between the two, LSEG's lists
        of the review days say at which review. A share in no index by the events may never have left (a leave event
        that was another share's): the day of that event is tried too. No review shows it: the first list that does.
        """
        lists = self.landed[move.joined if move.joined is not None else move.left]  # type: ignore[index]
        days = sorted(d for d in lists if d > move.since)
        seen = first_day(days, lambda day: self.shows(move, day, past=False))
        if seen is None:
            return pd.Timestamp(dt.date.today())
        before = max([move.since, *(d for d in days if d < seen)])
        reviews = review_days(before, seen)
        if move.left is None and before == move.since:
            reviews = [move.since, *reviews]
        on = first_day(reviews, lambda day: self.shows(move, day, past=True))
        return seen if on is None else on


#: A discovered market's steps on a day no month end has passed since the last full refresh: prices, their actions and
#: exchange rates; the screen, listings, counts, statements and the derived indices wait for the month end.
DAILY_STEPS = ("prices", "actions", "fx")


def refresh_steps(engine: Engine, market: str, today: dt.date | None = None) -> tuple[str, ...]:
    """The steps a refresh of ``market`` runs today: all of them, or only a discovered market's daily ones.

    A market with index chains runs every step daily; India runs :data:`DAILY_STEPS`, unless its derived indices do not
    yet reach the last month end - then all of them.
    """
    chosen = MARKETS[market]
    if not chosen.discovery:
        return chosen.steps
    last = _last_month_end(today or dt.date.today())
    b = core_schema.batch
    with engine.connect() as conn:
        newest = conn.execute(
            sa.select(sa.func.max(b.c.source)).where(
                b.c.vendor_id == vendor_id(RULE_VENDOR),
                b.c.dataset == "rule_membership",
                b.c.source.like(f"{RULE_VERSION}: %"),
            )
        ).scalar()
    done = newest is not None and str(newest) >= f"{RULE_VERSION}: {last:%Y-%m}"
    return DAILY_STEPS if done else chosen.steps


def trial_market(market: Market, candidates: int) -> Market:
    """``market`` (a discovered one) narrowed to its ``candidates`` largest, each dataset's buckets scaled alike."""
    if not market.discovery:
        raise ValueError(f"market {market.code} has index chains: narrow a trial by its indices instead")
    share = candidates / market.candidate_cut
    scaled = {k: max(1, round(n * share)) for k, n in {**BUCKETS, **market.buckets}.items()}
    return replace(market, candidate_cut=candidates, buckets=scaled)


#: The vendor India's derived memberships are stored under: our own rule, not LSEG's.
RULE_VENDOR = "repository"


class ScreenMarginError(RuntimeError):
    """A derived index's smallest member is no larger than the largest company the screen left out."""


def _rule_members(load: LsegLoad, report: StepReport) -> StepReport:
    """India's indices by :data:`~equity_research.ingest.reference.IN_RULE`, replacing the ones stored (no requests).

    Reads the candidates' prices, share counts and splits from the database; ranks each complete month end since the
    start (:func:`~equity_research.ingest.membership.rank_segments`); checks that every month's smallest member is
    larger than the screen's cut (the ``candidate_cut``-th company value that month: a share never a candidate could
    not have been a member) - else stops, as the cut must widen; lands the spells under the repository; then the
    stored memberships of the three indices become them (a spell no longer derived is deleted).
    """
    rule = IN_RULE
    bars, counts, actions, last_trade = _rule_inputs(load)
    if bars.empty:
        report.notes["members"] = "no prices: run the prices step first"
        return report
    bars = bars.assign(trade_date=pd.to_datetime(bars["trade_date"]))
    close = bars.pivot_table(index="trade_date", columns="listing_id", values="close", aggfunc="last").astype(float)
    volume = bars.pivot_table(index="trade_date", columns="listing_id", values="volume", aggfunc="last").astype(float)
    days = trading_days(close)
    close, volume = close.reindex(days), volume.reindex(index=days, columns=close.columns)
    last = _last_month_end(load.end)
    month_ends = [m for m in rebalance_dates(days) if pd.Timestamp(load.start) <= m <= last]
    when = pd.DatetimeIndex(month_ends)
    counts = counts.assign(shares=counts["shares"].astype(float), as_of_date=pd.to_datetime(counts["as_of_date"]))
    actions = actions.assign(ratio=actions["ratio"].astype(float))
    own = latest_counts(counts[counts["kind"] == "outstanding"], actions, when, close.columns)
    floated = latest_counts(counts[counts["kind"] == "float"], actions, when, close.columns)
    assigned = rank_segments(close, volume, own, floated, month_ends=month_ends, rule=rule)
    report.notes["months_ranked"] = int(assigned["date"].nunique())
    report.notes["months_by_full_value"] = int(assigned.loc[assigned["basis"] == "full", "date"].nunique())
    short = _margin_failures(assigned, load.company_values_held(), load.market.candidate_cut)
    report.notes["screen_margin_failures"] = len(short)
    if load.market.candidate_cut < rule.size:
        report.notes["screen_margin"] = f"not checked: a trial's {load.market.candidate_cut} candidates"
    elif short:
        raise ScreenMarginError(
            f"{len(short)} month(s) whose smallest member is no larger than the screen's cut (first {short[0]:%Y-%m}): "
            "widen Market.candidate_cut"
        )
    spells = segment_spells(assigned, month_ends, last_trade)
    source = f"{RULE_VERSION}: {month_ends[-1]:%Y-%m-%d}" if month_ends else RULE_VERSION
    with load.engine.begin() as conn:
        _replace_rule_memberships(conn, spells, source, report)
    return report


def _rule_inputs(load: LsegLoad) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """``(bars, counts, actions, last trades)`` of the market's shares, as :func:`_rule_members` reads them."""
    with load.engine.connect() as conn:
        mine = set(load.listing_ids().values())
        equities = {
            int(i)
            for (i,) in conn.execute(
                sa.select(core_schema.listing.c.listing_id).where(core_schema.listing.c.instrument_type == "equity")
            ).all()
        } & mine
        ids = sorted(equities)
        p, s, a = schema.price_bar, schema.share_count, schema.corporate_action

        def read(table: sa.Table, *columns: str) -> pd.DataFrame:
            """LSEG's ``columns`` of ``table`` for the market's equities, :data:`ID_CHUNK` listings a query."""
            return pd.DataFrame(
                [
                    tuple(row)
                    for chunk in _id_chunks(ids)
                    for row in conn.execute(
                        sa.select(*(table.c[c] for c in columns)).where(
                            table.c.vendor_id == vendor_id(VENDOR), table.c.listing_id.in_(chunk)
                        )
                    ).all()
                ],
                columns=list(columns),
            )

        bars = read(p, "listing_id", "trade_date", "close", "volume")
        counts = read(s, "listing_id", "kind", "as_of_date", "shares")
        actions = read(a, "listing_id", "action_type", "ex_date", "ratio")
        last_trade = LsegLoad._retired_last_days(conn)
    return bars, counts, actions, last_trade


def _id_chunks(ids: Sequence[Any] | pd.Series) -> list[list[int]]:
    """``ids`` as lists of at most :data:`ID_CHUNK` ints, each within SQL Server's parameters for one statement."""
    values = [int(i) for i in ids]
    return [values[k : k + ID_CHUNK] for k in range(0, len(values), ID_CHUNK)]


def _replace_rule_memberships(conn: Connection, spells: pd.DataFrame, source: str, report: StepReport) -> None:
    """Land the derived spells under the repository, then make the stored memberships of the rule's indices them.

    A spell no longer derived is deleted, the rest upserted: a rerun on unchanged data writes nothing.
    """
    rule = IN_RULE
    index_ids = write_reference(conn)
    batch = land_frame(
        conn, vendor=RULE_VENDOR, dataset="rule_membership", source=source, frame=spells.assign(rule=RULE_VERSION)
    )
    rows = pd.DataFrame(
        {
            "index_id": spells["index"].map(index_ids),
            "listing_id": spells["listing_id"].astype(int),
            "start_date": spells["start_date"],
            "end_date": spells["end_date"],
            "vendor_id": vendor_id(RULE_VENDOR),
        }
    )
    t = schema.index_membership
    for code, _ in rule.segments:
        index_id = index_ids[code]
        own_rows = rows[rows["index_id"] == index_id]
        mine_rows = (t.c.index_id == index_id, t.c.vendor_id == vendor_id(RULE_VENDOR))
        held = {
            (int(i), pd.Timestamp(d))
            for i, d in conn.execute(sa.select(t.c.listing_id, t.c.start_date).where(*mine_rows))
        }
        derived = {
            (int(i), pd.Timestamp(d)) for i, d in zip(own_rows["listing_id"], own_rows["start_date"], strict=True)
        }
        gone = [{"listing_id": i, "start_date": d.date()} for i, d in sorted(held - derived)]
        if gone:
            conn.execute(
                sa.delete(t).where(
                    *mine_rows,
                    t.c.listing_id == sa.bindparam("listing_id"),
                    t.c.start_date == sa.bindparam("start_date"),
                ),
                gone,
            )
        report.notes["memberships_deleted"] = int(report.notes.get("memberships_deleted", 0)) + len(gone)
        report.add(
            "memberships",
            upsert(conn, t, own_rows, key=["index_id", "listing_id", "start_date"], batch_id=batch.batch_id),
        )
    mark(conn, batch.batch_id, "normalized")


def _margin_failures(assigned: pd.DataFrame, values: pd.DataFrame, cut: int) -> list[pd.Timestamp]:
    """The month ends whose smallest member's value is not above the ``cut``-th largest company value that month."""
    if assigned.empty or values.empty:
        return []
    v = values.assign(month=values["as_of_date"].dt.to_period("M"))
    v = v.sort_values("as_of_date").drop_duplicates(["ric", "month"], keep="last")
    edge = v.groupby("month")["value"].apply(lambda s: s.nlargest(cut).min() if len(s) >= cut else 0.0)
    smallest = assigned.groupby(assigned["date"].dt.to_period("M"))["value"].min()
    both = pd.concat([smallest.rename("member"), edge.rename("edge")], axis=1).dropna()
    return [p.to_timestamp(how="end").normalize() for p in both.index[both["member"] <= both["edge"]]]


def load_lseg(
    engine: Engine,
    *,
    start: str = START,
    end: str | None = None,
    since: dt.date | None = None,
    steps: Sequence[str] | None = None,
    client: LsegClient | None = None,
    market: str = "US",
    indices: Sequence[str] | None = None,
    candidates: int | None = None,
) -> dict[str, Any]:
    """Run ``steps`` (see the module docstring); returns a report with ``complete`` False when LSEG's limit stopped it.

    ``since`` turns a full load into a refresh: prices, actions and share counts from that day, statements from a
    year before it (late restatements and announcements); members and listings are always replayed in full, and a
    share that has just joined an index is asked for its whole history (:meth:`LsegLoad.asks`).
    ``market`` is a :data:`MARKETS` code; ``steps`` default to that market's. ``indices`` limits a trial build to some
    of the market's indices (``["FTSE100"]``); ``candidates`` a discovered market's (India's) to the companies among the
    ``candidates`` largest at some month end, its requests' buckets scaled down alike (:func:`trial_market`).
    """
    end = end or dt.date.today().isoformat()
    chosen = MARKETS[market]
    if indices is not None:
        chosen = replace(chosen, chains={code: chosen.chains[code] for code in indices})
    if candidates is not None:
        chosen = trial_market(chosen, candidates)
    steps = chosen.steps if steps is None else steps
    unknown = [s for s in steps if s not in chosen.steps]
    if unknown:
        raise ValueError(f"no step {unknown} for market {market}; its steps: {chosen.steps}")
    load = LsegLoad(engine, client or LsegClient(), start=start, end=end, market=chosen)
    report: dict[str, Any] = {"complete": False, "stopped": None, "market": market}
    report["candidate_cut"] = chosen.candidate_cut if chosen.discovery else None
    with ops.job("load_lseg" if market == "US" else f"load_lseg_{market.lower()}", engine) as run:
        try:
            for step in steps:
                progress = StepReport()
                try:
                    if step == "universe":
                        load.universe(progress)
                    else:
                        getattr(load, step)(since, progress)
                finally:
                    report[step] = progress.as_dict()  # also what a stopped step did before the stop
                log.info("LSEG %s: %s", step, report[step])
                again = REPLAYED_AFTER.get(step)
                if again in steps[: list(steps).index(step)]:
                    progress = StepReport()
                    if again == "universe":
                        load.universe(progress)
                    else:
                        load.actions(since, progress)  # the window it was asked for: read back, not asked again
                    report[f"{again}_after_{step}"] = progress.as_dict()
            report["complete"] = True
        except (ThrottledError, RunawayRequestError) as exc:
            report["stopped"] = f"{exc} - run the load again later: it continues where it stopped"
            log.warning(report["stopped"])
        report["requests"] = load.client.requests
        report["lseg_requests"] = load.client.lseg_requests
        allowance = load.client.allowance()
        report["allowance_left"] = None if allowance is None else allowance.get("daily_request_remaining")
        report["skipped_rics"] = load.client.skipped[:50]
        run.finish(rows=load.client.requests, detail=report)
    return report
