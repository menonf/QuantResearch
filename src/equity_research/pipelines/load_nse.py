"""Load the Nifty 500's own history from NSE's files: land them, replay them into our listings' memberships.

    load = NseLoad(engine)
    report = load.run()             # fetch what is new, then members
    report = load.members()         # no downloads: the files landed, read again

Steps:

1. **fetch** - each of NSE's files is landed in the raw zone (vendor ``nse``) as downloaded:

   * the change file, today's list, NSE's symbol-change, name-change and listed-shares files and the press release
     page: on every run (identical bytes land once: a rerun adds nothing);
   * each month's zip (April 2013 - March 2022), each press release since :data:`PRESS_FROM` whose title can concern
     the Nifty 500, each copy of the list the Internet Archive kept: once ever (their content never changes).

2. **members** - no downloads:

   * every landed file parsed (:mod:`~equity_research.ingest.vendors.nse.normalize`);
   * names, symbols and ISINs resolved to our NSE listings' companies, the events replayed and each complete list made
     to agree (:mod:`~equity_research.ingest.vendors.nse.history`), with this repository's corrections
     (``ingest/corrections/nse_names.csv``);
   * each company's spells held by its share line of the time, none before its first trade nor after its last;
   * landed (dataset ``membership``: the spells, the differences the lists made, the keys left unresolved), then the
     stored ``NIFTY500`` memberships (vendor ``nse``) become them - a spell no longer derived is deleted;
   * the cost tiers (:data:`~equity_research.ingest.reference.NSE_TIERS`): the members ranked each month end by our
     free-float value (:func:`~equity_research.ingest.membership.tier_members`), written under the repository;
   * the members we hold no listing for, matched to LSEG's own list of India's shares (the screen and the retired
     search the India load landed) by ISIN or symbol, landed as dataset ``member_rics`` with the days each is needed:
     the India load reads them as extra candidates (``LsegLoad.candidates``), so its next run fetches them, and the
     next ``members`` step finds them held.

Nothing here asks LSEG: a member it lacks waits for the India load.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Connection, Engine

from equity_research.data import schema
from equity_research.data.panels import latest_counts
from equity_research.ingest.corrections import read_nse_names
from equity_research.ingest.membership import (
    clip_to_first_trade,
    close_at_delisting,
    coalesce,
    segment_spells,
    tier_members,
    within,
)
from equity_research.ingest.reference import NSE_INDEX, NSE_TIER_VERSION, NSE_TIERS, write_reference
from equity_research.ingest.vendors.nse import VENDOR
from equity_research.ingest.vendors.nse import client as c
from equity_research.ingest.vendors.nse import history as h
from equity_research.ingest.vendors.nse import normalize as n
from equity_research.ingest.vendors.refinitiv import VENDOR as LSEG
from equity_research.ingest.vendors.refinitiv import normalize as lseg_norm
from research_core.data import ops
from research_core.data.db import schema as core_schema
from research_core.data.db.schema import vendor_id
from research_core.data.db.upsert import upsert
from research_core.data.raw_store import (
    Batch,
    dataset_batches,
    find_batch,
    get_batch,
    land_bytes,
    land_frame,
    mark,
    read_frame,
    status,
)

log = logging.getLogger(__name__)

#: the first and last month a zip of constituent lists holds the Nifty 500 (later zips have none)
MONTHS = ("2013-04", "2022-03")
#: press releases from here on (the change file stops at 2020-09-14; the overlap is replayed twice, harmlessly)
PRESS_FROM = dt.date(2020, 6, 1)
#: a title that can concern the Nifty 500: a replacement, an inclusion or exclusion, a demerger's adjustment
PRESS_KEEP = re.compile(
    r"replacement|exclusion of|inclusion of|changes? in (?:nifty )?ind|corporate (?:action )?adjustment"
    r"|revision in criteria",
    re.I,
)
PRESS_SKIP = re.compile(r"\bipo\b|sme|fixed income|bond|g-sec|gilt|sdl|money market|target maturity|waves|esg", re.I)
#: days of prices a member needs before it joins (momentum, volatility): as the India load's candidates
HISTORY_DAYS = 400
START = pd.Timestamp("2000-01-01")


@dataclass
class NseReport:
    """What a run did."""

    landed: dict[str, int] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """The report as one dict (what was landed, then the notes)."""
        return {"landed": self.landed, **self.notes}


def _months(first: str, last: str) -> list[str]:
    """``["Apr2013", ...]``: the zips' month names from ``first`` to ``last`` (``YYYY-MM``)."""
    return [p.strftime("%b%Y") for p in pd.period_range(first, last, freq="M")]


class NseLoad:
    """NSE's files -> the Nifty 500's memberships of our listings (the module docstring's steps)."""

    def __init__(self, engine: Engine, client: c.NseClient | None = None, *, today: dt.date | None = None) -> None:
        self.engine = engine
        self._client = client
        self.today = today or dt.date.today()

    @property
    def client(self) -> c.NseClient:
        """The HTTP client, made on first use (``members`` needs none)."""
        if self._client is None:
            self._client = c.NseClient()
        return self._client

    def run(self) -> NseReport:
        """Fetch what is new, then the members step."""
        report = NseReport()
        with ops.job("load_nse", self.engine):
            self.fetch(report)
            self.members(report)
        return report

    # ------------------------------------------------------------ 1. fetch

    def _land(self, report: NseReport, dataset: str, source: str, payload: bytes, name: str) -> Batch:
        with self.engine.begin() as conn:
            batch = land_bytes(conn, vendor=VENDOR, dataset=dataset, source=source, payload=payload, name=name)
        if batch.is_new:
            report.landed[dataset] = report.landed.get(dataset, 0) + 1
        return batch

    def _once(self, report: NseReport, dataset: str, source: str, name: str, get: Callable[[], bytes]) -> None:
        """Land ``source`` unless a batch of it is landed already (a file that never changes once published)."""
        with self.engine.connect() as conn:
            if find_batch(conn, vendor=VENDOR, dataset=dataset, source=source) is not None:
                return
        try:
            self._land(report, dataset, source, get(), name)
        except Exception as e:  # one missing file is reported, it does not stop the others
            report.notes.setdefault("not_fetched", []).append(f"{source}: {e}")

    def fetch(self, report: NseReport | None = None) -> NseReport:
        """Land what is new (the module docstring's step 1)."""
        report = report or NseReport()
        daily = (
            ("change_file", c.CHANGE_FILE_URL, "IndexInclExcl.xls"),
            ("current_list", c.LIST_URL, "ind_nifty500list.csv"),
            ("symbol_changes", c.SYMBOL_CHANGES_URL, "symbolchange.csv"),
            ("name_changes", c.NAME_CHANGES_URL, "namechange.csv"),
            ("equity_list", c.EQUITY_LIST_URL, "EQUITY_L.csv"),
            ("press_page", c.PRESS_PAGE_URL, "press-release.html"),
        )
        for dataset, url, name in daily:
            self._land(report, dataset, url, self.client.get(url), name)
        for month in _months(*MONTHS):
            url = c.MONTHLY_URL.format(month=month)
            self._once(report, "monthly_list", url, f"indices_data{month}.zip", partial(self.client.get, url))
        for row in self._relevant_releases().itertuples():
            url = c.PRESS_URL.format(path=row.path)
            name = str(row.path).rsplit("/", 1)[-1]
            self._once(report, "press_release", url, name, partial(self._pdf, url))
        for address in c.LIST_ADDRESSES:
            for timestamp, original in self.client.archived(address):
                url = c.ARCHIVE_COPY_URL.format(timestamp=timestamp, original=original)
                name = f"{timestamp}-{original.rsplit('/', 1)[-1]}"
                self._once(report, "archived_list", url, name, partial(self.client.archived_copy, timestamp, original))
        return report

    def _pdf(self, url: str) -> bytes:
        body = self.client.get(url)
        if not body.startswith(b"%PDF"):  # NSE answers a missing release with its home page
            raise n.NseFormatError("not a PDF")
        return body

    def _relevant_releases(self) -> pd.DataFrame:
        page = self._latest("press_page")
        if page is None:
            return pd.DataFrame(columns=["published", "path", "title"])
        listing = n.press_listing(page.path.read_text(encoding="utf-8", errors="replace"))
        with self.engine.begin() as conn:
            mark(conn, page.batch_id, "normalized")  # read: the releases it lists are chosen from it
        keep = (
            (listing["published"] >= pd.Timestamp(PRESS_FROM))
            & listing["title"].str.contains(PRESS_KEEP)
            & ~listing["title"].str.contains(PRESS_SKIP)
        )
        return listing[keep]

    # ------------------------------------------------------------ 2. members

    def _latest(self, dataset: str, vendor: str = VENDOR) -> Batch | None:
        with self.engine.connect() as conn:
            batches = dataset_batches(conn, vendor=vendor, dataset=dataset)
        return batches[-1] if batches else None

    def _all(self, dataset: str) -> list[tuple[Batch, str]]:
        """Every batch of ``dataset`` with its source, the latest per source."""
        b = core_schema.batch
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(b.c.batch_id, b.c.source)
                .where(b.c.vendor_id == vendor_id(VENDOR), b.c.dataset == dataset)
                .order_by(b.c.batch_id)
            ).all()
            latest = {str(s): int(i) for i, s in rows}
            return [(get_batch(conn, i), s) for s, i in sorted(latest.items(), key=lambda kv: kv[1])]

    def _fetched_on(self, batch: Batch) -> pd.Timestamp:
        b = core_schema.batch
        with self.engine.connect() as conn:
            when = conn.execute(sa.select(b.c.fetched_at).where(b.c.batch_id == batch.batch_id)).scalar_one()
        return pd.Timestamp(when).normalize()

    def parsed(self) -> dict[str, Any]:
        """Every landed file parsed: events, lists, NSE's name / symbol / ISIN pairs, dummies, the batches read."""
        used: list[int] = []
        change = self._latest("change_file")
        if change is None:
            raise RuntimeError("no change file landed: run the fetch step first")
        used.append(change.batch_id)
        changes = n.change_file(change.path.read_bytes())
        months = []
        for batch, _ in self._all("monthly_list"):
            months.append(n.monthly_zip(batch.path.read_bytes())[1])
            used.append(batch.batch_id)
        lists = []
        for batch, source in self._all("archived_list"):
            stamp = re.search(r"/web/(\d{8})", source)
            if stamp is None:
                continue
            frame = n.constituent_list(batch.path.read_bytes())
            lists.append(frame.assign(as_of=pd.Timestamp(stamp.group(1))))
            used.append(batch.batch_id)
        current = self._latest("current_list")
        if current is not None:
            lists.append(n.constituent_list(current.path.read_bytes()).assign(as_of=self._fetched_on(current)))
            used.append(current.batch_id)
        press: list[pd.DataFrame] = []
        dummies: dict[str, str] = {}
        for batch, source in self._all("press_release"):
            text = n.press_text(batch.path.read_bytes())
            rows = n.press_changes(text)
            if len(rows):
                press.append(rows.assign(release=source.rsplit("/", 1)[-1]))
            dummies |= n.press_dummies(text)
            used.append(batch.batch_id)
        extra = {}
        for dataset, parse in (
            ("symbol_changes", n.symbol_changes),
            ("name_changes", n.name_changes),
            ("equity_list", n.equity_list),
        ):
            found = self._latest(dataset)
            extra[dataset] = parse(found.path.read_bytes()) if found is not None else None
            if found is not None:
                used.append(found.batch_id)
        return {
            "changes": changes,
            "months": pd.concat(months, ignore_index=True)
            if months
            else pd.DataFrame(columns=["as_of", "symbol", "name"]),
            "lists": pd.concat(lists, ignore_index=True)
            if lists
            else pd.DataFrame(columns=["as_of", "symbol", "name", "isin"]),
            "press": pd.concat(press, ignore_index=True)
            if press
            else pd.DataFrame(columns=["effective_date", "change", "name", "symbol", "kind", "release"]),
            "dummies": dummies,
            **extra,
            "used": used,
        }

    def _ours(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """``(ids, lines)``: our NSE listings' ISINs and tickers, and each listing's company, name and trading life."""
        with self.engine.connect() as conn:
            lines = pd.read_sql(
                sa.text(
                    """SELECT l.listing_id, l.issuer_id, l.name, l.delisted_on,
                              (SELECT MIN(p.trade_date) FROM equity.price_bar p WHERE p.listing_id = l.listing_id
                                 AND p.vendor_id = :v) AS first_trade,
                              (SELECT MAX(p.trade_date) FROM equity.price_bar p WHERE p.listing_id = l.listing_id
                                 AND p.vendor_id = :v) AS last_trade
                       FROM core.listing l WHERE l.exchange_mic = 'XNSE' AND l.instrument_type = 'equity'"""
                ),
                conn,
                params={"v": vendor_id(LSEG)},
            )
            ids = pd.read_sql(
                sa.text(
                    """SELECT i.entity_id AS listing_id, i.id_type, i.value FROM core.identifier i
                       JOIN core.listing l ON l.listing_id = i.entity_id
                       WHERE i.entity_type = 'listing' AND i.id_type IN ('ISIN', 'TICKER', 'RIC')
                         AND l.exchange_mic = 'XNSE' AND l.instrument_type = 'equity'"""
                ),
                conn,
            )
        for col in ("delisted_on", "first_trade", "last_trade"):
            lines[col] = pd.to_datetime(lines[col])
        return ids, lines

    def resolver(self, parsed: dict[str, Any], ids: pd.DataFrame, lines: pd.DataFrame) -> h.Resolver:
        """The :class:`~equity_research.ingest.vendors.nse.history.Resolver` of every pair NSE's files make."""
        lists, months, press = parsed["lists"], parsed["months"], parsed["press"]
        pairs = [
            lists[["symbol", "name", "isin", "as_of"]],
            months[["symbol", "name", "as_of"]],
            press[["symbol", "name", "effective_date"]].rename(columns={"effective_date": "as_of"}),
        ]
        if parsed["equity_list"] is not None:
            pairs.append(parsed["equity_list"][["symbol", "name", "isin"]])
        if parsed["name_changes"] is not None:
            nc = parsed["name_changes"]
            pairs += [
                nc[["symbol", "old_name"]].rename(columns={"old_name": "name"}),
                nc[["symbol", "new_name"]].rename(columns={"new_name": "name"}),
            ]
        links: dict[str, list[str]] = {}
        if parsed["symbol_changes"] is not None:
            sc = parsed["symbol_changes"]
            pairs.append(sc[["new_symbol", "name"]].rename(columns={"new_symbol": "symbol"}))
            links = h.symbol_successors(sc)
        corrections = read_nse_names()
        rics = ids[ids["id_type"] == "RIC"]
        return h.Resolver(
            ids=ids,
            issuers=dict(zip(lines["listing_id"], lines["issuer_id"], strict=True)),
            listing_names=dict(zip(lines["listing_id"], lines["name"], strict=True)),
            pairs=pd.concat(pairs, ignore_index=True),
            symbol_links=links,
            dummies=parsed["dummies"],
            corrections=corrections,
            rics=dict(zip(rics["value"], rics["listing_id"], strict=True)),
            renamed=parsed["name_changes"],
        )

    def members(self, report: NseReport | None = None) -> NseReport:
        """Replay the landed files into the Nifty 500's memberships and its tiers (the module docstring's step 2)."""
        report = report or NseReport()
        parsed = self.parsed()
        ids, lines = self._ours()
        r = self.resolver(parsed, ids, lines)
        events = _events(parsed, r)
        events_how = dict(r.how)
        r.how.clear()
        lists = _complete_lists(parsed, r)
        report.notes["resolved"] = {"events": events_how, "lists": dict(r.how)}
        spells, fixes = h.replay(events, lists)
        report.notes["lists_compared"] = int(lists["as_of"].nunique())
        report.notes["list_differences"] = len(fixes)
        report.notes["list_differences_by_year"] = fixes.groupby(fixes["as_of"].dt.year).size().to_dict()
        held = self._held(spells, lines, report)
        unheld = self._unheld(spells, parsed, r)
        report.notes["members_not_held"] = len(unheld)
        report.notes["member_rics"] = int(unheld["ric"].notna().sum()) if len(unheld) else 0
        self._write_members(report, spells=spells, fixes=fixes, held=held, unheld=unheld, used=parsed["used"])
        self._tiers(held, report)
        return report

    @staticmethod
    def _held(spells: pd.DataFrame, lines: pd.DataFrame, report: NseReport) -> pd.DataFrame:
        """``[listing_id, start_date, end_date]``: the companies' spells on their share lines, while each traded."""
        held = h.listing_spells(spells, lines)
        by_listing = lines.set_index("listing_id")
        held, clipped = clip_to_first_trade(held, by_listing["first_trade"].dropna())
        held, closed = close_at_delisting(held, by_listing["delisted_on"].dropna())
        held = coalesce(held.assign(index_id=0))[["listing_id", "start_date", "end_date"]]
        report.notes |= {"spells": len(held), "clipped_to_first_trade": clipped, "closed_at_delisting": closed}
        return held

    def _write_members(
        self,
        report: NseReport,
        *,
        spells: pd.DataFrame,
        fixes: pd.DataFrame,
        held: pd.DataFrame,
        unheld: pd.DataFrame,
        used: list[int],
    ) -> None:
        """Land the replay and the members we lack, make the stored memberships ``held``, mark the files read."""
        derived = pd.concat(
            [
                spells.assign(kind="spell"),
                fixes.rename(columns={"as_of": "start_date"}).assign(kind="list difference"),
            ],
            ignore_index=True,
        )
        source = f"nse: {self.today}"
        with self.engine.begin() as conn:
            index_ids = write_reference(conn)
            batch = land_frame(conn, vendor=VENDOR, dataset="membership", source=source, frame=derived)
            written, deleted = _replace(conn, index_ids[NSE_INDEX], VENDOR, held, batch.batch_id)
            report.notes |= {"memberships_written": written, "memberships_deleted": deleted}
            for batch_id in (batch.batch_id, *used):
                mark(conn, batch_id, "normalized")
            if len(unheld):
                wanted = land_frame(conn, vendor=VENDOR, dataset="member_rics", source=source, frame=unheld)
                # the India load reads the latest only (and marks it read): what an earlier one named, this one does
                for older in dataset_batches(conn, vendor=VENDOR, dataset="member_rics"):
                    if older.batch_id != wanted.batch_id and status(conn, older.batch_id) == "landed":
                        mark(conn, older.batch_id, "superseded")

    def _unheld(self, spells: pd.DataFrame, parsed: dict[str, Any], r: h.Resolver) -> pd.DataFrame:
        """``[entity, ric, first, last]``: members since :data:`START` we hold no listing for, with LSEG's RIC.

        The RIC of a correction in ``nse_names.csv`` (a name NSE's files pair with no symbol), else one of LSEG's lists
        of India's shares by an ISIN NSE paired with the member, else by its symbol. ``first`` / ``last``: the days its
        prices are needed (its spells, :data:`HISTORY_DAYS` before the first; a retired RIC's to its retirement).
        """
        lacking = spells[~spells["entity"].str.startswith("issuer:")]
        lacking = lacking[lacking["end_date"].isna() | (lacking["end_date"] > START)]
        if lacking.empty:
            return pd.DataFrame(columns=["entity", "ric", "first", "last"])
        shares = self._lseg_shares()
        by_isin, by_ticker = _values_by(shares, "isin", "ric"), _values_by(shares, "ticker", "ric")
        pairs = pd.concat([parsed["lists"][["symbol", "name", "isin"]], parsed["months"][["symbol", "name"]]])
        isins = _values_by(pairs, "symbol", "isin")
        symbols_of = _values_by(pairs.assign(name=pairs["name"].map(n.name_key)), "name", "symbol")
        corrected = _corrected_rics(r)

        def rics_of(entity: str) -> list[str]:
            if entity in corrected:
                return corrected[entity]
            kind, key = entity.split(":", 1)
            symbols = {key} if kind == "symbol" else symbols_of.get(key, set())
            symbols = symbols | {x for symbol in symbols for x in r.symbol_links.get(symbol, [])}
            found = {ric for s in symbols for isin in isins.get(s, set()) for ric in by_isin.get(isin, set())}
            return sorted(found or {ric for s in symbols for ric in by_ticker.get(s, set())})

        rows: list[tuple[str, str | None, pd.Timestamp, pd.Timestamp]] = []
        for entity, group in lacking.groupby("entity"):
            first = max(pd.Timestamp(group["start_date"].min()), START) - pd.Timedelta(days=HISTORY_DAYS)
            ends = group["end_date"]
            last = pd.Timestamp(self.today) if ends.isna().any() else pd.Timestamp(ends.max()) + pd.offsets.MonthEnd(1)
            wanted: list[str | None] = [*rics_of(str(entity))] or [None]
            rows += [(str(entity), ric, first, last) for ric in wanted]
        return pd.DataFrame(rows, columns=["entity", "ric", "first", "last"])

    def _lseg_shares(self) -> pd.DataFrame:
        """``[ric, isin, ticker, ...]``: LSEG's own list of India's shares, as the India load landed it.

        Today's screen and the search of retired RICs (vendor ``refinitiv``); empty before the India load has run.
        """
        found = []
        for dataset, parse in (("nse_screen", lseg_norm.nse_shares), ("retired_shares", lseg_norm.delisted_shares)):
            batch = self._latest(dataset, vendor=LSEG)
            if batch is not None:
                found.append(parse(read_frame(batch).drop(columns=["_request"], errors="ignore")))
        return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["ric", "isin", "ticker"])

    def _tiers(self, held: pd.DataFrame, report: NseReport) -> None:
        """The members' cost tiers: ranked each month end by our free-float value, written under the repository."""
        ids = sorted({int(i) for i in held["listing_id"]})
        closes, counts, actions = self._month_end_inputs(ids)
        if closes.empty:
            report.notes["tiers"] = "no prices"
            return
        when = pd.DatetimeIndex(sorted(closes.index))
        own = latest_counts(counts[counts["kind"] == "outstanding"], actions, when, closes.columns)
        floated = latest_counts(counts[counts["kind"] == "float"], actions, when, closes.columns)
        full, free = closes * own, closes * floated
        cover = free.notna().sum(axis=1) / full.notna().sum(axis=1).replace(0, np.nan)
        value = free.where(cover.ge(0.9), full)  # a month's ranking is by float or by full value, never both
        assigned = tier_members(held, value, month_ends=list(when), tiers=NSE_TIERS)
        lasts = pd.Series(dtype="datetime64[ns]")
        spells = within(segment_spells(assigned, list(when), lasts), held)
        report.notes["tier_months"] = int(assigned["date"].nunique()) if len(assigned) else 0
        report.notes["tier_months_by_full_value"] = int((~cover.ge(0.9)).sum())
        with self.engine.begin() as conn:
            index_ids = write_reference(conn)
            batch = land_frame(
                conn,
                vendor="repository",
                dataset="rule_membership",
                source=f"{NSE_TIER_VERSION}: {when[-1]:%Y-%m-%d}",
                frame=spells.assign(rule=NSE_TIER_VERSION),
            )
            total_written = total_deleted = 0
            for code, _ in NSE_TIERS:
                rows = spells[spells["index"] == code][["listing_id", "start_date", "end_date"]]
                w, d = _replace(conn, index_ids[code], "repository", rows, batch.batch_id)
                total_written += w
                total_deleted += d
            mark(conn, batch.batch_id, "normalized")
        report.notes |= {"tier_spells": len(spells), "tier_written": total_written, "tier_deleted": total_deleted}

    def _month_end_inputs(self, ids: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """``(closes, counts, actions)``: each listing's last close of every month, its LSEG share counts and splits.

        ``closes``: ``month end x listing_id``, the month end being the month's last trading day.
        """
        if not ids:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        v = vendor_id(LSEG)
        bars, counts, actions = [], [], []
        with self.engine.connect() as conn:
            for k in range(0, len(ids), 500):
                chunk = ids[k : k + 500]
                listed = ", ".join(str(i) for i in chunk)
                bars.append(
                    pd.read_sql(
                        sa.text(
                            f"""WITH m AS (SELECT listing_id, trade_date, [close], ROW_NUMBER() OVER (PARTITION BY
                                listing_id, YEAR(trade_date), MONTH(trade_date) ORDER BY trade_date DESC) AS k
                                FROM equity.price_bar WHERE vendor_id = :v AND listing_id IN ({listed}))
                                SELECT listing_id, trade_date, [close] FROM m WHERE k = 1"""
                        ),
                        conn,
                        params={"v": v},
                    )
                )
                counts.append(
                    pd.read_sql(
                        sa.text(
                            f"SELECT listing_id, kind, as_of_date, shares FROM equity.share_count "
                            f"WHERE vendor_id = :v AND listing_id IN ({listed})"
                        ),
                        conn,
                        params={"v": v},
                    )
                )
                actions.append(
                    pd.read_sql(
                        sa.text(
                            f"SELECT listing_id, action_type, ex_date, ratio FROM equity.corporate_action "
                            f"WHERE vendor_id = :v AND listing_id IN ({listed})"
                        ),
                        conn,
                        params={"v": v},
                    )
                )
        b = pd.concat(bars, ignore_index=True)
        b["trade_date"] = pd.to_datetime(b["trade_date"])
        month = b["trade_date"].dt.to_period("M")
        last_day = b.groupby(month)["trade_date"].transform("max")
        closes = b.assign(day=last_day).pivot_table(index="day", columns="listing_id", values="close", aggfunc="last")
        cnt = pd.concat(counts, ignore_index=True)
        cnt = cnt.assign(shares=cnt["shares"].astype(float), as_of_date=pd.to_datetime(cnt["as_of_date"]))
        act = pd.concat(actions, ignore_index=True)
        act = act.assign(ratio=act["ratio"].astype(float), ex_date=pd.to_datetime(act["ex_date"]))
        return closes.astype(float), cnt, act


def _events(parsed: dict[str, Any], r: h.Resolver) -> pd.DataFrame:
    """``[effective_date, change, entity]``: every joiner and leaver of the change file, then the press releases'."""
    changes, press = parsed["changes"], parsed["press"]
    of_file = [
        r.entity(name=name, when=day)
        for name, day in zip(h.former_namesakes(changes), changes["effective_date"], strict=True)
    ]
    of_press = [
        r.entity(symbol=symbol, name=name, when=day)
        for symbol, name, day in zip(press["symbol"], press["name"], press["effective_date"], strict=True)
    ]
    events: pd.DataFrame = pd.concat([changes.assign(entity=of_file), press.assign(entity=of_press)], ignore_index=True)
    return events[["effective_date", "change", "entity"]]


def _complete_lists(parsed: dict[str, Any], r: h.Resolver) -> pd.DataFrame:
    """``[as_of, entity]``: the members of every complete list, the monthly zips' and the published ones.

    A dummy of a demerger counts only where a press release named the company it stands for.
    """
    months, lists = parsed["months"], parsed["lists"]
    lists = lists[~lists["symbol"].str.upper().str.startswith("DUMMY") | lists["symbol"].isin(r.dummies)]
    of_months = [
        r.entity(symbol=symbol, name=name, when=day)
        for symbol, name, day in zip(months["symbol"], months["name"], months["as_of"], strict=True)
    ]
    of_lists = [
        r.entity(symbol=symbol, name=name, isin=isin, when=day)
        for symbol, name, isin, day in zip(lists["symbol"], lists["name"], lists["isin"], lists["as_of"], strict=True)
    ]
    members: pd.DataFrame = pd.concat(
        [months.assign(entity=of_months), lists.assign(entity=of_lists)], ignore_index=True
    )
    return members[["as_of", "entity"]]


def _values_by(frame: pd.DataFrame, key: str, value: str) -> dict[str, set[str]]:
    """``key -> its values`` over the rows of ``frame`` that have both."""
    rows = frame.dropna(subset=[key, value])
    return {str(k): set(g) for k, g in rows.groupby(key)[value]}


def _corrected_rics(r: h.Resolver) -> dict[str, list[str]]:
    """``entity -> RICs`` stated by this repository's corrections (``nse_names.csv``)."""
    out: dict[str, list[str]] = {}
    if r.corrections is not None:
        rows = zip(r.corrections["kind"], r.corrections["value"], r.corrections["ric"], strict=True)
        for kind, value, ric in rows:
            entity = r.own_key(symbol=value) if kind == "symbol" else r.own_key(name=value)
            out.setdefault(entity, []).append(str(ric))
    return out


def _replace(conn: Connection, index_id: int, vendor: str, rows: pd.DataFrame, batch_id: int) -> tuple[int, int]:
    """``(written, deleted)``: the stored memberships of ``index_id`` by ``vendor`` made ``rows``.

    ``rows``: ``[listing_id, start_date, end_date]``. A spell no longer derived is deleted, the rest upserted (a rerun
    writes nothing).
    """
    t = schema.index_membership
    mine = (t.c.index_id == index_id, t.c.vendor_id == vendor_id(vendor))
    held = {(int(i), pd.Timestamp(d)) for i, d in conn.execute(sa.select(t.c.listing_id, t.c.start_date).where(*mine))}
    rows = rows.assign(
        index_id=index_id,
        listing_id=rows["listing_id"].astype(int),
        start_date=pd.to_datetime(rows["start_date"]).dt.date,
        end_date=pd.to_datetime(rows["end_date"]).dt.date.where(rows["end_date"].notna(), None),
        vendor_id=vendor_id(vendor),
    )
    derived = {(int(i), pd.Timestamp(d)) for i, d in zip(rows["listing_id"], rows["start_date"], strict=True)}
    gone = [{"listing_id": i, "start_date": d.date()} for i, d in sorted(held - derived)]
    if gone:
        conn.execute(
            sa.delete(t).where(
                *mine, t.c.listing_id == sa.bindparam("listing_id"), t.c.start_date == sa.bindparam("start_date")
            ),
            gone,
        )
    result = upsert(
        conn,
        t,
        rows[["index_id", "listing_id", "start_date", "end_date", "vendor_id"]],
        key=["index_id", "listing_id", "start_date"],
        batch_id=batch_id,
    )
    return result.inserted + result.updated, len(gone)


def load_nse(engine: Engine, *, fetch: bool = True) -> dict[str, Any]:
    """Run the load (``fetch=False``: the members step alone, from what is landed)."""
    load = NseLoad(engine)
    report = load.run() if fetch else load.members()
    return report.as_dict()
