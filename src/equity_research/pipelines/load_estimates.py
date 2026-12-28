"""Load analysts' estimates (I/B/E/S, through LSEG): consensus history, reported actuals and revision counts.

    report = load_estimates(engine)                              # 2000 to the last month end
    report = refresh_estimates(engine)                           # the month ends since the newest we hold, if any
    report = load_estimates(engine, market="UK")                 # London's listings, in pounds

Steps (each needs the listings ``load_lseg`` created, and uses its splits):

1. ``consensus`` - for every measure and forecast period of :data:`~.fields.ESTIMATE_PERIODS`, the consensus as it
   stood at each month end (mean, median, standard deviation, number of estimates, the fiscal year's end), for every
   equity listing, in :data:`BUCKETS` groups of RICs: one call per group answers the whole history.
2. ``actuals`` - each fiscal year's reported figure and when it was reported (:data:`~.fields.ACTUAL_MEASURES`).
3. ``revisions`` - how many analysts raised and lowered their EPS estimate for FY1 and FY2, at the latest month end,
   for that day's index members only. LSEG answers these one date at a time: asked as a history the request never
   answers and lseg-data re-sends it, at a request each, until stopped. And whatever date is asked, the answer is
   the count of the day it is asked (:data:`REVISION_LIVE_DAYS`), so no history can be had: only month ends at most
   a month old are asked, and the counts build up one month at a time from the refresh.

**Per-share figures in the shares of their own date.** LSEG restates per-share estimates for every later split (Apple's
2015 consensus comes back divided by its 2020 split), so a figure fetched again after a split would change. Each is
put back into the shares of its own date with LSEG's splits from ``equity.corporate_action``
(:func:`~.normalize.in_shares_of_their_date`), like prices, which are stored unadjusted.

The load ends at the last month end before today (:func:`last_month_end`): consensus is monthly, and a fixed end keeps
every request's description the same all month, so a load resumed on another day reads back what it landed instead of
paying for it again. :func:`refresh_estimates` asks only once a new month end has passed - ~400 requests a month -
except for the shares that joined an index since: their whole history at once (~20 requests a market, read back after).
A month end counts as held once its revision counts, the last step, are stored: a stopped one is taken up again.

Landing and resuming are ``load_lseg``'s: every request is landed under a description of what was asked, and a
request landed before is read back, not asked again - so a load stopped by LSEG's daily limit (or by a request that
ran away, :class:`~.client.RunawayRequestError`) continues where it stopped when run again.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from equity_research.data import schema
from equity_research.ingest.vendors.refinitiv import VENDOR, rics
from equity_research.ingest.vendors.refinitiv import fields as f
from equity_research.ingest.vendors.refinitiv import normalize as norm
from equity_research.ingest.vendors.refinitiv.client import LsegClient, RunawayRequestError, ThrottledError
from equity_research.pipelines.load_lseg import MARKETS, START, LsegLoad, StepReport, joiner_rics, market_rics
from equity_research.pipelines.probes import ask_lseg
from research_core.data import ops
from research_core.data.db import schema as core_schema
from research_core.data.db.schema import vendor_id
from research_core.data.db.upsert import upsert
from research_core.data.raw_store import mark

log = logging.getLogger(__name__)

STEPS = ("consensus", "actuals", "revisions")
#: RIC groups per measure and period: ~165 RICs a call, which LSEG answers with 20 years of months in about a minute
#: for ~4 requests (checked 2026-10-30). Fixed, so a RIC added changes only its own group's request.
BUCKETS = 20
#: RICs per revisions call (one date): 1,000 cost 2 requests (checked 2026-10-30).
REVISION_CHUNK = 1000
#: How old a month end's revision counts may be asked. LSEG answers ``TR.NumEstRevisingUp`` / ``Down`` with the day's
#: counts whatever ``SDate`` names (GE: 21 raised, 0 lowered in every June from 2000 to 2026; a departed company 0 and
#: 0), so an older month end would store today's count under its date: it is not asked.
REVISION_LIVE_DAYS = schema.REVISION_LIVE_DAYS
CONSENSUS_KEY = ["listing_id", "vendor_id", "measure", "period", "as_of_date"]


def last_month_end(today: dt.date) -> dt.date:
    """The last calendar month end before ``today``: the newest month LSEG's monthly consensus has closed."""
    return (pd.Timestamp(today) - pd.offsets.MonthEnd(1)).date()


def month_ends(start: str, end: str) -> list[str]:
    """Calendar month ends from ``start`` to ``end`` (the days LSEG dates monthly consensus by)."""
    return [d.date().isoformat() for d in pd.date_range(start, end, freq="ME")]


def revision_days(start: str, end: str, today: dt.date) -> list[str]:
    """The month ends from ``start`` to ``end`` whose revision counts can still be had: a month old at most.

    Older ones are not asked: LSEG would answer today's counts under their date (:data:`REVISION_LIVE_DAYS`).
    """
    oldest = pd.Timestamp(today) - np.timedelta64(REVISION_LIVE_DAYS, "D")
    return [d for d in month_ends(start, end) if pd.Timestamp(d) >= oldest]


def live_first(rows: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """One row per ``key``: a listing asked under two RICs (renamed) keeps its live RIC's answer."""
    retired = rows["ric"].map(rics.is_retired)
    return (
        rows.assign(_retired=retired)
        .sort_values("_retired", kind="stable")
        .drop_duplicates(list(key))
        .drop(columns="_retired")
    )


class EstimatesLoad(LsegLoad):
    """The steps of the module docstring over one engine and client; ``today`` decides which revision dates are live."""

    #: the day the load runs (None: the real today), which decides the month ends whose revision counts are live
    today: dt.date | None = None

    def splits(self) -> pd.DataFrame:
        """``[listing_id, ex_date, ratio]``: LSEG's splits - the ones its per-share estimates are restated for."""
        a = schema.corporate_action
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(a.c.listing_id, a.c.ex_date, a.c.ratio).where(
                    a.c.action_type == "split", a.c.vendor_id == vendor_id(VENDOR)
                )
            ).all()
        out = pd.DataFrame(rows, columns=["listing_id", "ex_date", "ratio"])
        return out.assign(ex_date=pd.to_datetime(out["ex_date"]), ratio=out["ratio"].astype(float))

    def fetched_on(self, batch_id: int) -> pd.Timestamp:
        """The day a batch was fetched: the shares LSEG's per-share figures in it are quoted in."""
        b = core_schema.batch
        with self.engine.connect() as conn:
            when = conn.execute(sa.select(b.c.fetched_at).where(b.c.batch_id == batch_id)).scalar_one()
        return pd.Timestamp(when).normalize()

    @staticmethod
    def _listed(rows: pd.DataFrame, key: Sequence[str], ids: dict[str, int]) -> pd.DataFrame:
        """``rows`` keyed by listing (``ids``: RIC -> listing, read once per step - not per call) and vendor."""
        rows = rows.assign(listing_id=rows["ric"].map(ids), vendor_id=vendor_id(VENDOR)).dropna(subset=["listing_id"])
        return live_first(rows.astype({"listing_id": int}), key).drop(columns="ric")

    def currency(self) -> dict[str, str]:
        """The ``Curn`` parameter of this market's estimate requests (none for the US: its requests stay as landed)."""
        return {} if self.market.estimate_currency is None else {"Curn": self.market.estimate_currency}

    def consensus(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Monthly consensus snapshots of every measure and forecast period."""
        report = report or StepReport()  # the caller's, so work done before a stop is still reported
        splits, ids, asks = self.splits(), self.listing_ids(), self.asks(BUCKETS, since)
        for measure, periods in f.ESTIMATE_PERIODS.items():
            for period in periods:
                for chunk, first in asks:
                    window = {"SDate": first, "EDate": self.end, **self.currency()}
                    params = {**window, **f.MONTHLY_HISTORY, "Period": period}
                    batch_id, raw = self.fetch("estimates", chunk, f.consensus_fields(measure), params, report)
                    rows = self._listed(norm.consensus(raw).assign(measure=measure, period=period), CONSENSUS_KEY, ids)
                    if measure in f.PER_SHARE_MEASURES:
                        rows = norm.in_shares_of_their_date(
                            rows, ["mean", "median", "std_dev"], "as_of_date", splits, self.fetched_on(batch_id)
                        )
                    with self.engine.begin() as conn:
                        report.add(
                            "estimates", upsert(conn, schema.estimate, rows, key=CONSENSUS_KEY, batch_id=batch_id)
                        )
                        mark(conn, batch_id, "normalized")
        return report

    def actuals(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """Each fiscal year's reported figure, per measure, and when it was reported."""
        report = report or StepReport()
        # a refresh asks the year before ``since`` too: a fiscal year is reported months after it ends
        key = ["listing_id", "vendor_id", "measure", "period_end"]
        splits, ids, asks = self.splits(), self.listing_ids(), self.asks(BUCKETS, since, years_before=1)
        for measure in f.ACTUAL_MEASURES:
            for chunk, first in asks:
                params = {"SDate": first, "EDate": self.end, **f.YEARLY_ACTUALS, **self.currency()}
                batch_id, raw = self.fetch("estimate_actuals", chunk, f.actual_fields(measure), params, report)
                rows = self._listed(norm.actuals(raw).assign(measure=measure), key, ids)
                if measure in f.PER_SHARE_MEASURES:
                    rows = norm.in_shares_of_their_date(
                        rows, ["value"], "period_end", splits, self.fetched_on(batch_id)
                    )
                with self.engine.begin() as conn:
                    report.add("actuals", upsert(conn, schema.estimate_actual, rows, key=key, batch_id=batch_id))
                    mark(conn, batch_id, "normalized")
        return report

    def members_on(self) -> pd.DataFrame:
        """``[listing_id, start_date, end_date]``: every index membership spell (any vendor's)."""
        m = schema.index_membership
        with self.engine.connect() as conn:
            rows = conn.execute(sa.select(m.c.listing_id, m.c.start_date, m.c.end_date).distinct()).all()
        out = pd.DataFrame(rows, columns=["listing_id", "start_date", "end_date"])
        return out.assign(start_date=pd.to_datetime(out["start_date"]), end_date=pd.to_datetime(out["end_date"]))

    def revisions(self, since: dt.date | None = None, report: StepReport | None = None) -> StepReport:
        """EPS revision counts at the month ends still live (:func:`revision_days`), a date at a time, members only.

        They are the last thing a load asks and a date's are stored together, so a month end that has them has all
        the rest too: :func:`newest_estimate` goes by that.
        """
        report = report or StepReport()
        start = (since or pd.Timestamp(self.start).date()).isoformat()
        days = revision_days(start, self.end, self.today or dt.date.today())
        if not days:
            return report
        spells = self.members_on()
        ids = self.listing_ids()
        ric_of: dict[int, list[str]] = {}
        for ric, listing in ids.items():
            if not rics.is_index(ric):
                ric_of.setdefault(listing, []).append(ric)
        for day in days:
            d = pd.Timestamp(day)
            inside = spells[(spells["start_date"] <= d) & (spells["end_date"].isna() | (spells["end_date"] > d))]
            members = sorted({r for listing in inside["listing_id"] for r in ric_of.get(int(listing), [])})
            answers: list[tuple[int, pd.DataFrame]] = []
            for period in f.REVISION_PERIODS:
                for i in range(0, len(members), REVISION_CHUNK):
                    chunk = members[i : i + REVISION_CHUNK]
                    # one date only (SDate, no EDate / Frq): asked as a history these counts never answer
                    params = {"SDate": day, "Period": period}
                    batch_id, raw = self.fetch("estimate_revisions", chunk, f.REVISION_FIELDS, params, report)
                    rows = norm.revisions(raw, day).assign(measure="eps", period=period)
                    answers.append((batch_id, self._listed(rows, CONSENSUS_KEY, ids)))
            with self.engine.begin() as conn:
                for batch_id, rows in answers:
                    counts = upsert(conn, schema.estimate_revision, rows, key=CONSENSUS_KEY, batch_id=batch_id)
                    report.add("revisions", counts)
                    mark(conn, batch_id, "normalized")
        return report


def load_estimates(
    engine: Engine,
    *,
    start: str = START,
    end: str | None = None,
    since: dt.date | None = None,
    steps: Sequence[str] = STEPS,
    client: LsegClient | None = None,
    market: str = "US",
    today: dt.date | None = None,
) -> dict[str, Any]:
    """Run ``steps`` (see the module docstring); ``complete`` False when LSEG's limit or a runaway request stopped it.

    ``since`` turns the full load into a top-up: consensus and revisions from that day, actuals from a year before.
    ``end`` defaults to :func:`last_month_end`. ``market``: whose listings (a ``load_lseg`` market code). ``today``
    (default the real one) decides which month ends' revision counts are still live (:func:`revision_days`).
    """
    today = today or dt.date.today()
    end = end or last_month_end(today).isoformat()
    load = EstimatesLoad(engine, client or LsegClient(), start=start, end=end, market=MARKETS[market])
    load.today = today
    report: dict[str, Any] = {"complete": False, "stopped": None, "market": market}
    with ops.job("load_estimates" if market == "US" else f"load_estimates_{market.lower()}", engine) as run:
        try:
            for step in steps:
                progress = StepReport()
                try:
                    getattr(load, step)(since, progress)
                finally:
                    report[step] = progress.as_dict()  # also what a stopped step did before the stop
                log.info("estimates %s: %s", step, report[step])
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


def newest_estimate(engine: Engine, market: str = "US") -> dt.date | None:
    """The newest month end held whole from LSEG for ``market``'s listings, or None for none.

    A load that stopped part way has stored the month's consensus but not its revision counts, which come last
    (:meth:`EstimatesLoad.revisions`): going by the consensus, the next refresh would take the month as done and never
    ask for the rest.
    """
    r = schema.estimate_revision
    mine = set(market_rics(engine, MARKETS[market]).values())
    if not mine:
        return None
    with engine.connect() as conn:
        held = conn.execute(
            sa.select(r.c.listing_id, sa.func.max(r.c.as_of_date))
            .where(r.c.vendor_id == vendor_id(VENDOR))
            .group_by(r.c.listing_id)
        ).all()
    days = [d for listing, d in held if listing in mine and d is not None]
    return pd.Timestamp(max(days)).date() if days else None


def refresh_estimates(
    engine: Engine, *, today: dt.date | None = None, client: LsegClient | None = None, market: str = "US"
) -> dict[str, Any]:
    """The month ends since the newest one held whole (everything when there is none); nothing until a new one passed.

    A daily refresh therefore costs nothing on most days and ~400 requests on the first run after a month end. A share
    that joined an index lately is asked for its whole history without waiting for the month end (``since`` lies after
    ``end`` then, so nobody else is asked: :meth:`~.load_lseg.LsegLoad.asks`).
    """
    end = last_month_end(today or dt.date.today())
    newest = newest_estimate(engine, market)
    since = None if newest is None else newest + dt.timedelta(days=1)
    if since is not None and since > end:
        up_to_date = f"estimates held to {newest}; next after {end:%B}"
        if not joiner_rics(engine, MARKETS[market], since):
            return {"complete": True, "stopped": None, "up_to_date": up_to_date}
        steps = ("consensus", "actuals")  # the revision counts of a past month end cannot be had any more
        report = load_estimates(
            engine, since=since, end=end.isoformat(), steps=steps, client=client, market=market, today=today
        )
        return {**report, "up_to_date": f"{up_to_date}; the shares that joined an index lately were asked"}
    return load_estimates(engine, since=since, end=end.isoformat(), client=client, market=market, today=today)


PROBE_RICS = ["AAPL.OQ", "BRKb.N", "JPM.N", "TWTR.K^J22"]  # a share, a share class, a bank, a retired one


def probe(client: LsegClient | None = None) -> pd.DataFrame:
    """One small question per dataset and measure, read by the load's own code: ``[dataset, ok, rows, detail]``.

    Run before a long load: a field LSEG renamed shows here in a minute. Nothing is stored; ~20 requests.
    """
    c = client or LsegClient()
    history = {"SDate": "2015-01-01", "EDate": "2015-03-31", **f.MONTHLY_HISTORY}
    tries: list[tuple[str, Any]] = [
        (
            f"consensus {m}",
            lambda m=m: norm.consensus(c.get_data(PROBE_RICS, f.consensus_fields(m), {**history, "Period": "FY1"})),
        )
        for m in f.ESTIMATE_STEMS
    ]
    tries += [
        (
            f"actuals {m}",
            lambda m=m: norm.actuals(
                c.get_data(
                    PROBE_RICS, f.actual_fields(m), {"SDate": "2013-01-01", "EDate": "2015-12-31", **f.YEARLY_ACTUALS}
                )
            ),
        )
        for m in f.ACTUAL_MEASURES
    ]
    tries.append(
        (
            "revisions",
            lambda: norm.revisions(
                c.get_data(PROBE_RICS, f.REVISION_FIELDS, {"SDate": "2015-06-30", "Period": "FY1"}), "2015-06-30"
            ),
        )
    )
    return pd.DataFrame(ask_lseg(tries))
