"""The LSEG load end to end on a scratch database, LSEG replaced by a fake answering in LSEG's shapes.

Three runs: one stopped by LSEG's daily limit, one that resumes and finishes, one that finds nothing to do; then a
refresh of the last month, and its repeat.
"""

import datetime as dt
import io
import shutil
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
import sqlalchemy as sa
from conftest import scratch_database
from sqlalchemy.engine import Engine

from equity_research.ingest.vendors.nse import client as nse_client
from equity_research.ingest.vendors.nse import normalize as nse_norm
from equity_research.ingest.vendors.refinitiv import fields as f
from equity_research.ingest.vendors.refinitiv import normalize
from equity_research.ingest.vendors.refinitiv.client import LsegClient, RunawayRequestError, ThrottledError
from equity_research.pipelines import load_lseg as ll
from equity_research.pipelines import load_nse as ln
from equity_research.pipelines.load_estimates import STEPS as STEPS_E
from equity_research.pipelines.load_estimates import load_estimates, newest_estimate, refresh_estimates
from equity_research.pipelines.load_lseg import load_lseg
from equity_research.pipelines.refresh import written
from equity_research.quality.audit import audit
from equity_research.quality.checks import by_name
from research_core.data.db import engine as db_engine
from research_core.data.db import migrate
from research_core.data.quality import run_checks
from research_core.settings import get_settings

pytestmark = pytest.mark.integration

SCRATCH = "equity_research_test"
START, END = "2024-01-01", "2024-03-29"
MEMBERS = {".SPX": ["AAA.N", "BBB.OQ"], ".MID": ["CCC.N"], ".SPCY": ["DDD.N"]}
RETIRED = "OLD.N^B24"  # left the S&P 500 on 2024-02-15
RENAMED = {"CCO.N^A24": "CCC.N"}  # the same shares under an older RIC (a ticker change on 2024-01-10)


def _security(ric: str) -> str:
    """A 9-character code per security: a renamed RIC shares its successor's."""
    return RENAMED.get(ric, ric).split(".")[0].ljust(6, "X")[:6] + "100"


def _within(answer: pd.DataFrame, date_column: str, params: dict[str, Any] | None) -> pd.DataFrame:
    """The rows LSEG would send for ``params``' window (a refresh's few days often hold no event at all)."""
    p = params or {}
    days = pd.to_datetime(answer[date_column])
    return answer[(days >= pd.Timestamp(p.get("SDate", START))) & (days <= pd.Timestamp(p.get("EDate", END)))]


class FakeLseg:
    """Answers like LSEG for a handful of RICs; ``throttle_after`` requests, it says "Too many requests"."""

    def __init__(self, throttle_after: int | None = None) -> None:
        self.requests = 0
        self.lseg_requests = 0
        self.skipped: list[str] = []
        self.throttle_after = throttle_after

    def allowance(self) -> dict[str, int] | None:
        return None

    def _count(self, cost: int = 1) -> None:
        if self.throttle_after is not None and self.requests >= self.throttle_after:
            raise ThrottledError("LSEG limit reached (fake)")
        self.requests += 1
        self.lseg_requests += cost  # a history: one per RIC, as LSEG counts

    def get_data(  # noqa: PLR0911, PLR0912 - one answer per kind of request
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        self._count()
        rics = list(universe)
        if fields_ == f.SNAPSHOT_FIELDS:
            chain = rics[0][2:]
            return pd.DataFrame(
                {"Instrument": MEMBERS[chain], "Exchange Ticker": [r.split(".")[0] for r in MEMBERS[chain]]}
            )
        if fields_ == f.EVENT_FIELDS:
            if rics == [".MID"]:  # the old RIC left and the new one joined: one company, renamed
                return pd.DataFrame(
                    {
                        "Instrument": [".MID", ".MID"],
                        "Date": ["2024-01-10", "2024-01-10"],
                        "Constituent RIC": ["CCO.N^A24", "CCC.N"],
                        "Constituent Name": ["C", "C"],
                        "Change": ["Leaver", "Joiner"],
                    }
                )
            if rics != [".SPX"]:
                return pd.DataFrame(columns=["Instrument", "Date", "Constituent RIC", "Constituent Name", "Change"])
            return pd.DataFrame(
                {
                    "Instrument": [".SPX"],
                    "Date": ["2024-02-15"],
                    "Constituent RIC": [RETIRED],
                    "Constituent Name": ["Old"],
                    "Change": ["Leaver"],
                }
            )
        if fields_ == f.INSTRUMENT_FIELDS:
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Company Common Name": [f"{r} Inc" if not r.startswith(".") else "" for r in rics],
                    "ISIN": [f"US{_security(r)}0" if not r.startswith(".") else "" for r in rics],
                    "SEDOL": "",
                    "CUSIP": [_security(r) if not r.startswith(".") else "" for r in rics],
                    "Exchange Country Code": "US",
                    "Exchange Ticker": [r.split(".")[0] for r in rics],
                }
            )
        if fields_ == f.DOMICILE_FIELDS:  # LSEG answers under its own column name, whatever it is
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Country ISO Code of Headquarters": ["IE" if r == "BBB.OQ" else "US" for r in rics],
                }
            )
        if fields_ == f.CLASSIFICATION_FIELDS:
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "GICS Sector Name": "Energy",
                    "GICS Industry Group Name": "Energy",
                    "GICS Industry Name": "Oil",
                    "TRBC Economic Sector Name": "Energy",
                }
            )
        if fields_ == f.DIVIDEND_FIELDS:
            dividends = pd.DataFrame(
                {
                    "Instrument": ["BBB.OQ", "BBB.OQ"],
                    "Dividend Ex Date": ["2023-11-09", "2024-02-09"],  # the first in the prices' year before START
                    "Gross Dividend Amount": [0.5, 0.5],
                    "Dividend Type": ["Regular", "Regular"],
                }
            )
            return _within(dividends, "Dividend Ex Date", params)
        if fields_ == f.CAPITAL_CHANGE_FIELDS:
            changes = pd.DataFrame(
                {"Instrument": ["AAA.N"], "Capital Change Effective Date": ["2024-02-01"], "Adjustment Factor": [0.5]}
            )
            return _within(changes, "Capital Change Effective Date", params)
        if fields_ == f.DAILY_FIELDS:  # a refresh's prices: one request for the whole call
            return self._daily(rics, str((params or {})["SDate"]), str((params or {})["EDate"]))
        if fields_ == f.SHARES_FIELDS:
            return pd.DataFrame({"Instrument": rics, "Issue Default Shares Outstanding": 1e9, "Date": "2024-01-31"})
        if fields_ == f.FREE_FLOAT_FIELDS:
            return pd.DataFrame({"Instrument": rics, "Free Float (Percent)": 90.0, "Date": "2024-01-15"})
        if fields_ == f.ANNOUNCEMENT_FIELDS:
            return pd.DataFrame(
                {"Instrument": rics, "Period End Date": "2023-12-31", "Original Announcement Date Time": "2024-02-10"}
            )
        if fields_ == f.STATEMENT_FIELDS:
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Period End Date": "2023-12-31",
                    **{c: 100.0 for c, _, _ in f.STATEMENT_ITEMS.values()},
                }
            )
        if any(list(fields_) == f.annual_fields(x) for x in f.ANNUAL_ITEMS):  # one yearly item per request
            return pd.DataFrame({"Instrument": rics, "Period End Date": "2023-12-31", "Value": 7.0})
        raise AssertionError(f"unexpected request {fields_}")

    def _daily(self, rics: list[str], start: str, end: str) -> pd.DataFrame:
        rows = []
        for r in rics:
            if r == RETIRED:  # LSEG repeats a retired share's last bar, dated on its last day
                rows += [{"Instrument": r, "Date": "2024-02-14", "Price Close": 1.0, "Volume": 0}] * 3
                continue
            for d in pd.bdate_range(max(start, START), min(end, END)):
                rows.append({"Instrument": r, "Date": d, "Price Close": self._close(r, d), "Volume": 1000})
        return pd.DataFrame(rows, columns=["Instrument", "Date", "Price Close", "Volume"])

    @staticmethod
    def _close(ric: str, day: pd.Timestamp) -> float:
        base = 100.0 + sum(map(ord, RENAMED.get(ric, ric))) % 50  # a renamed share is quoted as its successor
        return base / 2 if ric == "AAA.N" and day >= pd.Timestamp("2024-02-01") else base  # a 2-for-1 split

    def get_history(self, universe: Sequence[str], fields_: Sequence[str], start: str, end: str) -> pd.DataFrame:
        self._count(len(universe))
        rows = []
        for r in universe:
            last = "2024-02-14" if r == RETIRED else END  # the retired share stopped trading
            for d in pd.bdate_range(max(start, START), min(end, last)):
                px = self._close(r, d)
                rows.append(
                    {
                        "Instrument": r,
                        "Date": d,
                        "TRDPRC_1": px,
                        "OPEN_PRC": px,
                        "HIGH_1": px,
                        "LOW_1": px,
                        "ACVOL_UNS": 1000,
                    }
                )
        return pd.DataFrame(rows, columns=["Instrument", "Date", *f.HISTORY_FIELDS])


@pytest.fixture(scope="module")
def scratch(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Engine]:
    """A new, migrated database next to the configured one (never on Azure), dropped afterwards."""
    settings = get_settings()
    if "database.windows.net" in settings.database.server:
        pytest.skip("the scratch database is created on a local SQL Server only")
    mp = pytest.MonkeyPatch()
    mp.setenv("EQR_DB_SERVER", settings.database.server)
    mp.setenv("EQR_DB_NAME", SCRATCH)
    mp.setenv("EQR_DATA_DIR", str(tmp_path_factory.mktemp("lseg_data")))
    get_settings.cache_clear()
    db_engine.get_engine.cache_clear()
    try:
        db_engine.create_database(get_settings().database)
        migrate.upgrade_to_latest()
        yield db_engine.get_engine()
    finally:
        db_engine.get_engine().dispose()
        master = sa.create_engine(
            db_engine.connection_url(
                get_settings().database.__class__(**{**get_settings().database.__dict__, "name": "master"})
            ),
            isolation_level="AUTOCOMMIT",
        )
        with master.connect() as c:
            c.execute(sa.text(f"ALTER DATABASE [{SCRATCH}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE"))
            c.execute(sa.text(f"DROP DATABASE [{SCRATCH}]"))
        master.dispose()
        mp.undo()
        get_settings.cache_clear()
        db_engine.get_engine.cache_clear()


def _count(engine: Engine, sql: str) -> int:
    with engine.connect() as c:
        return int(c.execute(sa.text(sql)).scalar_one())


def test_a_throttled_load_resumes_and_a_repeat_does_nothing(scratch: Engine, tmp_path: Path) -> None:
    stopped = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLseg(throttle_after=5)))
    assert not stopped["complete"] and "run the load again" in stopped["stopped"]

    class Unanswered(FakeLseg):
        """Leaves its first new question without an answer, as LSEG does now and then at night."""

        def _count(self, cost: int = 1) -> None:
            raise RunawayRequestError("no answer (fake)")

    unanswered = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, Unanswered()))
    assert not unanswered["complete"] and "run the load again" in unanswered["stopped"]  # a stop, not a failure

    resumed_client = FakeLseg()
    done = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, resumed_client))
    assert done["complete"], done
    assert done["universe"]["reused"] >= 5  # the five answered before the stop were read back, not asked again

    assert _count(scratch, "SELECT COUNT(*) FROM core.listing") == 9  # 5 share lines (one retired) + 4 index levels
    renamed = (
        "SELECT COUNT(DISTINCT entity_id) FROM core.identifier "
        "WHERE id_type = 'RIC' AND value IN ('CCC.N', 'CCO.N^A24')"
    )
    assert _count(scratch, renamed) == 1  # one listing carries both RICs
    assert _count(scratch, "SELECT COUNT(*) FROM equity.universe WHERE benchmark_listing_id IS NOT NULL") == 4
    # the renamed line left under its old RIC and joined under its new one the same day: one unbroken spell
    assert _count(scratch, "SELECT COUNT(*) FROM equity.index_membership") == 5
    assert _count(scratch, "SELECT COUNT(*) FROM equity.index_membership WHERE batch_id IS NULL") == 0
    of_retired = f"JOIN core.identifier i ON i.entity_type = 'listing' AND i.value = '{RETIRED}'"
    with scratch.connect() as c:

        def one(sql: str) -> Any:
            return c.execute(sa.text(sql)).scalar_one()

        assert (
            one(
                f"SELECT CONVERT(VARCHAR(10), m.end_date, 23) FROM equity.index_membership m {of_retired} "
                "AND i.entity_id = m.listing_id"
            )
            == "2024-02-15"
        )
        split = c.execute(
            sa.text(
                "SELECT ratio, CONVERT(VARCHAR(10), ex_date, 23) FROM equity.corporate_action "
                "WHERE action_type = 'split'"
            )
        ).one()
        assert (split[0], split[1]) == (2.0, "2024-02-01")
        # actions are asked from the first price, not from START: momentum and returns there need them too
        assert one("SELECT MIN(ex_date) FROM equity.corporate_action").isoformat() == "2023-11-09"
        assert (
            one(f"SELECT COUNT(*) FROM equity.price_bar p {of_retired} AND i.entity_id = p.listing_id") > 0
        )  # its history
        delisted = one(
            f"SELECT CONVERT(VARCHAR(10), l.delisted_on, 23) FROM core.listing l {of_retired} "
            "AND i.entity_id = l.listing_id"
        )
        assert delisted == "2024-02-14"  # its last trading day
        assert one("SELECT COUNT(*) FROM equity.classification WHERE sector = 'Energy' AND valid_to IS NULL") == 5
        assert one("SELECT COUNT(*) FROM core.issuer WHERE domicile_country = 'IE'") == 1  # registered abroad
    assert _count(scratch, "SELECT COUNT(*) FROM equity.share_count WHERE kind = 'float'") == 5
    assert _count(scratch, "SELECT COUNT(*) FROM equity.financial_fact WHERE item = 'revenue'") == 5
    # the yearly items, one field per request, dated by the year's announcement from the quarterly statements
    assert (
        _count(scratch, "SELECT COUNT(*) FROM equity.financial_fact WHERE item = 'depreciation' AND period_type = 'FY'")
        == 5
    )
    assert (
        _count(scratch, "SELECT COUNT(*) FROM equity.financial_fact WHERE item = 'loans_net' AND period_type = 'I'")
        == 5
    )
    assert _count(scratch, "SELECT COUNT(*) FROM equity.price_bar WHERE vendor_id = 1") > 300

    repeat_client = FakeLseg()
    again = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, repeat_client))
    assert again["complete"] and repeat_client.requests == 0  # everything was landed already
    changes = written(again)  # as notebook 02 counts them: a repeat writes nothing, memberships included
    assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()


def test_the_loaded_database_copies_exactly_and_only_once(scratch: Engine, tmp_path: Path) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from research_core.data.db.copy import CopyRefusedError, copy_database  # noqa: PLC0415

    target_db = replace(get_settings().database, name=f"{SCRATCH}_copy")
    db_engine.create_database(target_db)
    target = db_engine.make_engine(target_db)
    try:
        migrate.upgrade_to_latest(target)
        report = copy_database(scratch, target)
        assert all(t.ok for t in report), [t for t in report if not t.ok]
        assert sum(t.target_rows for t in report) > 300
        with pytest.raises(CopyRefusedError, match="already holds data"):
            copy_database(scratch, target)
    finally:
        target.dispose()
        master = sa.create_engine(
            db_engine.connection_url(replace(target_db, name="master")), isolation_level="AUTOCOMMIT"
        )
        with master.connect() as c:
            c.execute(sa.text(f"ALTER DATABASE [{target_db.name}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE"))
            c.execute(sa.text(f"DROP DATABASE [{target_db.name}]"))
        master.dispose()


def test_a_refresh_asks_prices_by_the_call_and_a_window_without_events_is_fine(scratch: Engine) -> None:
    since = dt.date(2024, 3, 1)  # after the split and the dividend: both asked again, neither written
    client = FakeLseg()
    refreshed = load_lseg(scratch, start=START, end=END, since=since, client=cast(LsegClient, client))
    assert refreshed["complete"], refreshed
    assert refreshed["actions"]["corporate_actions"]["inserted"] == 0
    # four share lines alive in March, one get_data call; only the index levels are histories (one per RIC)
    assert refreshed["prices"]["requests"] == 2
    assert client.lseg_requests == client.requests + 3  # 4 levels in one history: 3 more than one request

    # members and splits are replayed once prices and counts are in, as a build does them: from the raw zone
    assert refreshed["universe_after_prices"]["requests"] == 0
    assert refreshed["actions_after_shares"]["requests"] == 0

    repeat = FakeLseg()
    again = load_lseg(scratch, start=START, end=END, since=since, client=cast(LsegClient, repeat))
    assert again["complete"] and repeat.requests == 0  # a rerun the same day reads every answer back
    changes = written(again)  # and, the replays having seen the refresh's prices, writes nothing
    assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()


#: The review of 2024-03-18, of which the events say nothing: CCC moved up to the S&P 500, BBB left it for no index.
REVIEWED = {".SPX": ["AAA.N", "CCC.N"], ".MID": [], ".SPCY": ["DDD.N"]}


class FakeReview(FakeLseg):
    """After the review: CCC has a new ISIN, and DDD's daily closes come adjusted for a dividend since."""

    def __init__(self) -> None:
        super().__init__()
        self.past_lists: list[str] = []

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        if fields_ == f.SNAPSHOT_FIELDS:
            self._count()
            members = REVIEWED[universe[0][2:]]
            return pd.DataFrame({"Instrument": members, "Exchange Ticker": [r.split(".")[0] for r in members]})
        if fields_ == f.PAST_MEMBER_FIELDS:
            self._count()
            day = (params or {})["SDate"]
            self.past_lists.append(f"{universe[0]} {day}")
            lists = REVIEWED if day >= "2024-03-18" else MEMBERS
            return pd.DataFrame({"Instrument": universe[0], f.PAST_MEMBER_COLUMN: lists[universe[0]]})
        answer = super().get_data(universe, fields_, params)
        if fields_ == f.INSTRUMENT_FIELDS:
            answer.loc[answer["Instrument"] == "CCC.N", "ISIN"] = "USCCCNEW1000"
        if fields_ == f.DAILY_FIELDS:
            answer["Price Close"] = answer["Price Close"].mask(
                answer["Instrument"] == "DDD.N", answer["Price Close"] * 0.9
            )
        return answer


def test_a_refresh_takes_todays_lists_and_codes_and_no_adjusted_price(tmp_path: Path) -> None:
    since = dt.date(2024, 3, 11)
    with scratch_database(f"{SCRATCH}_reviewed", tmp_path) as engine:

        def rows(sql: str) -> list[Any]:
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        def refresh(client: FakeLseg) -> dict[str, Any]:
            return load_lseg(engine, start=START, end=END, since=since, client=cast(LsegClient, client))

        assert load_lseg(engine, start=START, end=END, client=cast(LsegClient, FakeLseg()))["complete"]
        of = (
            "(SELECT entity_id FROM core.identifier WHERE entity_type = 'listing' AND id_type = 'RIC' AND value = '{}')"
        )
        closes = f"SELECT trade_date, [close] FROM equity.price_bar WHERE listing_id = {of} ORDER BY 1".format("DDD.N")
        built = rows(closes)
        with engine.begin() as c:  # the build was made before the review: LSEG is asked again who the members are
            today = dt.date.today()
            for asked, before in ((today, dt.date(2024, 3, 8)), (today.replace(day=1), dt.date(2024, 3, 1))):
                c.execute(
                    sa.text("UPDATE ingest.batch SET source = REPLACE(source, :asked, :before)"),
                    {"asked": asked.isoformat(), "before": before.isoformat()},
                )
        client = FakeReview()
        refreshed = refresh(client)
        assert client.past_lists and len(client.past_lists) == len(set(client.past_lists))
        assert refreshed["complete"], refreshed
        assert refreshed["universe"]["moves_events_miss"] == {
            "BBB.OQ": "SP500 -> none 2024-03-18",
            "CCC.N": "SP400 -> SP500 2024-03-18",
        }
        spells = (
            "SELECT d.code, CONVERT(VARCHAR(10), m.start_date, 23), CONVERT(VARCHAR(10), m.end_date, 23) "
            "FROM equity.index_membership m JOIN equity.index_definition d ON d.index_id = m.index_id "
            f"WHERE m.listing_id = {of} ORDER BY 2"
        )
        assert rows(spells.format("BBB.OQ")) == [("SP500", START, "2024-03-18")]
        assert rows(spells.format("CCC.N")) == [("SP400", START, "2024-03-18"), ("SP500", "2024-03-18", None)]
        assert refreshed["prices"]["refreshed_by_history"] == 1 and rows(closes) == built
        isins = f"SELECT value, valid_to FROM core.identifier WHERE id_type = 'ISIN' AND entity_id = {of}"
        assert dict(rows(isins.format("CCC.N"))) == {"USCCCXXX1000": dt.date.today(), "USCCCNEW1000": None}
        assert run_checks(engine, [by_name("wrong_listing_facts")])[0].value == 0.0

        repeat = FakeReview()
        changes = written(refresh(repeat))
        assert not repeat.past_lists  # asked once, ever
        assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()


class FakeMove(FakeLseg):
    """DDD has moved from New York to Nasdaq: the lists name DDD.OQ, and DDD.N answers with New York's last trades."""

    def __init__(self) -> None:
        super().__init__()
        self.priced: set[str] = set()

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        self.priced |= set(universe) if fields_ == f.DAILY_FIELDS else set()
        answer = super().get_data(universe, fields_, params)
        return answer.replace({"Instrument": {"DDD.N": "DDD.OQ"}}) if fields_ == f.SNAPSHOT_FIELDS else answer

    @staticmethod
    def _close(ric: str, day: pd.Timestamp) -> float:
        close = FakeLseg._close(ric.replace("DDD.OQ", "DDD.N"), day)
        return close + 0.02 if ric == "DDD.N" else close


def test_a_share_that_moves_exchange_is_priced_under_its_new_code_alone(tmp_path: Path) -> None:
    since = dt.date(2024, 3, 11)
    with scratch_database(f"{SCRATCH}_moved", tmp_path) as engine:

        def rows(sql: str) -> list[Any]:
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        assert load_lseg(engine, start=START, end=END, client=cast(LsegClient, FakeLseg()))["complete"]
        share = "(SELECT entity_id FROM core.identifier WHERE id_type = 'RIC' AND value = 'DDD.N')"
        closes = f"SELECT trade_date, [close] FROM equity.price_bar WHERE listing_id = {share} ORDER BY 1"
        built = rows(closes)
        with engine.begin() as c:  # a day passes: LSEG is asked again who the members are
            c.execute(
                sa.text("UPDATE ingest.batch SET source = REPLACE(source, :today, 'the day before')"),
                {"today": dt.date.today().isoformat()},
            )
        for again in (False, True):
            client = FakeMove()
            refreshed = load_lseg(engine, start=START, end=END, since=since, client=cast(LsegClient, client))
            assert refreshed["complete"] and rows(closes) == built
            assert refreshed["universe"]["moved_exchange"] == ([] if again else ["DDD.OQ"])
            assert again or client.priced >= {"AAA.N", "DDD.OQ"}
            assert "DDD.N" not in client.priced
        assert written(refreshed)[["inserted", "updated"]].to_numpy().sum() == 0
        codes = f"SELECT value, valid_to FROM core.identifier WHERE id_type = 'RIC' AND entity_id = {share}"
        assert dict(rows(codes)) == {"DDD.N": dt.date.today(), "DDD.OQ": None}
        assert rows(f"SELECT exchange_mic FROM core.listing WHERE listing_id = {share}") == [("XNAS",)]
        spells = f"SELECT start_date, end_date FROM equity.index_membership WHERE listing_id = {share}"
        assert rows(spells) == [(dt.date.fromisoformat(START), None)]  # its history and its memberships are one share's
        assert run_checks(engine, [by_name("wrong_listing_facts")])[0].value == 0.0


class FakeNewCompany(FakeLseg):
    """AAA has reorganised under a holding company: the same RIC, another CUSIP. LSEG passes over BBB altogether."""

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        answer = super().get_data(universe, fields_, params)
        if fields_ == f.INSTRUMENT_FIELDS:
            answer.loc[answer["Instrument"] == "AAA.N", ["ISIN", "CUSIP"]] = ["USAAAHLD1000", "AAAHLD100"]
            return answer[answer["Instrument"] != "BBB.OQ"]
        return answer


def test_a_share_keeps_its_company_whatever_lseg_calls_it(tmp_path: Path) -> None:
    gate = by_name("accounts_without_a_share")
    with scratch_database(f"{SCRATCH}_company", tmp_path) as engine:

        def rows(sql: str) -> list[Any]:
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        assert load_lseg(engine, start=START, end=END, client=cast(LsegClient, FakeLseg()))["complete"]
        companies = "SELECT listing_id, issuer_id FROM core.listing ORDER BY listing_id"
        built = rows(companies)
        with engine.begin() as c:  # a month passes: LSEG is asked again for every code
            c.execute(
                sa.text("UPDATE ingest.batch SET source = source + ' asked before' WHERE dataset = 'instruments'")
            )
        for kept in (["AAA.N"], []):  # the second time the new code is the company's already
            client = cast(LsegClient, FakeNewCompany())
            refreshed = load_lseg(engine, start=START, end=END, since=dt.date(2024, 3, 11), client=client)
            assert refreshed["complete"] and refreshed["universe"]["issuers_created"] == 0
            assert refreshed["universe"]["companies_kept"] == kept
            assert rows(companies) == built
        assert written(refreshed)[["inserted", "updated"]].to_numpy().sum() == 0
        codes = (
            "SELECT c.value FROM core.identifier c JOIN core.listing l ON l.issuer_id = c.entity_id "
            "JOIN core.identifier r ON r.entity_type = 'listing' AND r.entity_id = l.listing_id AND r.value = 'AAA.N' "
            "WHERE c.entity_type = 'issuer' AND c.id_type = 'CUSIP' ORDER BY c.value"
        )
        assert rows(codes) == [("AAAHLD",), ("AAAXXX",)]  # one company under both
        assert run_checks(engine, [gate])[0].value == 0.0
        with engine.begin() as c:  # as a refresh left it until 2026-12-28: the share with a second company
            second = c.execute(
                sa.text("INSERT INTO core.issuer (name) OUTPUT inserted.issuer_id VALUES ('AAA')")
            ).scalar()
            c.execute(sa.text("UPDATE core.listing SET issuer_id = :i WHERE listing_id = :l"), {"i": second, "l": 1})
        assert run_checks(engine, [gate])[0].value == 1.0


#: How LSEG spells the month a RIC retires in: this one, as the RICs of the test's database are stored today.
THIS_MONTH = f"{chr(64 + dt.date.today().month)}{dt.date.today():%y}"
LEFT, RENAMED_OLD, RENAMED_NEW = f"BBB.OQ^{THIS_MONTH}", f"DDD.N^{THIS_MONTH}", "NEW.N"


class FakeDepartures(FakeLseg):
    """The day after: BBB left the market on 2024-03-20 and DDD trades as NEW; LSEG gives neither old RIC a code.

    Nor does it answer BBB's last days by ``get_data`` yet, only as a history.
    """

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        before = {LEFT: "BBB.OQ", RENAMED_NEW: "DDD.N", RENAMED_OLD: "DDD.N"}
        answers = []
        if fields_ == f.EVENT_FIELDS:
            answers.append(super().get_data(universe, fields_, params))
            events = [(".SPX", LEFT, "Leaver"), (".SPCY", RENAMED_OLD, "Leaver"), (".SPCY", RENAMED_NEW, "Joiner")]
            for index, ric, change in events:
                row = {"Instrument": index, "Date": "2024-03-20", "Constituent RIC": ric, "Constituent Name": ric}
                answers += [pd.DataFrame([row | {"Change": change}])] if list(universe) == [index] else []
            return pd.concat([a for a in answers if not a.empty] or answers[:1], ignore_index=True)
        if fields_ == f.SNAPSHOT_FIELDS:
            members = super().get_data(universe, fields_, params)
            members["Instrument"] = members["Instrument"].map(
                lambda r: {"BBB.OQ": LEFT, "DDD.N": RENAMED_NEW}.get(r, r)
            )
            return members[members["Instrument"] != LEFT]
        for ric in universe:  # one answer per RIC, as the two spellings of DDD are one share to the parent
            answers.append(super().get_data([before.get(ric, ric)], fields_, params).assign(asked=ric))
        answer = pd.concat(answers, ignore_index=True)
        own = answer["Instrument"] == answer["asked"].map(lambda r: before.get(r, r))  # BBB's dividends go to anyone
        answer = answer[own].assign(Instrument=answer["asked"]).drop(columns="asked")
        if fields_ == f.INSTRUMENT_FIELDS:
            answer.loc[answer["Instrument"].isin([LEFT, RENAMED_OLD]), ["ISIN", "CUSIP"]] = ""
        if fields_ == f.DAILY_FIELDS:
            answer = answer[~answer["Instrument"].isin([LEFT, RENAMED_OLD])]
        return answer.reset_index(drop=True)

    def get_history(self, universe: Sequence[str], fields_: Sequence[str], start: str, end: str) -> pd.DataFrame:
        bars = super().get_history([r.replace(LEFT, "BBB.OQ") for r in universe], fields_, start, end)
        bars["Instrument"] = bars["Instrument"].str.replace("BBB.OQ", LEFT)
        return bars[(bars["Instrument"] != LEFT) | (bars["Date"] < pd.Timestamp("2024-03-20"))]


@pytest.mark.parametrize("recorded_twice", [False, True])
def test_a_share_that_leaves_keeps_its_listing_and_its_history(
    recorded_twice: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = dt.date(2024, 3, 11)
    gate = by_name("retired_shares_recorded_twice")
    with scratch_database(f"{SCRATCH}_retired", tmp_path) as engine:

        def rows(sql: str) -> list[Any]:
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        def refresh() -> dict[str, Any]:
            return load_lseg(engine, start=START, end=END, since=since, client=cast(LsegClient, FakeDepartures()))

        built = load_lseg(engine, start=START, end="2024-03-08", client=cast(LsegClient, FakeLseg()))
        assert built["complete"]
        of = "SELECT entity_id FROM core.identifier WHERE entity_type = 'listing' AND id_type = 'RIC' AND value = "
        listing, n_listings = rows(f"{of} 'BBB.OQ'")[0][0], len(rows("SELECT listing_id FROM core.listing"))
        with engine.begin() as c:  # a day passes: LSEG is asked again who the members are
            c.execute(sa.text("UPDATE core.identifier SET loaded_at = DATEADD(day, -1, loaded_at)"))
            c.execute(
                sa.text("UPDATE ingest.batch SET source = REPLACE(source, :today, 'the day before')"),
                {"today": dt.date.today().isoformat()},
            )
        if recorded_twice:  # as every refresh did until 2026-12-27
            with monkeypatch.context() as m:
                m.setattr(ll.LsegLoad, "_follow_retired", lambda self, attr, *_: attr)
                m.setattr(ll.LsegLoad, "_follow_moved", lambda *_: None)
                assert refresh()["complete"]
            assert run_checks(engine, [gate])[0].value == 2.0  # BBB and DDD
            assert not rows(f"SELECT 1 FROM equity.index_membership WHERE listing_id = {listing}")  # its history lost

        refreshed = refresh()
        assert refreshed["complete"] and refreshed["universe"]["retired"] == [LEFT, RENAMED_OLD]
        assert run_checks(engine, [gate])[0].value == 0.0
        assert len(rows("SELECT listing_id FROM core.listing")) == n_listings
        assert rows(f"{of} '{LEFT}'") == [(listing,)] and not rows(f"{of} 'BBB.OQ'")
        day = "CONVERT(VARCHAR(10), {}, 23)".format
        assert rows(
            f"SELECT {day('start_date')}, {day('end_date')} FROM equity.index_membership WHERE listing_id = {listing}"
        ) == [("2024-01-01", "2024-03-20")]
        first_last = f"SELECT {day('MIN(trade_date)')}, {day('MAX(trade_date)')} FROM equity.price_bar WHERE listing_id"
        assert rows(f"{first_last} = {listing}") == [("2024-01-01", "2024-03-19")]  # its last week, by a history
        assert rows(f"SELECT {day('delisted_on')} FROM core.listing WHERE listing_id = {listing}") == [("2024-03-19",)]
        codes = (
            f"SELECT id_type, value, {day('valid_to')} FROM core.identifier WHERE entity_type = 'listing' AND entity_id"
        )
        assert set(rows(f"{codes} = {listing}")) == {
            ("RIC", LEFT, None),
            ("ISIN", "USBBBXXX1000", None),
            ("CUSIP", "BBBXXX100", None),
            ("TICKER", "BBB", "2024-03-20"),  # another company may trade as BBB now
        }
        # DDD only changed its name: one share under both RICs, a member without a break, prices from the start
        assert rows(f"{of} '{RENAMED_OLD}'") == rows(f"{of} '{RENAMED_NEW}'")
        assert rows(f"{first_last} = ({of} '{RENAMED_NEW}')") == [("2024-01-01", END)]
        assert rows(
            f"SELECT {day('start_date')}, {day('end_date')} FROM equity.index_membership "
            f"WHERE listing_id = ({of} '{RENAMED_NEW}')"
        ) == [("2024-01-01", None)]

        changes = written(refresh())
        assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()
        with engine.begin() as c:  # dated when only a part of its prices was in: the next refresh puts it right
            c.execute(
                sa.text("UPDATE core.identifier SET valid_to = '2024-03-09' WHERE id_type = 'TICKER' AND value = 'BBB'")
            )
        refresh()
        assert ("TICKER", "BBB", "2024-03-20") in rows(f"{codes} = {listing}")


class FakeEstimates(FakeLseg):
    """LSEG's estimate answers: every per-share figure quoted in today's shares, as LSEG restates them."""

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        p = params or {}
        stems = {m: f.consensus_fields(m) for m in f.ESTIMATE_STEMS}
        name = {
            "eps": "Earnings Per Share",
            "revenue": "Revenue",
            "ebit": "EBIT",
            "dps": "Dividend Per Share",
            "cfps": "Cash Flow Per Share",
            "roe": "Return On Equity",
        }
        for measure, fields_of in stems.items():
            if list(fields_) == fields_of:
                self._count()
                ends = pd.date_range(p["SDate"], p["EDate"], freq="ME")
                n = name[measure]
                return pd.DataFrame(
                    [
                        {
                            "Instrument": r,
                            f"{n} - Mean": 2.0,
                            "Calc Date": d,
                            "Period End Date": "2024-12-31",
                            f"{n} - Median": 2.0,
                            f"{n} - Standard Deviation": 0.1,
                            f"{n} - Number of Included Estimates": 5,
                        }
                        for r in universe
                        for d in ends
                    ]
                )
            if list(fields_) == f.actual_fields(measure):
                self._count()
                return pd.DataFrame(
                    {
                        "Instrument": list(universe),
                        f"{name[measure]} - Actual": 4.0,
                        "Period End Date": "2023-12-31",
                        "Report Date": "2024-02-10 07:00:00",
                    }
                )
        if list(fields_) == f.REVISION_FIELDS:
            # asked as a history, LSEG never answers these: the load must ask one date at a time
            assert "EDate" not in p and "Frq" not in p, p
            self._count()
            return pd.DataFrame(
                {
                    "Instrument": list(universe),
                    "Number of Analysts Revising Up": 1,
                    "Number of Analysts Revising Down": 2,
                }
            )
        return super().get_data(universe, fields_, params)


JOINER, JOINED = "JJJ.N", "2024-03-12"


class FakeJoiner(FakeEstimates):
    """A share trading since long before it joins the S&P 500 on 2024-03-12; answers keep to their request's window."""

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        answer = super().get_data(universe, fields_, params)
        if fields_ == f.SNAPSHOT_FIELDS and list(universe) == ["0#.SPX"]:
            return pd.concat([answer, pd.DataFrame({"Instrument": [JOINER], "Exchange Ticker": ["JJJ"]})])
        if fields_ == f.EVENT_FIELDS and list(universe) == [".SPX"]:
            row = {"Instrument": ".SPX", "Date": JOINED, "Constituent RIC": JOINER, "Constituent Name": "J"}
            return pd.concat([answer, pd.DataFrame([row | {"Change": "Joiner"}])])
        if fields_ == f.DIVIDEND_FIELDS and JOINER in universe:
            dividend = {"Instrument": JOINER, "Dividend Ex Date": "2024-02-09", "Gross Dividend Amount": 0.25}
            return pd.concat(
                [answer, _within(pd.DataFrame([dividend | {"Dividend Type": "Regular"}]), "Dividend Ex Date", params)]
            )
        return _within(answer, "Date", params) if fields_ == f.SHARES_FIELDS else answer


@pytest.mark.parametrize("cut_short", [False, True])
def test_a_share_that_joins_after_the_build_gets_the_history_a_build_would_have_asked(
    cut_short: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since, today = dt.date(2024, 3, 11), dt.date(2024, 3, 20)
    gate = by_name("joiners_without_history")
    with scratch_database(f"{SCRATCH}_joined", tmp_path) as engine:

        def rows(sql: str) -> list[Any]:
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        def refresh() -> dict[str, Any]:
            client = cast(LsegClient, FakeJoiner())
            prices = load_lseg(engine, start=START, end=END, since=since, client=client)
            return {"lseg": prices, "estimates": refresh_estimates(engine, today=today, client=client)}

        assert load_lseg(engine, start=START, end="2024-03-08", client=cast(LsegClient, FakeLseg()))["complete"]
        first = cast(LsegClient, FakeEstimates())
        assert load_estimates(engine, start=START, end="2024-02-29", today=today, client=first)["complete"]
        with engine.begin() as c:  # a day passes: LSEG is asked again who the members are
            c.execute(
                sa.text("UPDATE ingest.batch SET source = REPLACE(source, :today, 'the day before')"),
                {"today": dt.date.today().isoformat()},
            )
        day = "CONVERT(VARCHAR(10), {}, 23)".format
        joiner = f"(SELECT entity_id FROM core.identifier WHERE id_type = 'RIC' AND value = '{JOINER}')"
        first_bar = f"SELECT {day('MIN(trade_date)')} FROM equity.price_bar WHERE listing_id = {joiner}"
        if cut_short:  # as every refresh did until 2026-12-27
            with monkeypatch.context() as m:
                m.setattr(ll, "joiner_rics", lambda *_, **__: [])
                m.setattr(ll.LsegLoad, "_history_missing", lambda self, spans, since: spans.iloc[:0])
                m.setattr(normalize, "closes_agree", lambda fresh, held: set(fresh["ric"]))
                assert load_lseg(engine, start=START, end=END, since=since, client=cast(LsegClient, FakeJoiner()))[
                    "complete"
                ]
            assert rows(first_bar) == [("2024-03-11",)]
            assert run_checks(engine, [gate])[0].value == 1.0

        refreshed = refresh()
        assert refreshed["lseg"]["complete"] and refreshed["estimates"]["complete"]
        assert refreshed["lseg"]["prices"]["asked_their_history"] == 1  # nobody else's
        assert rows(first_bar) == [("2024-01-01",)]
        assert run_checks(engine, [gate])[0].value == 0.0
        spell = f"SELECT {day('start_date')}, end_date FROM equity.index_membership WHERE listing_id = {joiner}"
        assert rows(spell) == [(JOINED, None)]
        assert rows(f"SELECT {day('ex_date')} FROM equity.corporate_action WHERE listing_id = {joiner}") == [
            ("2024-02-09",)
        ]
        counted = f"SELECT {day('as_of_date')} FROM equity.share_count WHERE kind = 'outstanding' AND listing_id"
        assert rows(f"{counted} = {joiner}") == [("2024-01-31",)]
        # a refresh of the estimates has no start of its own: the joiner's reach back to the first day of a real build
        months = f"SELECT DISTINCT {day('as_of_date')} FROM equity.estimate WHERE listing_id = {joiner} ORDER BY 1"
        held = rows(months)
        assert held[0] == ("2000-01-31",) and held[-1] == ("2024-02-29",)

        changes = written(refresh())
        assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()


#: The day the estimates load is "run": the window's month ends are then recent enough for revision counts to be asked
#: (asked later, LSEG would answer the day's counts under their dates: ``load_estimates.revision_days``).
LIVE = dt.date(2024, 3, 1)


def test_estimates_load_in_the_shares_of_their_date_and_resume(scratch: Engine) -> None:
    stopped = load_estimates(
        scratch, start=START, end=END, client=cast(LsegClient, FakeEstimates(throttle_after=7)), today=LIVE
    )
    assert not stopped["complete"] and "run the load again" in stopped["stopped"]
    client = FakeEstimates()
    done = load_estimates(scratch, start=START, end=END, client=cast(LsegClient, client), today=LIVE)
    assert done["complete"], done
    assert done["consensus"]["reused"] >= 7  # what was answered before the stop is read back
    periods = sum(len(p) for p in f.ESTIMATE_PERIODS.values())
    # five share lines (the renamed one asked under both RICs counts once) x two month ends (January and February;
    # the window ends on 29 March) x every measure and period
    assert _count(scratch, "SELECT COUNT(*) FROM equity.estimate") == 5 * 2 * periods
    aaa = "(SELECT entity_id FROM core.identifier WHERE id_type = 'RIC' AND value = 'AAA.N')"
    eps = (
        "SELECT mean FROM equity.estimate WHERE measure = '{m}' AND period = 'FY1' "
        f"AND listing_id = {aaa} AND as_of_date = '{{d}}'"
    )
    with scratch.connect() as c:

        def one(sql: str) -> Any:
            return c.execute(sa.text(sql)).scalar_one()

        assert one(eps.format(m="eps", d="2024-01-31")) == 4.0  # before the 2-for-1 split: twice today's figure
        assert one(eps.format(m="eps", d="2024-02-29")) == 2.0
        assert one(eps.format(m="revenue", d="2024-01-31")) == 2.0  # totals are not per share
        actual = f"SELECT value FROM equity.estimate_actual WHERE measure = 'eps' AND listing_id = {aaa}"
        assert one(actual) == 8.0  # FY2023 in the shares of its year end
        old = "(SELECT entity_id FROM core.identifier WHERE id_type = 'RIC' AND value = 'OLD.N^B24')"
        revised = f"SELECT COUNT(*) FROM equity.estimate_revision WHERE listing_id = {old}"
        assert one(revised) == 2  # a member at the end of January only (FY1 and FY2), not after it left
        for table in ("estimate", "estimate_revision", "estimate_actual"):
            assert one(f"SELECT COUNT(*) FROM equity.{table} WHERE batch_id IS NULL") == 0
    repeat = FakeEstimates()
    again = load_estimates(scratch, start=START, end=END, client=cast(LsegClient, repeat), today=LIVE)
    assert again["complete"] and repeat.requests == 0
    written = [again[step][rows] for step, rows in zip(STEPS_E, ("estimates", "actuals", "revisions"), strict=True)]
    assert all(w["inserted"] == 0 and w["updated"] == 0 for w in written)  # read back, and nothing changed

    # the refresh after the next month end stops part way: with some of its consensus stored, the month is not held
    april = dt.date(2024, 4, 2)

    def refresh(client: FakeEstimates) -> dict[str, Any]:
        return refresh_estimates(scratch, today=april, client=cast(LsegClient, client))

    assert not refresh(FakeEstimates(throttle_after=3))["complete"]
    assert _count(scratch, "SELECT COUNT(*) FROM equity.estimate WHERE as_of_date = '2024-03-31'") > 0
    assert newest_estimate(scratch) == dt.date(2024, 2, 29)
    finished = refresh(FakeEstimates())
    assert finished["complete"] and finished["revisions"]["revisions"]["inserted"] > 0
    assert _count(scratch, "SELECT COUNT(*) FROM equity.estimate WHERE as_of_date = '2024-03-31'") == 5 * periods
    assert newest_estimate(scratch) == dt.date(2024, 3, 31)
    quiet = FakeEstimates()
    assert "up_to_date" in refresh(quiet) and quiet.requests == 0


def test_a_stopped_step_still_reports_what_it_did(scratch: Engine) -> None:
    from research_core.data.db.schema import SEEDED, metadata  # noqa: PLC0415

    with scratch.begin() as conn:  # an empty database again (but for its reference rows): this test loads from nothing
        for t in reversed(metadata.sorted_tables):
            if t not in SEEDED:
                conn.execute(t.delete())
    stopped = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLseg(throttle_after=30)))
    assert not stopped["complete"]
    steps = [s for s in ("universe", "prices", "actions", "shares", "statements") if s in stopped]
    # the step the limit stopped is in the report (it used to vanish), after every step that finished
    assert steps[0] == "universe" and len(steps) > 1
    assert stopped["universe"]["memberships"]["inserted"] > 0


# ---------------------------------------------------------------- London
UK_MEMBERS = {".FTSE": ["AAA.L", "TRST.L"], ".FTMC": ["MMM.L"], ".FTSC": []}  # AAA: also a New York ticker here
UK_FLOATED = {"MMM.L": "2024-02-01"}  # a member today with no joiner event that first traded after the start
UK_CONSOLIDATED = {"AAA.L": "2024-02-15"}  # a 1-for-10 LSEG does not report: the price x10, the shares /10
UK_LEVELS = {".FTSE", ".FTMC", ".FTSC", ".FTASXGBPT", ".FTASXXMGBPT"}


class FakeLondon(FakeLseg):
    """LSEG's London answers: pence, official closes, PermIDs, half-years. Asking for a US RIC fails the test."""

    def _london(self, universe: Sequence[str]) -> list[str]:
        rics = list(universe)
        foreign = [
            r
            for r in rics
            if not (r.split("^")[0].endswith(".L") or r in UK_LEVELS or r[2:] in UK_MEMBERS or r.endswith("="))
        ]
        assert not foreign, f"a London load asked for {foreign}"
        return rics

    def get_data(  # noqa: PLR0911 - one answer per kind of request
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        rics = self._london(universe)
        if fields_ == f.SNAPSHOT_FIELDS:
            self._count()
            members = UK_MEMBERS[rics[0][2:]]
            return pd.DataFrame({"Instrument": members, "Exchange Ticker": [r.split(".")[0] for r in members]})
        if fields_ == f.EVENT_FIELDS:
            self._count()
            return pd.DataFrame(columns=["Instrument", "Date", "Constituent RIC", "Constituent Name", "Change"])
        if fields_ == f.INSTRUMENT_FIELDS:
            self._count()
            share = [not r.startswith(".") for r in rics]
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Company Common Name": [f"{r} plc" if s else "" for r, s in zip(rics, share, strict=True)],
                    "ISIN": [f"GB{_security(r)}0" if s else "" for r, s in zip(rics, share, strict=True)],
                    "SEDOL": "",
                    "CUSIP": "",
                    "Exchange Country Code": ["GB" if s else "" for s in share],
                    "Exchange Ticker": [r.split(".")[0] if s else "" for r, s in zip(rics, share, strict=True)],
                }
            )
        if fields_ == f.UK_COMPANY_FIELDS:
            self._count()
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Organization PermID": [4_000_000 + sum(map(ord, r)) for r in rics],  # one per company
                    "Country ISO Code of Incorporation": ["JE" if r == "MMM.L" else "GB" for r in rics],
                    "TRBC Industry Name": [f.INVESTMENT_TRUST_INDUSTRY if r == "TRST.L" else "Banks" for r in rics],
                }
            )
        if fields_ == f.DIVIDEND_CURRENCY_FIELDS:
            self._count()
            dividends = pd.DataFrame(
                {
                    "Instrument": ["AAA.L"],
                    "Dividend Ex Date": ["2024-02-08"],
                    "Gross Dividend Amount": [0.25],
                    "Dividend Type": ["Interim"],
                    "Currency": ["GBP"],
                }
            )
            return _within(dividends[dividends["Instrument"].isin(rics)], "Dividend Ex Date", params)
        if fields_ == f.UK_STATEMENT_FIELDS:
            self._count()
            yearly = (params or {}).get("Frq") == "FY"
            ends = ["2023-12-31"] if yearly else ["2023-06-30", "2023-12-31"]
            rows = [
                {
                    "Instrument": r,
                    "Period End Date": e,
                    **{col: None for col, _, _ in f.UK_STATEMENT_ITEMS.values()},
                    "Revenue from Business Activities - Total": 200.0 if yearly else 100.0,
                    "Total Assets": 1000.0,
                    "Original Announcement Date Time": "2024-02-20" if e.endswith("12-31") else "2023-08-01",
                }
                for r in rics
                for e in ends
            ]
            return pd.DataFrame(rows)
        if fields_ == f.UK_CAPITAL_CHANGE_FIELDS:
            self._count()
            return pd.DataFrame(columns=["Instrument", "Capital Change Ex Date", "Adjustment Factor"])
        if fields_ == f.QUOTE_CURRENCY_FIELDS:
            self._count()
            return pd.DataFrame({"Instrument": rics, "CF_CURR": "GBp"})
        if fields_ == f.SHARES_FIELDS:  # month ends; the consolidated line's count falls tenfold
            self._count()
            ends = ["2024-01-31", "2024-02-29"]
            return pd.DataFrame(
                [
                    {
                        "Instrument": r,
                        "Issue Default Shares Outstanding": 1e8 if r in UK_CONSOLIDATED and e > "2024-02" else 1e9,
                        "Date": e,
                    }
                    for r in rics
                    for e in ends
                ]
            )
        if fields_ == f.PRICE_CURRENCY_FIELDS:  # a refresh's prices, each with today's quote currency
            daily = self._daily(rics, str((params or {})["SDate"]), str((params or {})["EDate"]))
            daily["Price Close"] = 250.0
            return daily.assign(Currency="GBp")
        return super().get_data(rics, fields_, params)

    def get_history(self, universe: Sequence[str], fields_: Sequence[str], start: str, end: str) -> pd.DataFrame:
        rics = self._london(universe)
        self._count(len(rics))
        rows = [
            {
                "Instrument": r,
                "Date": d,
                **dict.fromkeys(fields_, 25.0 if d < pd.Timestamp(UK_CONSOLIDATED.get(r, START)) else 250.0),
            }
            for r in rics
            for d in pd.bdate_range(max(start, UK_FLOATED.get(r, START)), min(end, END))
        ]
        return pd.DataFrame(rows, columns=["Instrument", "Date", *fields_])


class FakeLondonInDollars(FakeLondon):
    """The investment trust trades in dollars."""

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        answer = super().get_data(universe, fields_, params)
        column = {tuple(f.QUOTE_CURRENCY_FIELDS): "CF_CURR", tuple(f.PRICE_CURRENCY_FIELDS): "Currency"}
        if (quoted := column.get(tuple(fields_))) is not None:
            answer[quoted] = answer[quoted].mask(answer["Instrument"] == "TRST.L", "USD")
        return answer


def test_a_london_share_quoted_in_dollars_stays_so(tmp_path: Path) -> None:
    with scratch_database(f"{SCRATCH}_dollars", tmp_path) as engine:

        def load(since: dt.date | None = None) -> dict[str, Any]:
            client = cast(LsegClient, FakeLondonInDollars())
            return load_lseg(engine, start=START, end=END, since=since, client=client, market="UK")

        def currencies() -> list[Any]:
            query = (
                "SELECT i.value, l.currency, MIN(p.currency), MAX(p.currency) FROM core.listing l "
                "JOIN core.identifier i ON i.entity_type = 'listing' AND i.entity_id = l.listing_id "
                "AND i.id_type = 'RIC' JOIN equity.price_bar p ON p.listing_id = l.listing_id "
                "WHERE i.value IN ('TRST.L', 'MMM.L') GROUP BY i.value, l.currency ORDER BY 1"
            )
            with engine.connect() as c:
                return [tuple(r) for r in c.execute(sa.text(query)).all()]

        assert load()["complete"]
        assert currencies() == [("MMM.L", "GBX", "GBX", "GBX"), ("TRST.L", "USD", "USD", "USD")]
        with engine.begin() as c:  # as every refresh left it until 2026-12-27, its prices saying otherwise
            c.execute(sa.text("UPDATE core.listing SET currency = 'GBX' WHERE currency = 'USD'"))
        gate = by_name("wrong_listing_facts")
        assert run_checks(engine, [gate])[0].value == 1.0
        assert load(dt.date(2024, 3, 1))["complete"]
        assert currencies()[1] == ("TRST.L", "USD", "USD", "USD") and run_checks(engine, [gate])[0].value == 0.0
        changes = written(load(dt.date(2024, 3, 1)))
        assert changes[["inserted", "updated"]].to_numpy().sum() == 0, changes.to_string()


class FakeLondonEstimates(FakeEstimates, FakeLondon):
    """London's estimate requests: asked in pounds, for London's RICs only."""

    def get_data(
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        if list(fields_) in [f.consensus_fields(m) for m in f.ESTIMATE_STEMS]:
            assert (params or {}).get("Curn") == "GBP", params  # else Vodafone's come in euros, Shell's in dollars
            self._london(universe)
        return super().get_data(universe, fields_, params)


def test_london_loads_beside_new_york_without_touching_it(scratch: Engine) -> None:
    before = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLseg()))  # New York, all landed
    assert before["complete"], before
    done = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLondon()), market="UK")
    assert done["complete"], done
    # all in pence: the consolidation's jump is read (no split explains it yet) and is not a change of currency
    assert done["quotes"]["quotes"] == {"listings_read": 1, "listings_with_other_currencies": 0}
    with scratch.connect() as c:

        def rows(sql: str) -> list[Any]:
            return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        london = rows(
            "SELECT i.value, l.instrument_type, l.currency, s.incorporation_country FROM core.listing l "
            "JOIN core.identifier i ON i.entity_type = 'listing' AND i.entity_id = l.listing_id AND i.id_type = 'RIC' "
            "JOIN core.issuer s ON s.issuer_id = l.issuer_id WHERE l.exchange_mic = 'XLON' ORDER BY i.value"
        )
        assert london == [
            ("AAA.L", "equity", "GBX", "GB"),
            ("MMM.L", "equity", "GBX", "JE"),
            ("TRST.L", "fund", "GBX", "GB"),  # an investment trust
        ]
        # one ticker, two markets: both recorded
        tickers = rows("SELECT market FROM core.identifier WHERE id_type = 'TICKER' AND value = 'AAA' ORDER BY market")
        assert tickers == [("GB",), ("US",)]
        assert rows("SELECT COUNT(*) FROM core.identifier WHERE entity_type = 'issuer' AND id_type = 'PERMID'") == [
            (3,)
        ]
        currencies = rows(
            "SELECT DISTINCT l.instrument_type, p.currency FROM equity.price_bar p "
            "JOIN core.listing l ON l.listing_id = p.listing_id "
            "WHERE (l.exchange_mic = 'XLON' OR l.currency = 'GBP') AND l.instrument_type <> 'fx' "
            "ORDER BY 1, 2"
        )
        assert currencies == [("equity", "GBX"), ("fund", "GBX"), ("index", "GBP")]  # shares in pence, levels in pounds
        assert rows("SELECT currency, amount FROM equity.corporate_action WHERE currency = 'GBP'") == [("GBP", 0.25)]
        revenue = rows(
            "SELECT period_type, value, unit FROM equity.financial_fact f "
            "JOIN core.listing l ON l.issuer_id = f.issuer_id "
            "WHERE l.exchange_mic = 'XLON' AND f.item = 'revenue' AND l.instrument_type = 'equity' "
            "GROUP BY period_type, value, unit ORDER BY period_type"
        )
        assert revenue == [("FY", 200.0, "GBP"), ("YTD", 100.0, "GBP")]  # the second half is in the year
        # the pound in dollars, day by day: what research turns dividends declared abroad into pounds with
        fx = rows(
            "SELECT l.currency, MIN(p.currency), COUNT(*) FROM core.listing l JOIN equity.price_bar p "
            "ON p.listing_id = l.listing_id WHERE l.instrument_type = 'fx' GROUP BY l.currency ORDER BY l.currency"
        )
        days = len(pd.bdate_range(START, END))
        assert fx == [("EUR", "USD", days), ("GBP", "USD", days)]  # euros: a currency London lines are quoted in
        # a float with no joiner event is a member from its first trade, not from the start of the window
        spells = rows(
            "SELECT m.start_date FROM equity.index_membership m JOIN core.identifier i ON i.entity_type = 'listing' "
            "AND i.entity_id = m.listing_id AND i.id_type = 'RIC' AND i.value = 'MMM.L'"
        )
        assert spells == [(dt.date(2024, 2, 1),)]
        # a consolidation LSEG does not report, confirmed by the share count once the shares step has run
        splits = rows(
            "SELECT a.ex_date, a.ratio FROM equity.corporate_action a "
            "JOIN core.identifier i ON i.entity_type = 'listing' "
            "AND i.entity_id = a.listing_id AND i.id_type = 'RIC' AND i.value = 'AAA.L' WHERE a.action_type = 'split'"
        )
        assert splits == [(dt.date(2024, 2, 15), 0.1)]
    assert done["universe_after_prices"]["requests"] == 0  # replayed from the raw zone
    assert done["actions_after_shares"]["requests"] == 0
    assert done["actions"]["splits_confirmed_by_share_count"] == 0  # no counts yet on the first pass
    assert done["actions_after_shares"]["splits_confirmed_by_share_count"] == 1

    uk_estimates = load_estimates(
        scratch, start=START, end=END, client=cast(LsegClient, FakeLondonEstimates()), market="UK", steps=["consensus"]
    )
    assert uk_estimates["complete"], uk_estimates

    new_york = FakeLseg()
    again = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, new_york))
    assert again["complete"] and new_york.requests == 0  # every US request is described as before, and read back

    # London's refresh, then its repeat the same day: nothing asked again, nothing written (notebook 02's check)
    since = dt.date(2024, 3, 1)
    refreshed = load_lseg(
        scratch, start=START, end=END, since=since, client=cast(LsegClient, FakeLondon()), market="UK"
    )
    assert refreshed["complete"], refreshed
    repeat = FakeLondon()
    twice = load_lseg(scratch, start=START, end=END, since=since, client=cast(LsegClient, repeat), market="UK")
    assert twice["complete"] and repeat.requests == 0
    assert written(twice)[["inserted", "updated"]].to_numpy().sum() == 0, written(twice).to_string()


# ---------------------------------------------------------------- India
IN_LISTED = {"RELI.NS": "INE002A01018", "INFY.NS": "INE009A01021", "ASPN.NS": "INE021A01026"}
#: JB Chemicals: retired in 2026, and LSEG gives no company value for it - only the Nifty 500's files name it a member
IN_RETIRED = {
    "HDFC.NS^B24": "INE001A01036",
    "ASPO.NS^A24": "INE021A01018",
    "OLDX.NS^A07": "INE999Z01011",
    "JBCH.NS^G26": "INE572A01036",
}
IN_NO_VALUE = {"OLDX.NS^A07", "JBCH.NS^G26"}
IN_TICKERS = {"RELI.NS": "RELIANCE", "INFY.NS": "INFY", "ASPN.NS": "ASIANPAINT"}
#: Asian Paints under an older RIC, until a symbol change that coincided with its face-value split (a new ISIN)
IN_LIFE = {
    "ASPO.NS^A24": ("2023-06-01", "2024-01-10"),
    "ASPN.NS": ("2024-01-11", END),
    "HDFC.NS^B24": ("2023-06-01", "2024-02-09"),
}
IN_HISTORY_START = "2023-06-01"  # half a year of prices before the start: the rule needs 126 trading days
IN_BONUS = ("RELI.NS", "2024-02-15")  # a 1:1 bonus issue: the official close halves
IN_LEVELS = {".NIFTY100", ".NIMI150", ".NISM250", ".NIF500TRI", ".NIFTY500"}
IN_PERMID = {
    "RELI.NS": 1,
    "INFY.NS": 2,
    "ASPN.NS": 3,
    "ASPO.NS^A24": 3,
    "HDFC.NS^B24": 4,
    "OLDX.NS^A07": 5,
    "JBCH.NS^G26": 6,
}


class FakeIndia(FakeLseg):
    """LSEG's India answers: a screen, a search, official closes in rupees, quarters. A US or London RIC fails the test.

    ``adjusted``: a refresh's ``TR.PriceClose`` of these RICs comes back adjusted (as for a capital change since).
    """

    def __init__(self, throttle_after: int | None = None, adjusted: Sequence[str] = ()) -> None:
        super().__init__(throttle_after)
        self.adjusted = set(adjusted)
        self.histories: list[str] = []

    @staticmethod
    def _india(universe: Sequence[str]) -> list[str]:
        rics = list(universe)
        foreign = [r for r in rics if not (".NS" in r or r in IN_LEVELS or r in {"INR=", f.IN_SCREEN})]
        assert not foreign, f"an India load asked for {foreign}"
        return rics

    @staticmethod
    def _official(ric: str, day: pd.Timestamp) -> float:
        base = {"RELI.NS": 2000.0, "INFY.NS": 1500.0, "ASPN.NS": 3000.0, "ASPO.NS^A24": 3000.0}.get(ric, 2500.0)
        return base / 2 if ric == IN_BONUS[0] and day >= pd.Timestamp(IN_BONUS[1]) else base

    def search(self, view: str, select: str, filter_: str, top: int) -> pd.DataFrame:
        self._count()
        assert "AssetState eq 'DC'" in filter_ and view == f.IN_SEARCH_VIEW
        rows = [*IN_RETIRED.items(), ("HDFCau.NS^B24", "INE001A01036")]  # an auction book of HDFC's: not a line
        return pd.DataFrame(
            {
                "RIC": [r for r, _ in rows],
                "IssueISIN": [i for _, i in rows],
                "TickerSymbol": ["HDFC" if r.startswith("HDFC") else "" for r, _ in rows],
                "DTSubjectName": [r.split(".")[0] for r, _ in rows],
            }
        )

    def get_data(  # noqa: PLR0911 - one answer per kind of request
        self, universe: Sequence[str], fields_: Sequence[str], params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        rics = self._india(universe)
        p = params or {}
        if fields_ == f.IN_SCREEN_FIELDS:
            self._count()
            listed = [*IN_LISTED.items(), ("NIFTYBEES.NS", "INF204KB14I2")]  # an ETF: not an ordinary share
            return pd.DataFrame(
                {
                    "Instrument": [r for r, _ in listed],
                    "ISIN": [i for _, i in listed],
                    "Exchange Ticker": [IN_TICKERS.get(r, "ETF") for r, _ in listed],
                    "Company Common Name": [r for r, _ in listed],
                    "Instrument Type Code": ["ORD"] * len(listed),
                }
            )
        if fields_ == f.IN_CAP_FIELDS:
            self._count()
            ends = pd.date_range(p["SDate"], p["EDate"], freq="BME")
            rows = [
                {"Instrument": r, "Company Market Cap": 1e12 * (1 + sum(map(ord, r)) % 7), "Date": d}
                for r in rics
                for d in ends
                if r not in IN_NO_VALUE and d <= pd.Timestamp(IN_LIFE.get(r, ("", END))[1]) + pd.offsets.MonthEnd(0)
            ]
            return pd.DataFrame(rows, columns=["Instrument", "Company Market Cap", "Date"])
        if fields_ == f.INSTRUMENT_FIELDS:
            self._count()
            share = [not r.startswith(".") for r in rics]
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Company Common Name": [r if s else "" for r, s in zip(rics, share, strict=True)],
                    "ISIN": [{**IN_LISTED, **IN_RETIRED}.get(r, "") for r in rics],
                    "SEDOL": "",
                    "CUSIP": "",
                    "Exchange Country Code": ["IN" if s else "" for s in share],
                    "Exchange Ticker": [IN_TICKERS.get(r, "") for r in rics],  # none for a retired RIC
                }
            )
        if fields_ == f.UK_COMPANY_FIELDS:
            self._count()
            return pd.DataFrame(
                {
                    "Instrument": rics,
                    "Organization PermID": [5_000_000 + IN_PERMID.get(r, 0) for r in rics],
                    "Country ISO Code of Incorporation": "IN",
                    "TRBC Industry Name": "Banks",
                }
            )
        if fields_ == f.ISIN_HISTORY_FIELDS:
            self._count()
            history = pd.DataFrame(
                {
                    # INFY once under RELI's ISIN of today, as LSEG says of National Standard and Protean: two shares
                    "Instrument": ["ASPN.NS", "ASPN.NS", "RELI.NS", "INFY.NS", "INFY.NS"],
                    "ISIN": ["INE021A01018", "INE021A01026", "INE002A01018", "INE002A01018", "INE009A01021"],
                    "Date": ["1998-08-04", "2024-01-11", "1995-01-02", "2014-06-26", "2015-02-10"],
                }
            )
            return history[history["Instrument"].isin(rics)]
        if fields_ == f.DIVIDEND_CURRENCY_FIELDS:
            self._count()
            dividends = pd.DataFrame(
                {
                    "Instrument": ["INFY.NS"],
                    "Dividend Ex Date": ["2024-02-08"],
                    "Gross Dividend Amount": [18.0],
                    "Dividend Type": ["Interim"],
                    "Currency": ["INR"],
                }
            )
            return _within(dividends[dividends["Instrument"].isin(rics)], "Dividend Ex Date", params)
        if fields_ == f.UK_CAPITAL_CHANGE_FIELDS:
            self._count()
            changes = pd.DataFrame(
                {"Instrument": [IN_BONUS[0]], "Capital Change Ex Date": [IN_BONUS[1]], "Adjustment Factor": [0.5]}
            )
            return _within(changes[changes["Instrument"].isin(rics)], "Capital Change Ex Date", params)
        if fields_ == f.UK_STATEMENT_FIELDS:
            self._count()
            yearly = p.get("Frq") == "FY"
            assert yearly or p.get("Frq") == "FQ", p  # India's quarters, not London's half-years
            quarters = ["2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"]
            statements = [
                {
                    "Instrument": r,
                    "Period End Date": e,
                    **{col: None for col, _, _ in f.UK_STATEMENT_ITEMS.values()},
                    "Revenue from Business Activities - Total": 460.0 if yearly else 100.0,
                    "Total Assets": 1000.0,
                    "Original Announcement Date Time": (pd.Timestamp(e) + pd.Timedelta(days=20)).isoformat(),
                }
                for r in rics
                if r in IN_LISTED
                for e in (["2024-03-31"] if yearly else quarters)
            ]
            return pd.DataFrame(statements)
        if fields_ == f.DAILY_FIELDS:  # a refresh: TR.PriceClose - adjusted for RICs with a capital change since
            rows = []
            for r in rics:
                first, last = IN_LIFE.get(r, (IN_HISTORY_START, END))
                for d in pd.bdate_range(max(p["SDate"], first), min(p["EDate"], last)):
                    close = self._official(r, d) / (2 if r in self.adjusted else 1)
                    rows.append({"Instrument": r, "Date": d, "Price Close": close, "Volume": 1000})
            self._count()
            return pd.DataFrame(rows, columns=["Instrument", "Date", "Price Close", "Volume"])
        return super().get_data(rics, fields_, params)

    def get_history(self, universe: Sequence[str], fields_: Sequence[str], start: str, end: str) -> pd.DataFrame:
        rics = self._india(universe)
        self._count(len(rics))
        self.histories += rics
        if list(fields_) == f.FX_HISTORY_FIELDS:
            days = pd.bdate_range(max(start, IN_HISTORY_START), min(end, END))
            return pd.DataFrame({"Instrument": "INR=", "Date": days, "MID_PRICE": 83.0})
        rows = []
        for r in rics:
            first, last = IN_LIFE.get(r, (IN_HISTORY_START, END))
            for d in pd.bdate_range(max(start, first), min(end, last)):
                px = self._official(r, d)
                rows.append({"Instrument": r, "Date": d, **{k: (px if k != "ACVOL_UNS" else 1000) for k in fields_}})
        return pd.DataFrame(rows, columns=["Instrument", "Date", *fields_])


def test_india_loads_beside_new_york_and_london_without_touching_them(
    scratch: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # India's reads by listing go a chunk at a time (SQL Server's 2,100 parameters): two a chunk splits its four
    monkeypatch.setattr("equity_research.pipelines.load_lseg.ID_CHUNK", 2)
    load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLseg()))  # New York, landed before
    load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeLondon()), market="UK")
    others = (
        "SELECT COUNT(*) FROM equity.index_membership m JOIN core.vendor v ON v.vendor_id = m.vendor_id "
        "WHERE v.vendor_code = 'refinitiv'"
    )
    held = _count(scratch, others), _count(scratch, "SELECT COUNT(*) FROM equity.price_bar")
    done = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeIndia()), market="IN")
    assert done["complete"], done
    # every RIC with a value: the ETF, the auction book, OLDX and JB Chemicals are not
    assert done["discover"]["candidates"] == 5
    assert done["universe_after_prices"]["requests"] == 0 and done["actions_after_shares"]["requests"] == 0
    with scratch.connect() as c:

        def rows(sql: str) -> list[Any]:
            return [tuple(r) for r in c.execute(sa.text(sql)).all()]

        india = rows(
            "SELECT l.listing_id, l.currency, COUNT(*) FROM core.listing l JOIN core.identifier i "
            "ON i.entity_type = 'listing' AND i.entity_id = l.listing_id AND i.id_type = 'RIC' "
            "WHERE l.exchange_mic = 'XNSE' GROUP BY l.listing_id, l.currency"
        )
        assert len(india) == 4 and {r[1] for r in india} == {"INR"}  # Asian Paints: one line, two RICs
        assert sorted(r[2] for r in india) == [1, 1, 1, 2]
        isins = rows(
            "SELECT i.value, i.valid_from, i.valid_to FROM core.identifier i JOIN core.identifier r "
            "ON r.entity_id = i.entity_id AND r.entity_type = 'listing' AND r.id_type = 'RIC' AND r.value = 'ASPN.NS' "
            "WHERE i.entity_type = 'listing' AND i.id_type = 'ISIN' ORDER BY i.valid_from"
        )
        assert isins == [
            ("INE021A01018", dt.date(1900, 1, 1), dt.date(2024, 1, 11)),
            ("INE021A01026", dt.date(2024, 1, 11), None),
        ]
        tickers = rows(
            "SELECT value, market, valid_from, valid_to FROM core.identifier "
            "WHERE id_type = 'TICKER' AND market = 'IN' ORDER BY value"
        )
        # the live lines' symbols as LSEG gives them; the retired line's from the search, dated over its life
        assert tickers == [
            ("ASIANPAINT", "IN", dt.date(1900, 1, 1), None),
            ("HDFC", "IN", dt.date(2023, 6, 1), dt.date(2024, 2, 10)),
            ("INFY", "IN", dt.date(1900, 1, 1), None),
            ("RELIANCE", "IN", dt.date(1900, 1, 1), None),
        ]
        bonus = rows(
            "SELECT a.ex_date, a.ratio FROM equity.corporate_action a JOIN core.identifier i ON i.entity_id = "
            "a.listing_id AND i.entity_type = 'listing' AND i.id_type = 'RIC' AND i.value = 'RELI.NS' "
            "WHERE a.action_type = 'split'"
        )
        assert bonus == [(dt.date(2024, 2, 15), 2.0)]  # confirmed by the official close
        revenue = rows(
            "SELECT period_type, COUNT(*), MAX(value), MIN(unit) FROM equity.financial_fact f "
            "JOIN core.listing l ON l.issuer_id = f.issuer_id WHERE l.exchange_mic = 'XNSE' AND f.item = 'revenue' "
            "AND l.listing_id = (SELECT MIN(entity_id) FROM core.identifier "
            "WHERE id_type = 'RIC' AND value = 'INFY.NS') "
            "GROUP BY period_type ORDER BY period_type"
        )
        assert revenue == [("FY", 1, 460.0, "INR"), ("Q", 3, 100.0, "INR")]  # the fourth quarter is in the year
        members = rows(
            "SELECT d.code, r.value, m.start_date, m.end_date, v.vendor_code FROM equity.index_membership m "
            "JOIN equity.index_definition d ON d.index_id = m.index_id JOIN core.vendor v ON v.vendor_id = m.vendor_id "
            "JOIN core.identifier r ON r.entity_id = m.listing_id AND r.entity_type = 'listing' AND r.id_type = 'RIC' "
            "AND CHARINDEX('^', r.value) = 0 WHERE v.vendor_code = 'repository' ORDER BY r.value"
        )
        # February's month end: HDFC stopped trading on the 9th - too few days traded to be eligible
        assert members == [
            ("IN100", "ASPN.NS", dt.date(2024, 3, 1), None, "repository"),
            ("IN100", "INFY.NS", dt.date(2024, 3, 1), None, "repository"),
            ("IN100", "RELI.NS", dt.date(2024, 3, 1), None, "repository"),
        ]
        rupee = rows("SELECT l.currency FROM core.listing l WHERE l.instrument_type = 'fx' AND l.currency = 'INR'")
        assert rupee == [("INR",)]
    assert _count(scratch, others) == held[0]  # New York's and London's memberships untouched

    new_york, london = FakeLseg(), FakeLondon()
    assert load_lseg(scratch, start=START, end=END, client=cast(LsegClient, new_york))["complete"]
    assert load_lseg(scratch, start=START, end=END, client=cast(LsegClient, london), market="UK")["complete"]
    assert new_york.requests == 0 and london.requests == 0  # their requests are described as before, and read back

    # India's refresh: TR.PriceClose taken where it equals the stored official closes, else a history for that RIC
    since = dt.date(2024, 3, 1)
    refresh = FakeIndia(adjusted=["RELI.NS"])
    refreshed = load_lseg(scratch, start=START, end=END, since=since, client=cast(LsegClient, refresh), market="IN")
    assert refreshed["complete"], refreshed
    assert refreshed["prices"]["refreshed_by_history"] == 1 and set(refresh.histories) >= {"RELI.NS"}
    assert "INFY.NS" not in refresh.histories and "ASPO.NS^A24" not in refresh.histories
    closes = rows_of(
        scratch,
        "SELECT DISTINCT p.[close] FROM equity.price_bar p JOIN core.identifier i ON i.entity_id = p.listing_id "
        "AND i.entity_type = 'listing' AND i.id_type = 'RIC' AND i.value = 'RELI.NS' "
        "WHERE p.trade_date >= '2024-03-01'",
    )
    assert closes == [(1000.0,)]  # the official close, not the adjusted one
    repeat = FakeIndia(adjusted=["RELI.NS"])
    twice = load_lseg(scratch, start=START, end=END, since=since, client=cast(LsegClient, repeat), market="IN")
    assert twice["complete"] and repeat.requests == 0
    assert written(twice)[["inserted", "updated"]].to_numpy().sum() == 0, written(twice).to_string()

    _quality_rules_take_india(scratch)
    _nse_lists_the_nifty_500(scratch, monkeypatch)
    _the_database_alone_is_enough(scratch, since)


def _the_database_alone_is_enough(scratch: Engine, since: dt.date) -> None:
    """With the raw zone gone (a database handed over by itself) loads, refreshes and NSE's replay read its files from
    the database: nothing is asked again and nothing changes.
    """
    india: dict[str, Any] = {"start": START, "end": END, "since": since, "market": "IN"}
    first = load_lseg(scratch, client=cast(LsegClient, FakeIndia(adjusted=["RELI.NS"])), **india)  # NSE's member too
    assert first["complete"], first
    raw = get_settings().raw_dir
    before = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    shutil.rmtree(raw)
    files = "every batch's raw file is in the raw zone or the database"
    assert audit(scratch).set_index("rule").loc[files, "ok"]  # not lost: the database has every one
    clients = {"US": FakeLseg(), "UK": FakeLondon(), "IN": FakeIndia(adjusted=["RELI.NS"])}
    for market, client in clients.items():
        done = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, client), market=market)
        assert done["complete"] and client.requests == 0, (market, done)
        assert written(done)[["inserted", "updated"]].to_numpy().sum() == 0, written(done).to_string()
    refreshed = load_lseg(scratch, client=cast(LsegClient, clients["IN"]), **india)
    assert refreshed["complete"] and clients["IN"].requests == 0, refreshed
    replayed = ln.NseLoad(scratch, cast(Any, FakeNse())).members().as_dict()
    assert replayed["memberships_written"] == 0 and replayed["memberships_deleted"] == 0
    after = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    assert after and all(before[name] == content for name, content in after.items())  # the files as they were landed


def _quality_rules_take_india(scratch: Engine) -> None:
    """India's checks count its indices' short months and its unexplained moves (a bonus LSEG missed); the audit takes
    India's accounts in rupees, and its weekend sessions where its shares and index levels traded (Diwali's Muhurat
    session of Sunday 2023-11-12), while a weekend bar of a share alone is still found.
    """
    measured = {
        r.name: r.value for r in run_checks(scratch, [by_name("in_universe_size"), by_name("in_unexplained_moves")])
    }
    # the fake's one month, March 2024: IN100 holds 3 shares, INMID150 and INSMALL250 none
    assert measured == {"in_universe_size": 3.0, "in_unexplained_moves": 0.0}, measured
    with scratch.begin() as c:  # INFY halves on 1 April with no action to explain it
        c.execute(
            sa.text(
                "INSERT INTO equity.price_bar (listing_id, vendor_id, trade_date, [close], volume, currency, batch_id) "
                "SELECT TOP 1 p.listing_id, p.vendor_id, '2024-04-01', p.[close] / 2, p.volume, p.currency, p.batch_id "
                "FROM equity.price_bar p JOIN core.identifier i ON i.entity_id = p.listing_id "
                "AND i.entity_type = 'listing' AND i.id_type = 'RIC' AND i.value = 'INFY.NS' ORDER BY p.trade_date DESC"
            )
        )
    assert run_checks(scratch, [by_name("in_unexplained_moves")])[0].value == 1.0
    assert (
        run_checks(scratch, [by_name("in_two_live_codes")])[0].value == 0.0
    )  # a retired code beside a live one is not
    with scratch.begin() as c:  # one more live code on INFY's listing, as National Standard's was on Protean's
        c.execute(
            sa.text(
                "INSERT INTO core.identifier (entity_type, entity_id, id_type, value, market, valid_from, vendor_id, "
                "batch_id) SELECT entity_type, entity_id, id_type, 'NATI.NS', market, valid_from, vendor_id, batch_id "
                "FROM core.identifier WHERE entity_type = 'listing' AND id_type = 'RIC' AND value = 'INFY.NS'"
            )
        )
    assert run_checks(scratch, [by_name("in_two_live_codes")])[0].value == 1.0
    with scratch.begin() as c:
        c.execute(sa.text("DELETE FROM core.identifier WHERE id_type = 'RIC' AND value = 'NATI.NS'"))
    weekend, units = (
        "no bars on a weekend (India's: only in a session its shares and index levels traded)",
        "units are shares or the currency of an index's accounts",
    )

    def bar_on(day: str, ric: str) -> None:
        with scratch.begin() as c:
            c.execute(
                sa.text(
                    "INSERT INTO equity.price_bar (listing_id, vendor_id, trade_date, [close], volume, currency, "
                    "batch_id) SELECT TOP 1 p.listing_id, p.vendor_id, :day, p.[close], p.volume, p.currency, "
                    "p.batch_id FROM equity.price_bar p JOIN core.identifier i ON i.entity_id = p.listing_id "
                    "AND i.entity_type = 'listing' AND i.id_type = 'RIC' AND i.value = :ric"
                ),
                {"day": day, "ric": ric},
            )

    bar_on("2023-11-12", "INFY.NS")
    bar_on("2023-11-12", ".NIFTY500")
    planted = rows_of(
        scratch,
        "SELECT i.value, l.instrument_type, l.currency FROM equity.price_bar p JOIN core.listing l "
        "ON l.listing_id = p.listing_id JOIN core.identifier i ON i.entity_id = p.listing_id "
        "AND i.entity_type = 'listing' AND i.id_type = 'RIC' WHERE p.trade_date = '2023-11-12' ORDER BY i.value",
    )
    assert planted == [(".NIFTY500", "index", "INR"), ("INFY.NS", "equity", "INR")], planted
    rules = audit(scratch).set_index("rule").loc[[weekend, units]]
    assert rules["ok"].all(), rules.to_string()
    bar_on("2023-11-18", "INFY.NS")
    assert not audit(scratch).set_index("rule").loc[weekend, "ok"]


def rows_of(engine: Engine, sql: str) -> list[Any]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(sa.text(sql)).all()]


# ---------------------------------------------------------------- NSE's Nifty 500
#: the Nifty 500 of the India fixture: its change file misses Asian Paints' inclusion (a list shows it), HDFC leaves
#: at its merger, and JB Chemicals - a member LSEG's screen cannot see - leaves by a press release
NSE_CHANGES = pd.DataFrame(
    [
        ("2023-06-01", "in", "Reliance Industries Ltd."),
        ("2023-06-01", "in", "Infosys Ltd."),
        ("2023-06-01", "in", "Housing Development Finance Corporation Ltd."),
        ("2023-06-01", "in", "J.B. Chemicals & Pharmaceuticals Ltd."),
        ("2024-02-12", "out", "Housing Development Finance Corporation Ltd.-Merged"),
    ],
    columns=["effective_date", "change", "name"],
).assign(effective_date=lambda f: pd.to_datetime(f["effective_date"]))
NSE_LIST = (
    "Company Name,Industry,Symbol,Series,ISIN Code\n"
    "Reliance Industries Ltd.,Oil,RELIANCE,EQ,INE002A01018\n"
    "Infosys Ltd.,IT,INFY,EQ,INE009A01021\n"
    "Asian Paints Ltd.,Paints,ASIANPAINT,EQ,INE021A01026\n"
    "Housing Development Finance Corporation Ltd.,Finance,HDFC,EQ,INE001A01036\n"
    "J.B. Chemicals & Pharmaceuticals Ltd.,Pharma,JBCHEPHARM,EQ,INE572A01036\n"
)
NSE_MONTH = (
    "Date,Index Name,Symbol,Security Name,Industry,Close Price,Index MCap(Rs. Crores),Weightage(%)\n"
    "29-02-2024,NIFTY 500,RELIANCE,Reliance Industries Ltd.,Oil,2000,1,1\n"
    "29-02-2024,NIFTY 500,INFY,Infosys Ltd.,IT,1500,1,1\n"
    "29-02-2024,NIFTY 500,ASIANPAINT,Asian Paints Ltd.,Paints,3000,1,1\n"
    "29-02-2024,NIFTY 500,JBCHEPHARM,J.B. Chemicals & Pharmaceuticals Ltd.,Pharma,2500,1,1\n"
)
NSE_RELEASE = """%PDF-fake
PRESS RELEASE
Replacements in Indices
1) Nifty 500
The following company is being excluded:
Sr. No. Company Name Symbol
1 J.B. Chemicals & Pharmaceuticals Ltd. JBCHEPHARM
These changes shall become effective from March 15, 2024 (close of March 14, 2024).
About NSE Indices Limited:"""


NSE_FILES = {
    nse_client.CHANGE_FILE_URL: b"the change file (read by the test's own parser: it cannot write an .xls)",
    nse_client.LIST_URL: ("\n".join(NSE_LIST.splitlines()[:4]) + "\n").encode(),  # today's: the first three
    nse_client.SYMBOL_CHANGES_URL: b"NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n"
    b"X,OLDSYM,NEWSYM,01-JAN-2010\n",
    nse_client.NAME_CHANGES_URL: b"SYMBOL,OLD NAME,NEW NAME,EFFECTIVE DATE\nNEWSYM,Old X,New X,01-JAN-2010\n",
    nse_client.EQUITY_LIST_URL: b"SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,ISIN NUMBER\n"
    b"INFY,Infosys Limited,EQ,08-FEB-1995,INE009A01021\n",
    nse_client.PRESS_PAGE_URL: b"""<div class="pressItem" data-date="Mar 01, 2024"><p>Mar 01, 2024</p>
        <a href='/Press_Release/ind_prs01032024.pdf'>Replacements in Indices</a></div>""",
    nse_client.PRESS_URL.format(path="/Press_Release/ind_prs01032024.pdf"): NSE_RELEASE.encode(),
}


class FakeNse:
    """NSE's files and the Internet Archive's copy of its list, for :data:`NSE_CHANGES`."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def get(self, url: str, params: dict[str, Any] | None = None) -> bytes:
        self.asked.append(url)
        if url == nse_client.MONTHLY_URL.format(month="Feb2024"):
            body = io.BytesIO()
            with zipfile.ZipFile(body, "w") as z:
                z.writestr("cnx500_Feb2024.csv", NSE_MONTH)
            return body.getvalue()
        return NSE_FILES.get(url, b"")

    def archived(self, address: str) -> list[tuple[str, str]]:
        self.asked.append(f"archive: {address}")
        return [("20240115000000", address)] if address == nse_client.LIST_ADDRESSES[0] else []

    def archived_copy(self, timestamp: str, original: str) -> bytes:
        self.asked.append(f"copy: {timestamp} {original}")
        return NSE_LIST.encode()


def _nse_lists_the_nifty_500(scratch: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """NSE's files become the Nifty 500's memberships of the India fixture's listings, and the members LSEG's screen
    missed become India candidates, then members, once loaded; a rerun asks for no file it holds and writes nothing.
    """
    monkeypatch.setattr(ln, "MONTHS", ("2024-02", "2024-02"))
    monkeypatch.setattr(nse_norm, "change_file", lambda content: NSE_CHANGES)  # an .xls the test cannot write
    monkeypatch.setattr(nse_norm, "press_text", lambda content: content.decode().split("\n", 1)[1])
    nse = FakeNse()
    first = ln.NseLoad(scratch, cast(Any, nse)).run().as_dict()
    assert first["landed"] == {
        "change_file": 1,
        "current_list": 1,
        "symbol_changes": 1,
        "name_changes": 1,
        "equity_list": 1,
        "press_page": 1,
        "monthly_list": 1,
        "press_release": 1,
        "archived_list": 1,
    }, first
    assert first["list_differences"] == 1  # Asian Paints, on the list's date: no look-ahead
    held = """SELECT r.value, m.start_date, m.end_date FROM equity.index_membership m
        JOIN equity.index_definition d ON d.index_id = m.index_id JOIN core.vendor v ON v.vendor_id = m.vendor_id
        JOIN core.identifier r ON r.entity_id = m.listing_id AND r.entity_type = 'listing' AND r.id_type = 'RIC'
        AND CHARINDEX('^A24', r.value) = 0 WHERE d.code = 'NIFTY500' AND v.vendor_code = 'nse' ORDER BY r.value"""
    nifty = rows_of(scratch, held)
    assert nifty == [
        ("ASPN.NS", dt.date(2024, 1, 15), None),  # the line trading on the list's day: the new ISIN's
        ("HDFC.NS^B24", dt.date(2023, 6, 1), dt.date(2024, 2, 12)),  # NSE's date (its last trade was the 9th)
        ("INFY.NS", dt.date(2023, 6, 1), None),
        ("RELI.NS", dt.date(2023, 6, 1), None),
    ], nifty
    assert first["member_rics"] == 1  # JB Chemicals, by the ISIN NSE's list pairs with its symbol

    # the India load takes the member as a candidate whatever its company value; the next replay holds it
    again = load_lseg(scratch, start=START, end=END, client=cast(LsegClient, FakeIndia()), market="IN")
    assert again["complete"] and again["universe"]["candidates"] == 6, again
    unread = """SELECT b.dataset FROM ingest.batch b JOIN core.vendor v ON v.vendor_id = b.vendor_id
        WHERE v.vendor_code = 'nse' AND b.status = 'landed'"""
    assert rows_of(scratch, unread) == []  # every file read, the members named read by the India load (audit lineage)
    repeat = FakeNse()
    later = ln.NseLoad(scratch, cast(Any, repeat)).run().as_dict()
    assert later["landed"] == {} and later["member_rics"] == 0
    assert not any("copy:" in a or "Press_Release" in a or "indices_data" in a for a in repeat.asked)  # fetched once
    assert ("JBCH.NS^G26", dt.date(2023, 6, 1), dt.date(2024, 3, 15)) in rows_of(scratch, held)
    tiers = rows_of(
        scratch,
        "SELECT d.code, COUNT(DISTINCT m.listing_id) FROM equity.index_membership m JOIN equity.index_definition d "
        "ON d.index_id = m.index_id JOIN core.vendor v ON v.vendor_id = m.vendor_id "
        "WHERE v.vendor_code = 'repository' AND d.code LIKE 'N500%' GROUP BY d.code",
    )
    assert tiers == [("N500LARGE", 5)], tiers  # five companies (Asian Paints on two lines): all among the 100 largest
    third = ln.NseLoad(scratch, cast(Any, FakeNse())).members().as_dict()
    assert third["memberships_written"] == 0 and third["memberships_deleted"] == 0 and third["tier_written"] == 0
