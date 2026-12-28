"""HTTP access to NSE's published files, and to the copies of its list the Internet Archive kept.

NSE's servers refuse a client that does not look like a browser, so requests carry a generic browser User-Agent (no
contact or account: the files are public). Requests are spaced at least ``1 / max_per_second`` apart; 429 / 5xx and
dropped connections wait and retry. Nothing here parses: :mod:`.normalize` does.
"""

from __future__ import annotations

import json
import logging
import time

import requests

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
#: every Nifty index's inclusions and exclusions, 1998-08 to 2020-09, a sheet an index
CHANGE_FILE_URL = "https://archives.nseindia.com/content/indices/IndexInclExcl.xls"
#: a month's constituent lists of every index, ``Apr2013`` to ``Mar2022`` (later zips have no Nifty 500)
MONTHLY_URL = "https://www.niftyindices.com/Indices_-_Market_Capitalisation_and_Weightage/indices_data{month}.zip"
PRESS_PAGE_URL = "https://www.niftyindices.com/press-release"
PRESS_URL = "https://www.niftyindices.com{path}"
#: today's list (name, industry, symbol, series, ISIN)
LIST_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
#: where NSE has published that list over the years: the Internet Archive kept copies of each
LIST_ADDRESSES = (
    "nseindia.com/content/indices/ind_cnx500list.csv",
    "nseindia.com/content/indices/ind_nifty500list.csv",
    "archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "niftyindices.com/IndexConstituent/ind_nifty500list.csv",
)
ARCHIVE_INDEX_URL = "https://web.archive.org/cdx/search/cdx"
ARCHIVE_COPY_URL = "https://web.archive.org/web/{timestamp}id_/{original}"
SYMBOL_CHANGES_URL = "https://archives.nseindia.com/content/equities/symbolchange.csv"
NAME_CHANGES_URL = "https://archives.nseindia.com/content/equities/namechange.csv"
EQUITY_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


class NseClient:
    """Paced GET for NSE's and the Internet Archive's files."""

    def __init__(self, *, max_per_second: float = 1.0, max_retries: int = 4, timeout: float = 90.0) -> None:
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
        self._min_interval = 1.0 / max_per_second
        self._max_retries = max_retries
        self._timeout = timeout
        self._last = 0.0

    def get(self, url: str, params: dict[str, str] | None = None) -> bytes:
        """The body of ``url``; 429 / 5xx and connection errors wait and retry, other errors raise."""
        error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self._session.get(url, params=params, timeout=self._timeout)
            except requests.RequestException as e:
                error = e
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code != 429 and r.status_code < 500:
                    r.raise_for_status()
                error = requests.HTTPError(f"{r.status_code} for {url}")
            log.info("NSE GET %s failed (%s), attempt %d", url, error, attempt)
            time.sleep(5 * attempt)
        raise RuntimeError(f"{url}: {error}")

    def archived(self, address: str) -> list[tuple[str, str]]:
        """``[(timestamp, original URL)]`` of each distinct copy of ``address`` the Internet Archive holds."""
        query = {
            "url": address,
            "output": "json",
            "fl": "timestamp,original,statuscode,digest",
            "filter": "statuscode:200",
            "collapse": "digest",
        }
        body = self.get(ARCHIVE_INDEX_URL, query)
        rows = json.loads(body or b"[]")
        return [(str(r[0]), str(r[1])) for r in rows[1:]]

    def archived_copy(self, timestamp: str, original: str) -> bytes:
        """The Internet Archive's copy of ``original`` at ``timestamp``, as served then (no archive banner)."""
        return self.get(ARCHIVE_COPY_URL.format(timestamp=timestamp, original=original))
