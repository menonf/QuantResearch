"""What the vendors' probes share: small questions with known answers, each noted, none stopping the rest.

    rows = []
    check(rows, "AAPL 2020 split read as 4-for-1", split)            # split() -> (ok, detail)
    table = pd.DataFrame(ask_lseg([("prices", lambda: ...), ...]))   # each try answers a table

A probe runs before a long load: a field the vendor renamed shows in a minute, not hours into the load. It stores
nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import pandas as pd

from equity_research.ingest.vendors.refinitiv.client import RunawayRequestError, ThrottledError


def check(rows: list[dict[str, Any]], name: str, run: Callable[..., Any]) -> None:
    """Add ``{check, ok, detail}`` to ``rows``: what ``run()`` answered (``(ok, detail)``), or the error it raised."""
    try:
        ok, detail = run()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    rows.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})


def ask_lseg(tries: Iterable[tuple[str, Callable[[], pd.DataFrame]]]) -> list[dict[str, Any]]:
    """``{dataset, ok, rows, detail}`` for each try: ok when rows came back; an error is its detail.

    Once LSEG stops answering (its daily limit, or a request it keeps repeating) the rest are marked not tried.
    """
    out: list[dict[str, Any]] = []
    stopped = False
    for dataset, run in tries:
        rows, detail = 0, "not tried: LSEG stopped answering"
        if not stopped:
            try:
                rows = len(run())
                detail = "" if rows else "no rows - check the fields"
            except (ThrottledError, RunawayRequestError) as exc:
                stopped, detail = True, str(exc)[:200]
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"[:300]
        out.append({"dataset": dataset, "ok": rows > 0, "rows": rows, "detail": detail})
    return out
