"""NSE's rows -> the Nifty 500's membership spells of our listings. Pure functions.

1. **Resolve** (:class:`Resolver`): every row names a company by what NSE wrote that day - an ISIN, a symbol, a
   name - and each is resolved to one of our companies (``issuer:<id>``), by:

   * its ISIN, among our listings' ISINs (their history included);
   * its symbol: a demerger's dummy first becomes the symbol its company listed under; then the symbol's ISIN as NSE's
     own lists paired them, our listings' NSE ticker, and the same for each symbol the company had before or after
     (NSE's symbol-change file);
   * its name: first a name a company had on the row's date (NSE's name-change file: "Bajaj Auto Ltd" was Bajaj
     Holdings' until 2008, before the demerged Bajaj Auto took it), then the symbols NSE's files pair it with (their
     lists, press releases and name-change file), the one paired nearest the row's date first ("Tube Investments of
     India" was TUBEINVEST's to 2017, TIINDIA's after), else our listing whose name reads the same - when only one
     company's does;
   * else a correction kept in this repository, by name or symbol.

   A row none of these resolve keeps NSE's own key (``symbol:<S>``, ``name:<key>``; a name NSE paired with a symbol
   takes the symbol's, so a company has one key in every file): its company is one we do not hold (Tata Motors' DVR
   line, REITs) or a name to correct. Such keys still count in the replay, so the index's size is
   checked whole, but have no listing to write.
2. **Replay** (:func:`replay`): the change file's and press releases' events in date order, from the first. At each
   complete list (a month's, a snapshot's) the replay is made to agree with it: a member the list has and the replay
   lacks joins on the list's date, one the replay has and the list lacks leaves on it - so a missed or misread event
   is never carried past the next list, and is dated no earlier than a list shows it (no look-ahead). An event within
   ``tolerance`` days of a list, either side, explains a difference (a list published a day early or late).
3. **Lines** (:func:`listing_spells`): a company's spell is held by its NSE share line trading at the time - a line
   that ends at a face-value split (a new ISIN and RIC) hands the spell to the next one on its first day.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from equity_research.ingest.vendors.nse.normalize import FORMER, name_key

TOLERANCE_DAYS = 5
#: an Indian company's ordinary shares: INE, the company, 01 (equity), the issue, the check digit
ORDINARY_ISIN = re.compile(r"^INE[0-9A-Z]{4}01[0-9A-Z]{2}[0-9]$")


def symbol_successors(changes: pd.DataFrame) -> dict[str, list[str]]:
    """``{symbol: every symbol the same company had before or after}`` from NSE's symbol-change file."""
    linked: dict[str, set[str]] = defaultdict(set)
    for old, new in zip(changes["old_symbol"], changes["new_symbol"], strict=True):
        linked[old].add(new)
        linked[new].add(old)
    out: dict[str, list[str]] = {}
    for start in linked:
        seen, todo = {start}, [start]
        while todo:
            for nxt in linked[todo.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        out[start] = sorted(seen - {start})
    return out


def former_namesakes(changes: pd.DataFrame) -> pd.Series:
    """The change file's names, each former company's made its own where its namesake was a member at the same time.

    A name noted "-Old" is mostly the one a company bore before it changed ("Sundaram Clayton Ltd.- OLD", 1998-2008, is
    today's TVS Holdings): the same company as the name's other rows, read by date. But where the plain name is a
    member while the noted one is ("IDBI Bank Ltd." from 1998, "IDBI Bank Ltd.-OLD" 2000-2005 - the bank IDBI took
    over), two members cannot be one company: the noted one becomes "<name> former", a key of its own.
    """
    names = changes["name"].astype(str)
    keys = names.map(name_key)
    former = names.str.contains(FORMER)

    def spans(rows: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        out, start = [], None
        for when, change in zip(rows["effective_date"], rows["change"], strict=True):
            if change == "in" and start is None:
                start = pd.Timestamp(when)
            elif change == "out" and start is not None:
                out.append((start, pd.Timestamp(when)))
                start = None
        return out + ([(start, pd.Timestamp.max)] if start is not None else [])

    out = names.copy()
    ordered = changes.assign(_k=keys, _f=former).sort_values("effective_date", kind="stable")
    for key in set(keys[former]):
        plain = spans(ordered[(ordered["_k"] == key) & ~ordered["_f"]])
        noted = spans(ordered[(ordered["_k"] == key) & ordered["_f"]])
        if any(a < d and c < b for a, b in plain for c, d in noted):
            rows = former & (keys == key)
            out[rows] = names[rows].str.replace(FORMER, "", regex=True) + " former"
    return out


def _days_from(span: tuple[pd.Timestamp, pd.Timestamp] | None, when: pd.Timestamp) -> float:
    """How many days ``when`` lies outside ``span`` (0 inside it; an undated pairing last)."""
    if span is None:
        return float("inf")
    lo, hi = span
    return 0.0 if lo <= when <= hi else float(min(abs((when - lo).days), abs((when - hi).days)))


def _vote(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``{key: the value it was paired with most}``."""
    return {k: v[0] for k, v in _ranked(pairs).items()}


def _ranked(pairs: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """``{key: every value it was paired with, the most often first}``."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for k, v in pairs:
        if k and v:
            counts[k][v] += 1
    return {k: [v for v, _ in c.most_common()] for k, c in counts.items()}


@dataclass
class Resolver:
    """Resolves NSE's ISINs, symbols and names to our companies (``issuer:<id>``); see the module docstring.

    ``ids``: our NSE listings' ``[listing_id, id_type, value]`` (ISIN, TICKER); ``issuers``: ``listing_id ->
    issuer_id``; ``listing_names``: ``listing_id -> name``; ``pairs``: NSE's own ``[symbol, name, isin]`` rows (any
    file, any date), with the ``as_of`` they were made where a file dates them; ``symbol_links``:
    :func:`symbol_successors`; ``dummies``: ``{dummy symbol: listed symbol}``; ``corrections``: ``[kind (symbol /
    name), value, ric]`` with ``rics``: ``ric -> listing_id``; ``renamed``: NSE's name changes ``[symbol, old_name,
    effective_date]`` (a company's old name, until the date).
    """

    ids: pd.DataFrame
    issuers: Mapping[int, int]
    listing_names: Mapping[int, str]
    pairs: pd.DataFrame
    symbol_links: Mapping[str, list[str]] = field(default_factory=dict)
    dummies: Mapping[str, str] = field(default_factory=dict)
    corrections: pd.DataFrame | None = None
    rics: Mapping[str, int] = field(default_factory=dict)
    renamed: pd.DataFrame | None = None
    _isin: dict[str, int] = field(init=False, default_factory=dict)
    _ticker: dict[str, int] = field(init=False, default_factory=dict)
    _symbol_isin: dict[str, list[str]] = field(init=False, default_factory=dict)
    _name_symbol: dict[str, list[str]] = field(init=False, default_factory=dict)
    _name_issuer: dict[str, int] = field(init=False, default_factory=dict)
    _was: dict[str, list[tuple[pd.Timestamp, str]]] = field(init=False, default_factory=dict)
    _name_spans: dict[str, dict[str, tuple[pd.Timestamp, pd.Timestamp]]] = field(init=False, default_factory=dict)
    _fixed: dict[tuple[str, str], int] = field(init=False, default_factory=dict)
    how: Counter[str] = field(init=False, default_factory=Counter)

    def __post_init__(self) -> None:
        issuer = {int(k): int(v) for k, v in self.issuers.items() if pd.notna(v)}
        for id_type, target in (("ISIN", self._isin), ("TICKER", self._ticker)):
            rows = self.ids[self.ids["id_type"] == id_type]
            votes = _vote(
                (str(v), str(issuer.get(int(i), ""))) for i, v in zip(rows["listing_id"], rows["value"], strict=True)
            )
            target.update({k: int(v) for k, v in votes.items() if v})
        p = self.pairs
        self._symbol_isin = _ranked(zip(p["symbol"].fillna(""), p["isin"].fillna(""), strict=True))
        self._name_symbol = _ranked(zip(p["name"].map(name_key), p["symbol"].fillna(""), strict=True))
        if "as_of" in p.columns:
            dated = p.dropna(subset=["as_of", "symbol"])
            dated = dated.assign(key=dated["name"].map(name_key), as_of=pd.to_datetime(dated["as_of"]))
            for (key, symbol), g in dated.groupby(["key", "symbol"])["as_of"]:
                self._name_spans.setdefault(str(key), {})[str(symbol)] = (g.min(), g.max())
        by_name: dict[str, set[int]] = defaultdict(set)
        for listing_id, name in self.listing_names.items():
            if int(listing_id) in issuer:
                by_name[name_key(name)].add(issuer[int(listing_id)])
        self._name_issuer = {k: next(iter(v)) for k, v in by_name.items() if k and len(v) == 1}
        if self.renamed is not None:
            was: dict[str, list[tuple[pd.Timestamp, str]]] = defaultdict(list)
            for symbol, old, until in zip(
                self.renamed["symbol"], self.renamed["old_name"], self.renamed["effective_date"], strict=True
            ):
                if isinstance(old, str) and pd.notna(until):
                    was[name_key(old)].append((pd.Timestamp(until), str(symbol)))
            self._was = {k: sorted(v) for k, v in was.items()}
        if self.corrections is not None:
            for kind, value, ric in zip(
                self.corrections["kind"], self.corrections["value"], self.corrections["ric"], strict=True
            ):
                listing = self.rics.get(str(ric))
                if listing is not None and int(listing) in issuer:
                    key = name_key(value) if kind == "name" else str(value)
                    self._fixed[(str(kind), key)] = issuer[int(listing)]

    def by_isin(self, isin: object) -> int | None:
        """The company of our listing that had ``isin``."""
        return self._isin.get(str(isin)) if isinstance(isin, str) and isin else None

    def by_symbol(self, symbol: object) -> int | None:
        """The company an NSE symbol names: by the ISINs NSE paired it with, else our ticker (and its other symbols)."""
        if not isinstance(symbol, str) or not symbol:
            return None
        symbol = self.dummies.get(symbol, symbol)
        for s in (symbol, *self.symbol_links.get(symbol, [])):
            for isin in self._symbol_isin.get(s, []):
                found = self.by_isin(isin)
                if found is not None:
                    return found
            if s in self._ticker:
                return self._ticker[s]
        return None

    def by_name(self, name: object, when: object = None) -> int | None:
        """The company an NSE name names on ``when``.

        The company that had the name then (NSE's name changes), else by the symbols NSE paired it with, else the one
        listing name that matches.
        """
        key = name_key(name)
        if not key:
            return None
        symbols = self._name_symbol.get(key, [])
        on = None if when is None else pd.Timestamp(str(when))
        if on is not None and not pd.isna(on):
            for until, symbol in self._was.get(key, []):
                if on < until:
                    found = self.by_symbol(symbol)
                    if found is not None:
                        return found
            spans = self._name_spans.get(key, {})
            symbols = sorted(symbols, key=lambda s: _days_from(spans.get(s), on))  # stable: ties keep the count order
        for symbol in symbols:
            found = self.by_symbol(symbol)
            if found is not None:
                return found
        return self._name_issuer.get(key)

    def entity(self, symbol: object = None, name: object = None, isin: object = None, when: object = None) -> str:
        """``issuer:<id>`` of the company a row dated ``when`` names, else NSE's own key (:meth:`own_key`)."""
        symbol = self.dummies.get(symbol, symbol) if isinstance(symbol, str) else symbol
        # a symbol NSE pairs only with another kind of share (IN9..., a DVR or partly paid line) is never its company's
        # ordinary line, whose name the row may still carry (the monthly lists name the DVR line "Tata Motors Ltd")
        isins = self._symbol_isin.get(symbol, []) if isinstance(symbol, str) else []
        other_line = bool(isins) and not any(ORDINARY_ISIN.match(i) for i in isins)
        tries: tuple[tuple[str, Callable[[], int | None]], ...] = (
            ("isin", lambda: self.by_isin(isin)),
            ("symbol", lambda: self.by_symbol(symbol)),
            ("name", lambda: None if other_line else self.by_name(name, when)),
            ("corrected symbol", lambda: self._corrected_symbol(symbol, name)),
            ("corrected name", lambda: None if other_line else self._fixed.get(("name", name_key(name)))),
        )
        for how, found in tries:
            issuer = found()
            if issuer is not None:
                self.how[how] += 1
                return f"issuer:{issuer}"
        self.how["unresolved"] += 1
        return self.own_key(symbol, name)

    def _corrected_symbol(self, symbol: object, name: object) -> int | None:
        """The company a symbol correction names: for the row's symbol, else each symbol NSE paired its name with."""
        given = [symbol] if isinstance(symbol, str) and symbol else self._name_symbol.get(name_key(name), [])
        for s in given:
            for linked in (s, *self.symbol_links.get(s, [])):
                found = self._fixed.get(("symbol", linked))
                if found is not None:
                    return found
        return None

    def own_key(self, symbol: object = None, name: object = None) -> str:
        """NSE's own key for a company we do not hold: one key per company, however a row names it.

        A name NSE paired with a symbol takes that symbol, and a symbol stands for its whole chain of symbol changes
        (the first of them in order): the change file names a company where the lists give its symbol, and a key
        that changed with the file would make each list "differ" from the replay and split one member in two.
        """
        if not (isinstance(symbol, str) and symbol):
            ranked = self._name_symbol.get(name_key(name), [])
            symbol = ranked[0] if ranked else None
        if isinstance(symbol, str) and symbol:
            return f"symbol:{min((symbol, *self.symbol_links.get(symbol, [])))}"
        return f"name:{name_key(name)}"


def replay(
    events: pd.DataFrame, anchors: pd.DataFrame, tolerance: int = TOLERANCE_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(spells, fixes)``: the events replayed and made to agree with every complete list.

    ``events``: ``[effective_date, change (in / out / cancel), entity]`` - a change takes effect on its date (NSE's
    "effective from", the close of the day before); ``cancel`` withdraws the entity's other events of that date (a
    revoked inclusion). ``anchors``: ``[as_of, entity]``, every member of a list on its date. ``spells``: ``[entity,
    start_date, end_date]`` (``end_date`` exclusive, NaT still a member). ``fixes``: ``[as_of, entity, change]``,
    each difference a list made (``in``: it had a member the replay lacked; ``out``: the reverse).
    """
    ev = events.assign(effective_date=pd.to_datetime(events["effective_date"])).dropna(subset=["effective_date"])
    cancelled = ev[ev["change"] == "cancel"][["effective_date", "entity"]].drop_duplicates()
    ev = ev[ev["change"] != "cancel"].merge(cancelled.assign(_x=1), on=["effective_date", "entity"], how="left")
    ev = ev[ev["_x"].isna()].drop(columns="_x")
    # within a day, exclusions first: an entity out and back in on one date stays a member
    ev = ev.assign(_o=ev["change"].map({"out": 0, "in": 1})).sort_values(["effective_date", "_o"], kind="stable")
    lists = {
        pd.Timestamp(str(d)): set(g["entity"])
        for d, g in anchors.assign(as_of=pd.to_datetime(anchors["as_of"])).groupby("as_of")
    }
    by_entity_dates: dict[str, list[pd.Timestamp]] = defaultdict(list)
    for d, e in zip(ev["effective_date"], ev["entity"], strict=True):
        by_entity_dates[str(e)].append(pd.Timestamp(d))
    window = pd.Timedelta(days=tolerance)

    def near(entity: str, when: pd.Timestamp) -> bool:
        return any(abs(d - when) <= window for d in by_entity_dates.get(entity, []))

    open_since: dict[str, pd.Timestamp] = {}
    spells: list[tuple[str, pd.Timestamp, pd.Timestamp | None]] = []
    fixes: list[tuple[pd.Timestamp, str, str]] = []

    def join(entity: str, when: pd.Timestamp) -> None:
        if entity not in open_since:
            open_since[entity] = when

    def leave(entity: str, when: pd.Timestamp) -> None:
        start = open_since.pop(entity, None)
        if start is not None and when > start:
            spells.append((entity, start, when))

    steps = sorted({*ev["effective_date"].map(pd.Timestamp), *lists})
    grouped = {pd.Timestamp(str(d)): g for d, g in ev.groupby("effective_date", sort=False)}
    for when in steps:
        if when in grouped:
            for change, entity in zip(grouped[when]["change"], grouped[when]["entity"], strict=True):
                (join if change == "in" else leave)(str(entity), when)
        if when in lists:
            members = lists[when]
            for entity in sorted(members - set(open_since)):
                if not near(entity, when):
                    fixes.append((when, entity, "in"))
                    join(entity, when)
            for entity in sorted(set(open_since) - members):
                if not near(entity, when):
                    fixes.append((when, entity, "out"))
                    leave(entity, when)
    spells.extend((e, s, None) for e, s in open_since.items())
    out = _joined(pd.DataFrame(spells, columns=["entity", "start_date", "end_date"]))
    return (
        out.sort_values(["entity", "start_date"]).reset_index(drop=True),
        pd.DataFrame(fixes, columns=["as_of", "entity", "change"]),
    )


def _joined(spells: pd.DataFrame) -> pd.DataFrame:
    """``spells`` with an entity's spells that touch (one ends the day the next starts) made one."""
    s = spells.assign(end_date=pd.to_datetime(spells["end_date"])).sort_values(["entity", "start_date"])
    rows: list[list[Any]] = []
    for entity, start, end in zip(s["entity"], s["start_date"], s["end_date"], strict=True):
        if rows and rows[-1][0] == entity and pd.notna(rows[-1][2]) and rows[-1][2] >= start:
            rows[-1][2] = end if pd.isna(end) else max(rows[-1][2], end)
        else:
            rows.append([entity, start, end])
    out = pd.DataFrame(rows, columns=["entity", "start_date", "end_date"])
    out["end_date"] = pd.to_datetime(out["end_date"])
    return out


def members_on(spells: pd.DataFrame, when: pd.Timestamp) -> set[str]:
    """The entities a replay's spells hold on ``when``."""
    s = spells
    held = (s["start_date"] <= when) & (s["end_date"].isna() | (s["end_date"] > when))
    return set(s.loc[held, "entity"])


def listing_spells(spells: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """``[listing_id, start_date, end_date, entity]``: each company's spells held by its share line of the time.

    ``lines``: our NSE listings ``[listing_id, issuer_id, first_trade, last_trade]`` (``last_trade`` may be left out:
    each line is then taken to stop when the next starts). A company with one line has its spells on it; with several,
    the line holding a spell keeps it while it trades, and on a day it does not, the spell passes to the line trading
    that day that began first - so a face-value split hands it to the new line on its first trade, while a second
    line trading beside the first (a company LSEG filed under its later buyer: IDBI Bank's shares of 1999-2005 beside
    IDBI's own) neither takes it nor ends it. A day no line trades (a gap, or before the first line) keeps the line
    that began last by then, the first line before any. A spell of a key no listing resolves to (``symbol:``,
    ``name:``) is left out.
    """
    cols = ["listing_id", "start_date", "end_date", "entity"]
    lasts = lines["last_trade"] if "last_trade" in lines else pd.Series(pd.NaT, index=lines.index)
    by_issuer: dict[int, list[tuple[pd.Timestamp, pd.Timestamp | None, int]]] = defaultdict(list)
    for listing_id, issuer, first, last in zip(
        lines["listing_id"], lines["issuer_id"], lines["first_trade"], lasts, strict=True
    ):
        if pd.notna(issuer) and pd.notna(first):
            stops = None if pd.isna(last) else pd.Timestamp(last)
            by_issuer[int(issuer)].append((pd.Timestamp(first), stops, int(listing_id)))
    rows: list[tuple[int, pd.Timestamp, pd.Timestamp | None, str]] = []
    for entity, start, end in zip(spells["entity"], spells["start_date"], spells["end_date"], strict=True):
        if not str(entity).startswith("issuer:"):
            continue
        own = _trading_lives(by_issuer.get(int(str(entity).split(":", 1)[1]), []))
        if not own:
            continue
        lo, stop = pd.Timestamp(start), None if pd.isna(end) else pd.Timestamp(end)
        # the days the holder can change: a line's first trade, the day after its last
        turns = sorted({t for first, last, _ in own for t in (first, last + pd.Timedelta(days=1)) if t > lo})
        holder = _holder(own, lo, None)
        for day in turns:
            if stop is not None and day >= stop:
                break
            nxt = _holder(own, day, holder)
            if nxt != holder:
                rows.append((holder, lo, day, str(entity)))
                holder, lo = nxt, day
        rows.append((holder, lo, stop, str(entity)))
    out = pd.DataFrame(rows, columns=cols)
    out["end_date"] = pd.to_datetime(out["end_date"])
    return out.sort_values(["listing_id", "start_date"]).reset_index(drop=True)


def _trading_lives(
    lines: list[tuple[pd.Timestamp, pd.Timestamp | None, int]],
) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """``[(first, last, listing_id)]`` by first trade; a line without a last trade stops the day before the next starts.

    The last line without one trades on (``Timestamp.max`` less a day, so the day after it is still a date).
    """
    ordered = sorted(lines, key=lambda line: (line[0], line[2]))
    out = []
    for k, (first, last, listing_id) in enumerate(ordered):
        later = [f for f, _, _ in ordered[k + 1 :] if f > first]
        open_end = later[0] - pd.Timedelta(days=1) if later else pd.Timestamp.max - pd.Timedelta(days=1)
        out.append((first, open_end if last is None else last, listing_id))
    return out


def _holder(lives: list[tuple[pd.Timestamp, pd.Timestamp, int]], day: pd.Timestamp, current: int | None) -> int:
    """The line holding a company's spell on ``day``: ``current`` while it trades, else the first-begun line trading."""
    trading = [listing_id for first, last, listing_id in lives if first <= day <= last]
    if current in trading:
        return current
    if trading:
        return trading[0]
    if current is not None:
        return current
    begun = [listing_id for first, _, listing_id in lives if first <= day]
    return begun[-1] if begun else lives[0][2]
