"""NSE's files -> rows. Pure functions: bytes or text in, frames out.

Every frame names a company the way NSE did on that day - a ``symbol`` where the file has one, its ``name``, an
``isin`` where the file has one - and never one of our ids: :mod:`.history` resolves them.

* :func:`change_file` - ``IndexInclExcl.xls``: the Nifty 500's inclusions and exclusions by name, 1998-2020. Its dates
  are text ``DD-MM-YYYY`` to 2015 and Excel dates after (both day-first: no day above 12 is ever a month).
* :func:`monthly_list` / :func:`monthly_zip` - a month's constituent list (CSV in April 2013, PDF after; a PDF's text
  read by :func:`list_text`), and the one inside a month's zip.
* :func:`press_listing` - the press release page: each release's date, path and title.
* :func:`press_changes` - one release's Nifty 500 changes: the inclusions and exclusions of each "N) Nifty 500"
  section, the exclusions of a release that lists the indices a company leaves (a demerged company, once listed), and
  a demerger's dummy, included at zero price on the parent's ex-date. A release can hold parts with their own dates;
  each section takes the date its part says the changes take effect from.
* :func:`press_dummies` - a release's ``{dummy symbol: listed symbol}``: the spun-off company a dummy became.
* :func:`constituent_list` - the list CSV (name, industry, symbol, series, ISIN), from 2006 on.
* :func:`symbol_changes`, :func:`name_changes`, :func:`equity_list` - NSE's files of every symbol change and name
  change, and of the shares listed today.
* :func:`name_key` - a company name reduced to compare spellings ("Ltd." / "Limited", "&" / "and", punctuation).
"""

from __future__ import annotations

import io
import re
import zipfile

import pandas as pd
import xlrd
from pypdf import PdfReader

#: the change file's sheet of the index we follow
CHANGES_SHEET = "Nifty 500"
#: the index heading of a press release's section, as NSE writes it (any case): the Nifty 500 only, not its variants
INDEX_HEADING = re.compile(r"^\s*(?:\d+|[a-z])\s*\)\s*nifty\s*500\s*:?\s*$", re.I)
_HEADING = re.compile(r"^\s*(?:\d+|[a-z]{1,2})\s*\)\s*\S")
_PART = re.compile(r"^\s*[A-Z]\.\s+\S")
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = rf"(?:{_MONTHS})\s+\d{{1,2}},?\s+\d{{4}}"
_EFFECTIVE = re.compile(rf"(?:effective|with\s+effect|w\.e\.f\.?)\s+(?:from\s+)?({_DATE})", re.I)
_BECOME = re.compile(rf"become\s+effective\s+(?:from\s+)?({_DATE})", re.I)
#: an NSE symbol: capitals and digits, never digits alone (a table row's number)
_SYMBOL = r"(?=[A-Z0-9&\-]*[A-Z])[A-Z0-9][A-Z0-9&\-]*"
_ROW = re.compile(rf"^\s*\d+\s+(?P<name>.+?)\s+(?P<symbol>{_SYMBOL})\s*$")
_INDEX_ROW = re.compile(r"^\s*\d+\s+(?P<index>.+?)\s*$")
_EXCLUDED = re.compile(r"being\s+excluded", re.I)
_INCLUDED = re.compile(r"being\s+included", re.I)
_LIST_ROW = re.compile(
    rf"^(?P<symbol>{_SYMBOL})\s+(?P<rest>.+?)\s+(?P<close>[\d,]+(?:\.\d+)?)\s+(?:[\d,]+(?:\.\d+)?\s+)?(?P<weight>[\d.]+)$"
)
_NAME_END = re.compile(r"^(?P<name>.*?\b(?:Ltd\.?|Limited|Ltd))(?:\s|$)", re.I)
_LIST_DATE = re.compile(rf"^\s*({_DATE})\s*$", re.I)
_EXCLUDE_SENTENCE = re.compile(
    r"(?:decided\s+to\s+exclude\s+(?P<what>.+?)\s+from\s+(?:various|the|all|following)"
    rf"|\(Symbol:\s*(?P<symbol>{_SYMBOL})\)\s+shall\s+be\s+excluded\s+from)",
    re.I | re.S,
)
_TABLE = re.compile(r"^\s*sr\.?\s*no\.?\s+index\s+name\s*$", re.I)
_REMARKS = re.compile(r"index\s+name\s+security\s+name\s+symbol\s+remarks", re.I)
_REMARK = re.compile(rf"(?P<symbol>{_SYMBOL})\s+(?P<remark>(?:Inclusion|Exclusion)(?:\s+revoked)?)\b")
_PAREN_SYMBOL = re.compile(rf"\((?P<symbol>{_SYMBOL})\)")
_BARE_SYMBOL = re.compile(rf"^(?P<symbol>{_SYMBOL})$")
#: a demerger's dummies: "demerged entity X (with a dummy Symbol 'DUMMYX') shall be included", one or several
_INCLUDE_DUMMY = re.compile(
    r"demerged\s+entit(?:y|ies)\s+(?P<name>.*?)\(?\s*with\s+(?:a\s+)?dummy\s+symbols?\s+"
    r"(?P<dummies>.*?)\s+shall\s+be\s+included",
    re.I | re.S,
)


#: the change file's note on a company's line that left: "Larsen & Toubro Ltd.-Sus", "Wockhardt Ltd. (Old)"
_NOTE = re.compile(
    r"\s*(?:-\s*(?:sus|suspended|old|delisted|merged?|erstwhile|arrangement)\.?"
    r"|\(\s*(?:sus|suspended|old|delisted|merged?|erstwhile|arrangement)\s*\))\s*$",
    re.I,
)
#: the notes on the name a company bore before it changed ("Sundaram Clayton Ltd.- OLD", today's TVS Holdings) - or on
#: a former company of a name another member bears at the same time ("IDBI Bank Ltd.-OLD", the bank IDBI took over)
FORMER = re.compile(r"\s*(?:-\s*(?:old|erstwhile|arrangement)\.?|\(\s*(?:old|erstwhile|arrangement)\s*\))\s*$", re.I)


class NseFormatError(ValueError):
    """A file not in the shape this module reads."""


def name_key(name: object) -> str:
    """A company name reduced to compare spellings: ``"Larsen & Toubro Limited"`` -> ``"larsen and toubro"``.

    Lower case, "&" as "and", punctuation and the words a name may carry or not (Ltd., Limited, The, Co., "(India)")
    gone, and spaces collapsed; the change file's notes on a line that left (" - Sus", "-Old", " - Delisted",
    "-Merged") too. What remains still tells companies apart: "Tata Motors" and "Tata Motors DVR" stay different.
    """
    if not isinstance(name, str):
        return ""
    s = _NOTE.sub("", name).lower().replace("&", " and ")
    # "(India)" may be written or not; other words in brackets tell companies apart ("United Breweries (Holdings)")
    s = re.sub(r"\(\s*(?:india|i)\s*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    words = [w for w in s.split() if w not in {"ltd", "limited", "the", "co", "company", "pvt", "private"}]
    return " ".join(words)


def _day_first(value: object, datemode: int) -> pd.Timestamp:
    """A change file date: Excel's own (from 2015) or text ``DD-MM-YYYY`` / ``DD/MM/YYYY``."""
    if isinstance(value, float):
        return pd.Timestamp(xlrd.xldate_as_datetime(value, datemode)).normalize()
    text = str(value).strip()
    parsed = pd.to_datetime(text, format="%d-%m-%Y", errors="coerce")
    if pd.isna(parsed):
        parsed = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    if pd.isna(parsed):
        raise NseFormatError(f"change file: a date {text!r} neither DD-MM-YYYY nor DD/MM/YYYY")
    return pd.Timestamp(parsed)


def change_file(content: bytes, sheet: str = CHANGES_SHEET) -> pd.DataFrame:
    """``[effective_date, change, name]`` of the change file's ``sheet``: ``change`` is ``in`` or ``out``.

    The sheet's own columns are Index Name, Event Date, Scrip Name, Description ("Inclusion into Index" / "Exclusion
    from Index"); any other description stops the read rather than being guessed at.
    """
    book = xlrd.open_workbook(file_contents=content)
    names = {n.strip().lower(): n for n in book.sheet_names()}
    if sheet.lower() not in names:
        raise NseFormatError(f"change file: no sheet {sheet!r} (sheets: {book.sheet_names()})")
    s = book.sheet_by_name(names[sheet.lower()])
    header = [str(v).strip().lower() for v in s.row_values(0)]
    want = ["index name", "event date", "scrip name", "description"]
    if header[:4] != want:
        raise NseFormatError(f"change file: columns {header}, expected {want}")
    rows = []
    for r in range(1, s.nrows):
        _, when, name, what = s.row_values(r)[:4]
        if not str(name).strip():
            continue
        text = str(what).strip().lower()
        if text.startswith("inclusion"):
            change = "in"
        elif text.startswith("exclusion"):
            change = "out"
        else:
            raise NseFormatError(f"change file row {r + 1}: description {what!r}")
        rows.append((_day_first(when, book.datemode), change, " ".join(str(name).split())))
    return pd.DataFrame(rows, columns=["effective_date", "change", "name"])


def _pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)


def _list_name(rest: str) -> str:
    """A list row's name from what lies between its symbol and its numbers (name, then industry)."""
    m = _NAME_END.match(rest)
    return m["name"] if m else rest


def monthly_list(content: bytes, filename: str) -> pd.DataFrame:
    """``[as_of, symbol, name]``: a monthly constituent list, CSV (April 2013) or PDF (from May 2013).

    The PDF names its date under its title ("Constituents of NIFTY 500 / December 31, 2019") and gives a row a line:
    symbol, name, industry, close, (index value,) weight. A name is read up to its "Ltd."; one without (a bank) keeps
    its industry too - the symbol is what identifies the row.
    """
    if filename.lower().endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(content), dtype=str)
        frame.columns = [c.strip().lower() for c in frame.columns]
        if not {"date", "symbol", "security name"} <= set(frame.columns):
            raise NseFormatError(f"{filename}: columns {list(frame.columns)}")
        out = pd.DataFrame(
            {
                "as_of": pd.to_datetime(frame["date"].str.strip(), format="%d-%m-%Y"),
                "symbol": frame["symbol"].str.strip(),
                "name": frame["security name"].str.strip(),
            }
        )
        return out.dropna(subset=["symbol"]).reset_index(drop=True)
    return list_text(_pdf_text(content), filename)


def list_text(text: str, filename: str = "list") -> pd.DataFrame:
    """``[as_of, symbol, name]`` of a monthly list's PDF text (:func:`monthly_list`)."""
    as_of = None
    rows = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if as_of is None:
            d = _LIST_DATE.match(line)
            if d:
                as_of = pd.Timestamp(pd.to_datetime(d.group(1).replace(",", ""), format="%B %d %Y"))
                continue
        m = _LIST_ROW.match(line)
        if m and not line.lower().startswith("symbol "):
            rows.append((m["symbol"], _list_name(m["rest"])))
    if as_of is None:
        raise NseFormatError(f"{filename}: no date under the title")
    out = pd.DataFrame(rows, columns=["symbol", "name"])
    out.insert(0, "as_of", as_of)
    return out


def monthly_zip(content: bytes) -> tuple[str, pd.DataFrame]:
    """``(file name, rows)`` of the Nifty 500's list in a month's zip (``cnx500_``, ``nifty500_``, ``NIFTY_500_``)."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [
            n for n in z.namelist() if re.search(r"(?:^|/)(?:cnx|nifty_?)500_[A-Za-z]{3}\d{4}\.(?:csv|pdf)$", n, re.I)
        ]
        if len(names) != 1:
            raise NseFormatError(f"monthly zip: {len(names)} Nifty 500 files ({names})")
        return names[0], monthly_list(z.read(names[0]), names[0])


def press_listing(html: str) -> pd.DataFrame:
    """``[published, path, title]`` of the press release page, newest first as the page lists them."""
    item = re.compile(
        r'data-date="(?P<date>[^"]+)".*?<a\s+href=[\'"](?P<path>/Press_Release/[^\'"]+\.pdf)[\'"][^>]*>(?P<title>.*?)</a>',
        re.S | re.I,
    )
    rows = [
        (pd.Timestamp(pd.to_datetime(m["date"].strip(), format="%b %d, %Y")), m["path"], " ".join(m["title"].split()))
        for m in item.finditer(html)
    ]
    return pd.DataFrame(rows, columns=["published", "path", "title"])


def press_text(content: bytes) -> str:
    """A press release's text (its PDF's)."""
    return _pdf_text(content)


def _date(text: str) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(" ".join(text.replace(",", " ").split()), format="%B %d %Y"))


def _effective(lines: list[str], start: int, parts: list[int]) -> pd.Timestamp | None:
    """The date the part holding line ``start`` takes effect.

    Its "become effective" date, else its first "effective from", else the release's opening one (before its first
    part).
    """
    lo = max([p for p in parts if p <= start], default=0)
    hi = min([p for p in parts if p > start], default=len(lines))
    for span in ((lo, hi), (0, parts[0] if parts else len(lines))):
        text = " ".join(lines[span[0] : span[1]])
        for pattern in (_BECOME, _EFFECTIVE):
            m = pattern.search(text)
            if m:
                return _date(m.group(1))
    return None


def _index_table(lines: list[str], start: int) -> list[str]:
    """The index names of a "Sr. No. Index Name" table from line ``start`` on (across a page break's header)."""
    out = []
    for line in lines[start:]:
        if _TABLE.match(line) or not line.strip():
            continue
        m = _INDEX_ROW.match(line)
        if not m:
            break
        out.append(m["index"].strip())
    return out


def _is_index(name: str) -> bool:
    return re.fullmatch(r"nifty\s*500", name.strip(), re.I) is not None


def _rows(lines: list[str]) -> list[str]:
    """``lines`` with a table row's wrapped name joined back.

    "1 ICICI Prudential Life Insurance Company" + "Ltd. ICICIPRULI" -> one row. A continuation is a short line, not
    numbered, ending in a symbol. A row whose number stands on a line of its own ("13" + "Indian Railway Catering And
    Tourism" + "Corporation Ltd. IRCTC") takes the lines after it until one ends in a symbol, a few at most.
    """
    out: list[str] = []
    open_lines = 0  # lines a bare-numbered row has taken so far, while it still lacks its symbol
    for line in lines:
        numbered = re.match(r"^\d+\s", line) is not None
        tail = line.rsplit(" ", 1)[-1] if line else ""
        plain = (
            bool(line)
            and len(line) <= 60
            and not re.match(r"^\s*(?:sr\.?\s*no|the following|no (?:inclusion|exclusion))", line, re.I)
            and not _HEADING.match(line)
            and not _PART.match(line)
        )
        if re.fullmatch(r"\d+", line):
            out.append(line)
            open_lines = 1
        elif open_lines and plain and not numbered and open_lines < 4:
            out[-1] = f"{out[-1]} {line}"
            open_lines = 0 if re.fullmatch(_SYMBOL, tail) else open_lines + 1
        elif out and plain and not numbered and re.fullmatch(_SYMBOL, tail) and re.match(r"^\d+\s", out[-1]):
            out[-1] = f"{out[-1]} {line}"
            open_lines = 0
        else:
            out.append(line)
            open_lines = 0
    return out


def press_changes(text: str) -> pd.DataFrame:
    """``[effective_date, change, name, symbol, kind]``: one press release's Nifty 500 changes.

    ``kind`` says where a change was read: ``section`` (an "N) Nifty 500" section's excluded / included tables),
    ``listed`` (a release excluding a company from the indices it lists - a demerged company once listed) or
    ``dummy`` (a demerger's dummy, included at zero price). A section's change takes the date of its part; a section
    ends at the next numbered heading, the next part or the release's "About NSE Indices".
    """
    lines = _rows([" ".join(line.split()) for line in text.splitlines()])
    parts = [i for i, line in enumerate(lines) if _PART.match(line)]
    rows: list[tuple[pd.Timestamp | None, str, str, str, str]] = []
    for i, line in enumerate(lines):
        if not INDEX_HEADING.match(line):
            continue
        when = _effective(lines, i, parts)
        change = None
        for row in lines[i + 1 :]:
            if _HEADING.match(row) or _PART.match(row) or row.lower().startswith("about nse"):
                break
            if _EXCLUDED.search(row):
                change = "out"
            elif _INCLUDED.search(row):
                change = "in"
            elif change is not None and (m := _ROW.match(row)):
                rows.append((when, change, m["name"], m["symbol"], "section"))
    rows.extend(_remarks(lines, parts))
    flat = " ".join(lines)
    tables = [k for k, line in enumerate(lines) if _TABLE.match(line)]
    if tables and any(_is_index(n) for n in _index_table(lines, tables[0])):
        include = _INCLUDE_DUMMY.search(flat)
        exclude = _EXCLUDE_SENTENCE.search(flat)
        if include:
            when_m = _EFFECTIVE.search(flat[include.end() :])
            name = " ".join(include["name"].split()).strip(" (")
            for dummy in re.findall(r"DUMMY[A-Z0-9&\-]*", include["dummies"], re.I):
                rows.append((_date(when_m.group(1)) if when_m else None, "in", name, dummy.upper(), "dummy"))
        elif exclude:
            # its date follows the sentence, else the release's opening one ("These changes shall become effective")
            when_m = _EFFECTIVE.search(flat[exclude.end() :]) or _BECOME.search(flat[: exclude.start()])
            what, symbols = _excluded(flat, exclude)
            for symbol in symbols:
                rows.append((_date(when_m.group(1)) if when_m else None, "out", what, symbol, "listed"))
    out = pd.DataFrame(rows, columns=["effective_date", "change", "name", "symbol", "kind"])
    return out.drop_duplicates().reset_index(drop=True)


def _excluded(flat: str, exclude: re.Match[str]) -> tuple[str, list[str]]:
    """``(what, symbols)`` an exclusion sentence names.

    "(Symbol: X) shall be excluded", "exclude X Ltd. (XSYM)", "exclude XSYM", or "exclude X Ltd." with its symbol
    given elsewhere in the release as "X Ltd. (XSYM)" ("exclude the company": the one the title names).
    """
    if exclude["symbol"]:
        return exclude["symbol"], [exclude["symbol"]]
    what = " ".join(exclude["what"].split())
    if what.lower() in {"the company", "the stock", "the security", "the companies"}:
        title = re.search(r"Exclusion\s+of\s+(?P<name>.+?)\s+from\s+Nifty", flat, re.I)
        what = title["name"] if title else what
    symbols = [m["symbol"] for m in _PAREN_SYMBOL.finditer(what)]
    if not symbols and _BARE_SYMBOL.match(what):
        symbols = [what]
    if not symbols:
        named = re.search(re.escape(what) + rf"\s*\((?P<symbol>{_SYMBOL})\)", flat)
        symbols = [named["symbol"]] if named else []
    return what, symbols


def _remarks(lines: list[str], parts: list[int]) -> list[tuple[pd.Timestamp | None, str, str, str, str]]:
    """The Nifty 500 row of an "Index Name / Security Name / Symbol / Remarks" table (a revocation).

    Each symbol with its remark - Inclusion, Exclusion, or either revoked (``cancel``: the earlier decision is
    withdrawn).
    """
    if not any(_REMARKS.search(line) for line in lines):
        return []
    out: list[tuple[pd.Timestamp | None, str, str, str, str]] = []
    for i, line in enumerate(lines):
        m = re.match(r"^\s*\d+\s+nifty\s*500\b(?!\s*\w*\s*(?:shariah|equal|multicap))(?P<rest>.*)$", line, re.I)
        if not m:
            continue
        text = [m["rest"]]
        for row in lines[i + 1 :]:
            if re.match(r"^\s*\d+\s+nifty", row, re.I) or _TABLE.match(row) or row.lower().startswith(("sr.", "about")):
                break
            text.append(row)
        when = _effective(lines, i, parts)
        for hit in _REMARK.finditer(" ".join(text)):
            remark = hit["remark"].lower()
            change = "cancel" if "revoked" in remark else ("in" if remark.startswith("inclusion") else "out")
            out.append((when, change, "", hit["symbol"], "remarks"))
    return out


def press_dummies(text: str) -> dict[str, str]:
    """``{dummy symbol: listed symbol}`` a release names, once the spun-off companies trade under their own symbols.

    "inclusion of A (ASYM) and B (BSYM) with dummy symbols DUMMY1 and DUMMY2 respectively", or "inclusion of X with
    a dummy symbol 'DUMMYX'" in a release excluding one company (XSYM). Nothing when the pairing is not plain.
    """
    flat = " ".join(text.split())
    phrase = re.search(r"with\s+(?:a\s+)?dummy\s+symbols?\s*", flat, re.I)
    if not phrase:
        return {}
    dummies = [d.upper() for d in re.findall(r"DUMMY[A-Z0-9&\-]*", flat[phrase.end() : phrase.end() + 160], re.I)]
    before = flat[: phrase.start()]
    start = before.lower().rfind("inclusion of")
    named = [m["symbol"] for m in _PAREN_SYMBOL.finditer(before[start:])] if start >= 0 else []
    if dummies and len(named) == len(dummies):
        return dict(zip(dummies, named, strict=True))
    exclude = _EXCLUDE_SENTENCE.search(flat)
    if len(dummies) == 1 and exclude and not exclude["symbol"]:
        _, symbols = _excluded(flat, exclude)
        if len(symbols) == 1:
            return {dummies[0]: symbols[0]}
    return {}


def _csv_frame(content: bytes) -> pd.DataFrame:
    """A CSV whose header row may sit below a title and blank lines (the 2006-2010 lists)."""
    text = content.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    start = next((k for k, line in enumerate(lines) if line.lower().startswith(("company name", "symbol"))), None)
    if start is None:
        raise NseFormatError("no header row")
    frame = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skip_blank_lines=True)
    frame.columns = [c.strip().lower() for c in frame.columns]
    return frame


def constituent_list(content: bytes) -> pd.DataFrame:
    """``[symbol, name, isin, series, industry]`` of a list CSV (Company Name, Industry, Symbol, Series, ISIN Code)."""
    frame = _csv_frame(content)
    need = {"company name", "symbol", "isin code"}
    if not need <= set(frame.columns):
        raise NseFormatError(f"list CSV: columns {list(frame.columns)}")
    out = pd.DataFrame(
        {
            "symbol": frame["symbol"].str.strip(),
            "name": frame["company name"].str.strip(),
            "isin": frame["isin code"].str.strip(),
            "series": frame.get("series", pd.Series(index=frame.index, dtype=str)).str.strip(),
            "industry": frame.get("industry", pd.Series(index=frame.index, dtype=str)).str.strip(),
        }
    )
    return out.dropna(subset=["symbol"]).reset_index(drop=True)


def symbol_changes(content: bytes) -> pd.DataFrame:
    """``[name, old_symbol, new_symbol, effective_date]`` of NSE's ``symbolchange.csv``."""
    frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="latin-1")
    frame.columns = [c.strip().lower() for c in frame.columns]
    out = pd.DataFrame(
        {
            "name": frame.iloc[:, 0].str.strip(),
            "old_symbol": frame.iloc[:, 1].str.strip(),
            "new_symbol": frame.iloc[:, 2].str.strip(),
            "effective_date": pd.to_datetime(frame.iloc[:, 3].str.strip(), format="%d-%b-%Y", errors="coerce"),
        }
    )
    return out.dropna(subset=["old_symbol", "new_symbol", "effective_date"]).reset_index(drop=True)


def name_changes(content: bytes) -> pd.DataFrame:
    """``[symbol, old_name, new_name, effective_date]`` of NSE's ``namechange.csv``."""
    frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="latin-1")
    out = pd.DataFrame(
        {
            "symbol": frame.iloc[:, 0].str.strip(),
            "old_name": frame.iloc[:, 1].str.strip(),
            "new_name": frame.iloc[:, 2].str.strip(),
            "effective_date": pd.to_datetime(frame.iloc[:, 3].str.strip(), format="%d-%b-%Y", errors="coerce"),
        }
    )
    return out.dropna(subset=["symbol", "effective_date"]).reset_index(drop=True)


def equity_list(content: bytes) -> pd.DataFrame:
    """``[symbol, name, series, listed, isin]`` of NSE's ``EQUITY_L.csv`` (the shares listed today)."""
    frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="latin-1")
    frame.columns = [c.strip().lower() for c in frame.columns]
    return pd.DataFrame(
        {
            "symbol": frame["symbol"].str.strip(),
            "name": frame["name of company"].str.strip(),
            "series": frame["series"].str.strip(),
            "listed": pd.to_datetime(frame["date of listing"].str.strip(), format="%d-%b-%Y", errors="coerce"),
            "isin": frame["isin number"].str.strip(),
        }
    )
