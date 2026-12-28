"""NSE's files -> the Nifty 500's spells: parsers, resolver, replay and tiers (no network, no database)."""

from pathlib import Path

import pandas as pd
import pytest

from equity_research.ingest.corrections import CorrectionError, read_nse_names
from equity_research.ingest.membership import tier_members, within
from equity_research.ingest.vendors.nse import history as h
from equity_research.ingest.vendors.nse import normalize as n


def missing(value: object) -> bool:
    """A missing value (NaN, NaT, None) - typed ``object`` so the checker does not narrow what a frame holds."""
    return bool(pd.isna(value))  # type: ignore[call-overload]


# ---------------------------------------------------------------- names and parsers


def test_a_name_is_compared_without_its_spelling_or_the_change_files_notes() -> None:
    assert n.name_key("Larsen & Toubro Limited") == "larsen and toubro"
    assert n.name_key("Larsen & Toubro Ltd.-Sus") == "larsen and toubro"
    assert n.name_key("Wimco Ltd. - Delisted") == n.name_key("WIMCO Limited")
    assert n.name_key("Sundaram Clayton Ltd.- OLD") == "sundaram clayton"
    assert n.name_key("Wockhardt Ltd. (Old)") == "wockhardt"  # the note in brackets too
    assert n.name_key("Burroughs Wellcome (India) Ltd.") == "burroughs wellcome"
    assert n.name_key("United Breweries (Holdings) Ltd.") != n.name_key("United Breweries Ltd.")
    assert n.name_key("Kodak India Ltd.") == "kodak india"
    # a second share line keeps what tells it apart
    assert n.name_key("Tata Motors Ltd DVR") != n.name_key("Tata Motors Ltd.")
    assert n.name_key(None) == ""


def test_change_file_dates_are_day_first_as_text_or_excel_dates() -> None:
    assert n._day_first("05-08-2003", 0) == pd.Timestamp("2003-08-05")  # 5 August, never 8 May
    assert n._day_first("14/09/2020", 0) == pd.Timestamp("2020-09-14")
    assert n._day_first(42460.0, 0) == pd.Timestamp("2016-03-31")  # an Excel date (1900 system)
    with pytest.raises(n.NseFormatError):
        n._day_first("2003-08-05", 0)


def test_a_monthly_pdf_list_is_read_by_symbol_with_its_date() -> None:
    text = """Symbol Security Name Industry Close Price Index Mcap (Rs. Crores) Weightage (%)
Constituents of NIFTY 500
March 31, 2022
3MINDIA 3M India Ltd. Diversified 19697.30 0.055547
M&M Mahindra & Mahindra Ltd. Automobile and Auto Components 808.35 1.2
BAJAJ-AUTO Bajaj Auto Ltd. AUTOMOBILE 3,650.10 4531.2 0.71
SBIN State Bank of India Financial Services 493.70 2.1
Disclaimer: All information contained herewith is provided for reference purpose only."""
    out = n.list_text(text)
    assert list(out["symbol"]) == ["3MINDIA", "M&M", "BAJAJ-AUTO", "SBIN"]
    assert set(out["as_of"]) == {pd.Timestamp("2022-03-31")}
    assert out.loc[0, "name"] == "3M India Ltd."
    assert out.loc[1, "name"] == "Mahindra & Mahindra Ltd."
    # a name without "Ltd." keeps its industry beside it: the symbol is the row's key
    assert str(out.loc[3, "name"]).startswith("State Bank of India")


def test_a_monthly_csv_list_is_read_with_its_date() -> None:
    body = (
        b"Date,Index Name,Symbol,Security Name,Industry,Close Price,Index MCap(Rs. Crores),Weightage(%)\n"
        b"18-04-2013,CNX 500,ORCHIDCHEM,Orchid Chemicals & Pharmaceuticals Ltd.,PHARMACEUTICALS,68.0,284.9,0.01\n"
    )
    out = n.monthly_list(body, "cnx500_Apr2013.csv")
    assert out.to_dict("records") == [
        {"as_of": pd.Timestamp("2013-04-18"), "symbol": "ORCHIDCHEM", "name": "Orchid Chemicals & Pharmaceuticals Ltd."}
    ]


def test_a_list_csv_is_read_below_its_title_rows() -> None:
    body = (
        b"Constituents list of S&P CNX 500,,,,\n\nCompany Name,Industry,Symbol,Series,ISIN Code\n\n"
        b"Carborundum Universal Ltd.,ABRASIVES,CARBORUNIV,EQ,INE120A01026\n"
    )
    out = n.constituent_list(body)
    assert out[["symbol", "isin", "series"]].to_dict("records") == [
        {"symbol": "CARBORUNIV", "isin": "INE120A01026", "series": "EQ"}
    ]


SECTIONS = """PRESS RELEASE
Mumbai, September 07, 2020
Replacements in Indices
A. Replacement of stock on account of shifting to Z category
1) NIFTY 500
The following company is being excluded:
Sr. No. Company Name Symbol
1 Asahi India Glass Ltd. ASAHIINDIA
The following company is being included:
Sr. No. Company Name Symbol
1 JTEKT India Ltd. JTEKTINDIA
2) NIFTY Smallcap 250
The following company is being excluded:
Sr. No. Company Name Symbol
1 Something Else Ltd. ELSE
These changes shall become effective from September 14, 2020 (close of September 11, 2020).
B. Quarterly Review of indices:
b) Nifty 500
The following companies are being excluded:
Sr. No. Company Name Symbol
1 KPIT Technologies Ltd. KPITTECH
2 ICICI Prudential Life Insurance Company
Ltd. ICICIPRULI
The following companies are being included:
Sr. No. Company Name Symbol
1 NOCIL Ltd. NOCIL
No exclusion is being made from the index.
c) Nifty500 Multicap 50:25:25
The following company is being included:
Sr. No. Company Name Symbol
1 Not This Ltd. NOTTHIS
These changes shall become effective from September 25, 2020 (close of September 24, 2020).
About NSE Indices Limited:
"""


def test_a_release_s_nifty_500_sections_take_their_parts_dates() -> None:
    out = n.press_changes(SECTIONS)
    got = {(r["symbol"], r["change"], r["effective_date"].date().isoformat()) for r in out.to_dict("records")}
    assert got == {
        ("ASAHIINDIA", "out", "2020-09-14"),
        ("JTEKTINDIA", "in", "2020-09-14"),
        ("KPITTECH", "out", "2020-09-25"),
        ("ICICIPRULI", "out", "2020-09-25"),  # its name wrapped onto a second line
        ("NOCIL", "in", "2020-09-25"),
    }
    assert set(out["kind"]) == {"section"}


DEMERGER_IN = """Corporate Action Adjustment for Vedanta Ltd. in Nifty indices
In accordance with the index methodology, demerged entities Vedanta Aluminium Metal Ltd., Talwandi Sabo Power Ltd.
with dummy Symbols DUMMYVEDL1 and DUMMYVEDL2 respectively shall be included (with equal weights) at zero price
without divisor adjustment in following indices effective from April 30, 2026 (close of April 29, 2026).
Sr. No. Index Name
1 Nifty 100
2 Nifty 500
3 Nifty500 Equal Weight
"""
DEMERGER_OUT = """Exclusion of ITC Hotels Ltd. from Nifty indices
NSE Indices Limited vide its press release dated December 30, 2024 had announced inclusion of ITC
Hotels Ltd. with a dummy symbol 'DUMMYITC' on account of demerger of Hotel business from ITC
Ltd. (ITC) in various indices effective from January 06, 2025 (close of January 03, 2025). After the
demerger, ITC Hotels Ltd. (ITCHOTELS) was listed on January 29, 2025.
the Index Maintenance Sub-Committee (Equity) of NSE Indices Ltd. has decided to exclude ITC Hotels Ltd.
(ITCHOTELS) from various indices as listed hereunder effective from February 10, 2025 (close of
February 07, 2025).
Sr. No. Index Name
1 Nifty 50
2 Nifty 500
"""


def test_a_demerger_s_dummies_join_and_its_listed_company_leaves() -> None:
    joined = n.press_changes(DEMERGER_IN)
    assert set(zip(joined["symbol"], joined["change"], joined["kind"], strict=True)) == {
        ("DUMMYVEDL1", "in", "dummy"),
        ("DUMMYVEDL2", "in", "dummy"),
    }
    assert set(joined["effective_date"]) == {pd.Timestamp("2026-04-30")}
    left = n.press_changes(DEMERGER_OUT)
    assert left[["symbol", "change", "kind"]].to_dict("records") == [
        {"symbol": "ITCHOTELS", "change": "out", "kind": "listed"}
    ]
    assert left.loc[0, "effective_date"] == pd.Timestamp("2025-02-10")
    assert n.press_dummies(DEMERGER_OUT) == {"DUMMYITC": "ITCHOTELS"}


def test_a_release_not_listing_the_nifty_500_changes_nothing() -> None:
    assert n.press_changes(DEMERGER_OUT.replace("2 Nifty 500", "2 Nifty500 Shariah")).empty


def test_dummies_pair_with_the_companies_named_in_the_same_order() -> None:
    text = """had announced inclusion of Vedanta Aluminium Metal Ltd. (VAML), Vedanta Power Ltd. (VEDPOWER) with
    dummy symbols 'DUMMYVEDL1, DUMMYVEDL2' respectively, on account of demerger ... decided to exclude
    the company from various indices"""
    assert n.press_dummies(text) == {"DUMMYVEDL1": "VAML", "DUMMYVEDL2": "VEDPOWER"}


def test_a_revocation_cancels_the_earlier_decision() -> None:
    text = """Replacements in indices
had announced exclusion of Vodafone Idea Ltd. (IDEA) from various Nifty indices with effect from September 30, 2024
Sr.
No. Index Name Security Name Symbol Remarks
1 Nifty 500 Vodafone Idea Ltd. IDEA Exclusion revoked Prism Johnson Ltd. PRSMJOHNSN Exclusion
2 Nifty Midcap 150 Vodafone Idea Ltd. IDEA Exclusion revoked Central Bank of India CENTRALBK Inclusion revoked
"""
    out = n.press_changes(text)
    assert set(zip(out["symbol"], out["change"], strict=True)) == {("IDEA", "cancel"), ("PRSMJOHNSN", "out")}
    assert set(out["effective_date"]) == {pd.Timestamp("2024-09-30")}


def test_a_symbol_excluded_by_name_in_its_own_sentence() -> None:
    text = """Tata Motors Ltd., 'A' Ordinary Shares - DVR (Symbol: TATAMTRDVR) shall be excluded from the following
indices:
Sr. No. Index Name
1 Nifty 100
2 Nifty 500
These changes shall become effective from August 30, 2024 (close of August 29, 2024)."""
    out = n.press_changes(text)
    assert out[["symbol", "change"]].to_dict("records") == [{"symbol": "TATAMTRDVR", "change": "out"}]
    # the date may stand only in the release's opening lines, before the sentence
    preamble = """These changes shall become effective from August 30, 2024 (close of August 29, 2024).
A. Exclusion of Tata Motors Ltd. 'A' Ordinary Shares - DVR:
Tata Motors Ltd., 'A' Ordinary Shares - DVR (Symbol: TATAMTRDVR) shall be excluded from the following indices:
Sr. No. Index Name
1 Nifty 500
Consequently, the shares of Tata Motors Ltd. shall be revised w.e.f. from August 30,"""
    assert list(n.press_changes(preamble)["effective_date"]) == [pd.Timestamp("2024-08-30")]


def test_a_row_numbered_on_a_line_of_its_own_takes_the_lines_after_it() -> None:
    text = """1) Nifty 500
The following companies are being included:
Sr. No. Company Name Symbol
12 IIFL Wealth Management Ltd. IIFLWAM
13
Indian Railway Catering And Tourism
Corporation Ltd. IRCTC
14 Hathway Cable & Datacom Ltd. HATHWAY
These changes shall become effective from June 26, 2020."""
    out = n.press_changes(text)
    assert list(out["symbol"]) == ["IIFLWAM", "IRCTC", "HATHWAY"]  # never "13", nor IRCTC lost
    assert out.loc[1, "name"] == "Indian Railway Catering And Tourism Corporation Ltd."


def test_the_press_page_lists_each_release() -> None:
    html = """<div class="pressItem" data-date="Dec 24, 2026" hidden="true"><p>Dec 24, 2026</p>
    <a href='/Press_Release/ind_prs24122026_1.pdf' target="_blank">Inclusions in Nifty IPO index</a></div>"""
    out = n.press_listing(html)
    assert out.to_dict("records") == [
        {
            "published": pd.Timestamp("2026-12-24"),
            "path": "/Press_Release/ind_prs24122026_1.pdf",
            "title": "Inclusions in Nifty IPO index",
        }
    ]


def test_symbol_and_name_change_files() -> None:
    symbols = n.symbol_changes(
        b"NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\nSesa,SESAGOA,SSLT,18-SEP-2013\n"
    )
    assert symbols.to_dict("records") == [
        {"name": "Sesa", "old_symbol": "SESAGOA", "new_symbol": "SSLT", "effective_date": pd.Timestamp("2013-09-18")}
    ]
    names = n.name_changes(
        b"SYMBOL,OLD NAME,NEW NAME,EFFECTIVE DATE\nRBA,Burger King India,Restaurant Brands,04-MAR-2022\n"
    )
    assert names.loc[0, "symbol"] == "RBA"


# ---------------------------------------------------------------- resolving


def _resolver(**kw: object) -> h.Resolver:
    ids = pd.DataFrame(
        [(1, "ISIN", "INE001A01036"), (2, "ISIN", "INE002A01018"), (2, "TICKER", "RELIANCE"), (3, "TICKER", "RBA")],
        columns=["listing_id", "id_type", "value"],
    )
    pairs = pd.DataFrame(
        [
            ("HDFC", "Housing Development Finance Corporation Ltd.", "INE001A01036"),
            ("BURGERKING", "Burger King India Ltd.", None),
            ("RBA", "Burger King India Ltd.", None),
        ],
        columns=["symbol", "name", "isin"],
    )
    args: dict[str, object] = {
        "ids": ids,
        "issuers": {1: 10, 2: 20, 3: 30, 4: 40},
        "listing_names": {
            1: "Housing Development Finance Corp Ltd",
            2: "Reliance Industries Ltd",
            4: "Kodak India Ltd",
        },
        "pairs": pairs,
    }
    return h.Resolver(**(args | kw))  # type: ignore[arg-type]


def test_a_row_resolves_by_isin_then_symbol_then_name() -> None:
    r = _resolver(symbol_links={"OLDREL": ["RELIANCE"], "RELIANCE": ["OLDREL"]})
    assert r.entity(isin="INE002A01018") == "issuer:20"
    assert r.entity(symbol="HDFC") == "issuer:10"  # the ISIN NSE's own list paired it with
    assert r.entity(symbol="RELIANCE") == "issuer:20"  # our ticker
    assert r.entity(symbol="OLDREL") == "issuer:20"  # a symbol it had before
    assert r.entity(name="Housing Development Finance Corporation Ltd.") == "issuer:10"
    # a name NSE paired with a symbol we cannot resolve and one we can: the one we can
    assert r.entity(symbol="BURGERKING", name="Burger King India Ltd.") == "issuer:30"
    assert r.entity(name="Kodak India Ltd. - Delisted") == "issuer:40"  # our listing's own name


def test_a_name_resolves_to_the_company_that_had_it_on_the_row_s_date() -> None:
    # Bajaj Holdings was "Bajaj Auto Ltd" until 14 March 2008; the demerged Bajaj Auto took the name after
    ids = pd.DataFrame(
        [(1, "TICKER", "BAJAJHLDNG"), (2, "TICKER", "BAJAJ-AUTO")], columns=["listing_id", "id_type", "value"]
    )
    pairs = pd.DataFrame([("BAJAJ-AUTO", "Bajaj Auto Ltd.", None)] * 3, columns=["symbol", "name", "isin"])
    renamed = pd.DataFrame(
        [("BAJAJHLDNG", "Bajaj Auto Ltd", pd.Timestamp("2008-03-14"))], columns=["symbol", "old_name", "effective_date"]
    )
    r = h.Resolver(ids=ids, issuers={1: 10, 2: 20}, listing_names={}, pairs=pairs, renamed=renamed)
    assert r.entity(name="Bajaj Auto Ltd.", when=pd.Timestamp("2003-06-30")) == "issuer:10"
    assert r.entity(name="Bajaj Auto Ltd.", when=pd.Timestamp("2010-06-30")) == "issuer:20"
    assert r.entity(name="Bajaj Auto Ltd.") == "issuer:20"  # undated: the symbol NSE paired the name with most


def test_a_name_paired_with_two_symbols_takes_the_one_paired_nearest_its_date() -> None:
    ids = pd.DataFrame(
        [(1, "TICKER", "TUBEINVEST"), (2, "TICKER", "TIINDIA")], columns=["listing_id", "id_type", "value"]
    )
    pairs = pd.DataFrame(
        [("TUBEINVEST", "Tube Investments of India Ltd.", None, pd.Timestamp("2013-04-30"))]
        + [("TIINDIA", "Tube Investments of India Ltd.", None, pd.Timestamp(f"{y}-06-30")) for y in range(2018, 2022)],
        columns=["symbol", "name", "isin", "as_of"],
    )
    r = h.Resolver(ids=ids, issuers={1: 10, 2: 20}, listing_names={}, pairs=pairs)
    assert r.entity(name="Tube Investments of India Ltd.", when=pd.Timestamp("1998-08-01")) == "issuer:10"
    assert r.entity(name="Tube Investments of India Ltd.", when=pd.Timestamp("2018-06-29")) == "issuer:20"
    assert r.entity(name="Tube Investments of India Ltd.") == "issuer:20"  # undated: paired most often


def test_an_unresolved_row_keeps_nse_s_key() -> None:
    pairs = pd.DataFrame(
        [("JBCHEPHARM", "J B Chemicals & Pharmaceuticals Ltd.", None)], columns=["symbol", "name", "isin"]
    )
    r = _resolver(pairs=pairs, symbol_links={"JBCHEPHARM": ["AJBCHEM"], "AJBCHEM": ["JBCHEPHARM"]})
    assert r.entity(symbol="TATAMTRDVR", name="Tata Motors Ltd DVR") == "symbol:TATAMTRDVR"
    assert r.entity(name="Snowcem India Ltd.") == "name:snowcem india"
    # one key per company: the change file's name, the lists' symbol and a symbol it changed to all agree
    assert r.entity(name="J.B. Chemicals and Pharmaceuticals Ltd.") == "symbol:AJBCHEM"
    assert r.entity(symbol="JBCHEPHARM") == r.entity(symbol="AJBCHEM") == "symbol:AJBCHEM"
    assert r.how["unresolved"] == 5


def test_a_dvr_line_never_resolves_to_its_company_s_ordinary_shares_by_name() -> None:
    pairs = pd.DataFrame(
        [("TATAMTRDVR", "Tata Motors Ltd DVR", "IN9155A01020"), ("TATAMOTORS", "Tata Motors Ltd.", "INE155A01022")],
        columns=["symbol", "name", "isin"],
    )
    ids = pd.DataFrame([(1, "ISIN", "INE155A01022")], columns=["listing_id", "id_type", "value"])
    r = h.Resolver(ids=ids, issuers={1: 10}, listing_names={1: "Tata Motors Ltd"}, pairs=pairs)
    assert r.entity(symbol="TATAMTRDVR", name="Tata Motors Ltd") == "symbol:TATAMTRDVR"
    assert r.entity(symbol="TATAMOTORS", name="Tata Motors Ltd") == "issuer:10"


def test_dummies_and_corrections_resolve() -> None:
    corrections = pd.DataFrame([("name", "Yokogawa Ltd.", "YOKO.NS^E07")], columns=["kind", "value", "ric"])
    r = _resolver(dummies={"DUMMYREL": "RELIANCE"}, corrections=corrections, rics={"YOKO.NS^E07": 4})
    assert r.entity(symbol="DUMMYREL") == "issuer:20"
    assert r.entity(name="Yokogawa Ltd.") == "issuer:40"
    # a symbol's correction holds for a row naming the company only, by the symbol NSE paired the name with
    pairs = pd.DataFrame([("OCL", "OCL India Ltd.", None)], columns=["symbol", "name", "isin"])
    fixed = pd.DataFrame([("symbol", "OCL", "OSCM.NS^D19")], columns=["kind", "value", "ric"])
    r = _resolver(pairs=pairs, corrections=fixed, rics={"OSCM.NS^D19": 4})
    assert r.entity(symbol="OCL") == r.entity(name="OCL India Ltd.") == "issuer:40"


def test_a_former_company_is_its_own_only_while_its_namesake_is_a_member() -> None:
    changes = pd.DataFrame(
        [
            ("1998-08-01", "in", "IDBI Bank Ltd."),
            ("2000-09-03", "in", "IDBI Bank Ltd.-OLD"),  # a member beside IDBI: the bank IDBI took over in 2005
            ("2005-05-09", "out", "IDBI Bank Ltd.-OLD"),
            ("1998-08-01", "in", "Sundaram Clayton Ltd.- OLD"),  # the name today's TVS Holdings bore to 2008
            ("2008-04-24", "out", "Sundaram Clayton Ltd.- OLD"),
            ("2019-04-15", "in", "Sundaram Clayton Ltd."),
        ],
        columns=["effective_date", "change", "name"],
    ).assign(effective_date=lambda f: pd.to_datetime(f["effective_date"]))
    names = h.former_namesakes(changes).map(n.name_key)
    assert list(names) == ["idbi bank", "idbi bank former", "idbi bank former"] + ["sundaram clayton"] * 3


def test_symbol_successors_follow_every_rename() -> None:
    changes = pd.DataFrame({"old_symbol": ["SESAGOA", "SSLT"], "new_symbol": ["SSLT", "VEDL"]})
    assert h.symbol_successors(changes)["SESAGOA"] == ["SSLT", "VEDL"]
    assert h.symbol_successors(changes)["VEDL"] == ["SESAGOA", "SSLT"]


# ---------------------------------------------------------------- the replay


def _events(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["effective_date", "change", "entity"])


def _lists(*rows: tuple[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame([(d, e) for d, es in rows for e in es], columns=["as_of", "entity"])


def test_the_replay_follows_the_events() -> None:
    spells, fixes = h.replay(
        _events(("2010-01-01", "in", "a"), ("2010-01-01", "in", "b"), ("2011-03-31", "out", "b")), _lists()
    )
    assert fixes.empty
    b = spells[spells["entity"] == "b"].iloc[0]
    assert (b["start_date"], b["end_date"]) == (pd.Timestamp("2010-01-01"), pd.Timestamp("2011-03-31"))
    assert missing(spells[spells["entity"] == "a"].iloc[0]["end_date"])


def test_a_list_corrects_the_replay_on_its_own_date() -> None:
    # c left unannounced, d joined unannounced: both corrected on the list's date, never earlier
    spells, fixes = h.replay(
        _events(("2010-01-01", "in", "a"), ("2010-01-01", "in", "c")), _lists(("2012-06-30", ["a", "d"]))
    )
    assert set(zip(fixes["entity"], fixes["change"], strict=True)) == {("c", "out"), ("d", "in")}
    c = spells[spells["entity"] == "c"].iloc[0]
    d = spells[spells["entity"] == "d"].iloc[0]
    assert c["end_date"] == pd.Timestamp("2012-06-30")
    assert d["start_date"] == pd.Timestamp("2012-06-30")


def test_an_event_days_from_a_list_explains_a_difference() -> None:
    # the list was published two days before the change it shows took effect
    spells, fixes = h.replay(
        _events(("2010-01-01", "in", "a"), ("2012-07-02", "in", "e")), _lists(("2012-06-30", ["a", "e"]))
    )
    assert fixes.empty
    assert spells[spells["entity"] == "e"].iloc[0]["start_date"] == pd.Timestamp("2012-07-02")


def test_a_cancelled_decision_and_a_same_day_rejoin() -> None:
    spells, _ = h.replay(
        _events(
            ("2010-01-01", "in", "a"),
            ("2010-01-01", "in", "b"),
            ("2012-09-30", "out", "a"),
            ("2012-09-30", "cancel", "a"),  # the exclusion revoked
            ("2013-03-31", "out", "b"),
            ("2013-03-31", "in", "b"),  # out and back in on one day: still a member
        ),
        _lists(),
    )
    assert len(spells) == 2
    assert spells["end_date"].isna().all()


def test_a_company_s_spell_passes_to_its_next_share_line() -> None:
    spells = pd.DataFrame(
        {
            "entity": ["issuer:5", "symbol:X"],
            "start_date": pd.to_datetime(["2010-01-01", "2010-01-01"]),
            "end_date": [pd.NaT, pd.NaT],
        }
    )
    lines = pd.DataFrame(
        {"listing_id": [50, 51], "issuer_id": [5, 5], "first_trade": pd.to_datetime(["2000-01-03", "2014-05-02"])}
    )
    out = h.listing_spells(spells, lines)
    assert out[["listing_id", "start_date"]].to_dict("records") == [
        {"listing_id": 50, "start_date": pd.Timestamp("2010-01-01")},
        {"listing_id": 51, "start_date": pd.Timestamp("2014-05-02")},
    ]
    assert out.loc[0, "end_date"] == pd.Timestamp("2014-05-02")
    assert missing(out.loc[1, "end_date"])  # an unresolved key has no listing to hold it


def _held(spells: pd.DataFrame, lines: dict[int, tuple[str, str]]) -> list[tuple[int, str, str | None]]:
    """``listing_spells`` of company 5's ``lines`` (``{listing_id: (first, last trade)}``), as dates in text."""
    frame = pd.DataFrame(
        {
            "listing_id": list(lines),
            "issuer_id": 5,
            "first_trade": pd.to_datetime([f for f, _ in lines.values()]),
            "last_trade": pd.to_datetime([t for _, t in lines.values()]),
        }
    )
    out = h.listing_spells(spells, frame)
    return [
        (int(i), f"{s:%Y-%m-%d}", None if missing(e) else f"{e:%Y-%m-%d}")
        for i, s, e in zip(out["listing_id"], out["start_date"], out["end_date"], strict=True)
    ]


def test_a_face_value_split_hands_the_spell_to_the_new_line_on_its_first_trade() -> None:
    spells = pd.DataFrame({"entity": ["issuer:5"], "start_date": pd.to_datetime(["2010-01-01"]), "end_date": pd.NaT})
    out = _held(spells, {50: ("2000-01-03", "2014-04-30"), 51: ("2014-05-02", "2026-12-22")})
    assert out == [(50, "2010-01-01", "2014-05-02"), (51, "2014-05-02", None)]  # the day between stays with the old


def test_a_second_line_trading_beside_the_first_neither_takes_the_spell_nor_ends_it() -> None:
    # IDBI: its own shares from 1998, and IDBI Bank's (1999-2005, merged into it), which LSEG files under IDBI
    spells = pd.DataFrame({"entity": ["issuer:5"], "start_date": pd.to_datetime(["1998-11-27"]), "end_date": pd.NaT})
    out = _held(spells, {60: ("1998-11-27", "2026-12-22"), 61: ("1999-07-28", "2005-05-06")})
    assert out == [(60, "1998-11-27", None)]
    # the other way round: the line begun first stops, the one beside it trades on and takes the spell the next day
    out = _held(spells, {70: ("1998-11-27", "2005-05-06"), 71: ("1999-07-28", "2026-12-22")})
    assert out == [(70, "1998-11-27", "2005-05-07"), (71, "2005-05-07", None)]
    # a spell that ends while the first line trades never reaches the second
    ended = spells.assign(end_date=pd.to_datetime(["2003-01-01"]))
    assert _held(ended, {70: ("1998-11-27", "2005-05-06"), 71: ("1999-07-28", "2026-12-22")}) == [
        (70, "1998-11-27", "2003-01-01")
    ]


# ---------------------------------------------------------------- tiers


def test_members_are_tiered_by_size_each_month() -> None:
    members = pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4],
            "start_date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-02-15"]),
            "end_date": pd.NaT,
        }
    )
    ends = [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]
    value = pd.DataFrame({1: [5.0, 5.0], 2: [9.0, 1.0], 3: [1.0, None], 4: [None, 7.0]}, index=ends)
    out = tier_members(members, value, month_ends=ends, tiers=(("big", 1), ("mid", 1), ("rest", None)))
    jan = out[out["date"] == ends[0]].set_index("listing_id")["index"].to_dict()
    # listing 4 joins mid-February: it needs a tier from January's ranking, where its size is unknown (last)
    assert jan == {2: "big", 1: "mid", 3: "rest", 4: "rest"}
    feb = out[out["date"] == ends[1]].set_index("listing_id")["index"].to_dict()
    assert feb == {4: "big", 1: "mid", 2: "rest", 3: "rest"}


def test_a_tier_is_kept_to_the_days_its_stock_was_a_member() -> None:
    tiers = pd.DataFrame(
        {"index": ["big"], "listing_id": [1], "start_date": pd.to_datetime(["2020-02-01"]), "end_date": [pd.NaT]}
    )
    bounds = pd.DataFrame(
        {"listing_id": [1], "start_date": pd.to_datetime(["2020-02-15"]), "end_date": pd.to_datetime(["2020-06-30"])}
    )
    out = within(tiers, bounds)
    assert (out.loc[0, "start_date"], out.loc[0, "end_date"]) == (
        pd.Timestamp("2020-02-15"),
        pd.Timestamp("2020-06-30"),
    )


def test_nse_name_corrections_are_checked(tmp_path: Path) -> None:
    assert len(read_nse_names()) > 0
    bad = tmp_path / "nse_names.csv"
    bad.write_text("kind,value,ric,note\nweird,X Ltd.,X.NS,a note\n")
    with pytest.raises(CorrectionError):
        read_nse_names(bad)
