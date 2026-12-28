"""What an LSEG load relies on, asked in one small request each before a long load is built on it: nothing is stored.

    probe_us()    # one request per dataset, read by the load's own code (`eqr probe-lseg`)
    probe_uk()    # London: the facts recorded in ``fields`` (London section) still hold (`eqr probe-lseg-uk`)
    probe_in()    # India: the same for its section (`eqr probe-lseg-in`)

Each answers ``[dataset, ok, rows, detail]`` and stops asking at LSEG's daily limit, marking the rest not tried.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import pandas as pd

from equity_research.ingest.vendors.refinitiv import fields as f
from equity_research.ingest.vendors.refinitiv import normalize as norm
from equity_research.ingest.vendors.refinitiv import rics
from equity_research.ingest.vendors.refinitiv.client import LsegClient
from equity_research.pipelines.load_lseg import IN, PRICE_WINDOW_YEARS, START
from equity_research.pipelines.probes import ask_lseg

PROBE_RICS = ["AAPL.OQ", "BRKb.N", "LIN.OQ", "LEH.N^I08"]  # a share, a share class, a company abroad, a retired one


def probe_us(client: LsegClient | None = None) -> pd.DataFrame:
    """One small request per dataset, read by the same code as the load: ``[dataset, ok, rows, detail]``.

    Run before a long load: a field LSEG renamed or a parameter it no longer takes shows here in a minute, not hours
    into the load. Nothing is stored. Stops at LSEG's daily limit, marking the rest not tried.
    """
    c = client or LsegClient()
    window = {"SDate": "2024-01-01", "EDate": "2024-12-31"}
    quarterly = {**window, **f.QUARTERLY}
    tries: list[tuple[str, Any]] = [
        (
            "index members",
            lambda: norm.memberships(
                c.get_data(["0#.SPX"], f.SNAPSHOT_FIELDS),
                c.get_data([".SPX"], f.EVENT_FIELDS, {"SDATE": "2024-01-01", "EDATE": "2024-06-30", "IC": "B"}),
                "2024-01-01",
            ),
        ),
        ("instruments", lambda: norm.instruments(c.get_data(PROBE_RICS, f.INSTRUMENT_FIELDS))),
        ("classification", lambda: norm.classification(c.get_data(PROBE_RICS, f.CLASSIFICATION_FIELDS))),
        ("domicile", lambda: norm.domicile(c.get_data(PROBE_RICS, f.DOMICILE_FIELDS)).dropna()),
        ("prices", lambda: norm.price_bars(c.get_history(PROBE_RICS, f.HISTORY_FIELDS, "2008-09-08", "2008-09-12"))),
        ("prices, one whole window", lambda: _whole_window(c)),
        ("dividends", lambda: norm.dividends(c.get_data(PROBE_RICS, f.DIVIDEND_FIELDS, window))),
        (
            "capital changes",
            lambda: norm.capital_changes(
                c.get_data(
                    ["AAPL.OQ", "NVDA.OQ"], f.CAPITAL_CHANGE_FIELDS, {"SDate": "2020-01-01", "EDate": "2024-12-31"}
                ),
                pd.DataFrame(columns=["ric", "trade_date", "close"]),
            ),
        ),
        (
            "share counts",
            lambda: norm.share_counts(
                c.get_data(PROBE_RICS, f.SHARES_FIELDS, {**window, **f.MONTHLY}),
                c.get_data(PROBE_RICS, f.FREE_FLOAT_FIELDS, {**window, **f.MONTHLY}),
            ),
        ),
        ("announcements", lambda: norm.announcements(c.get_data(PROBE_RICS, f.ANNOUNCEMENT_FIELDS, quarterly))),
        (
            "statements in USD",
            lambda: norm.statements(
                c.get_data(PROBE_RICS, f.STATEMENT_FIELDS, {**window, **f.STATEMENT_PARAMS}),
                pd.DataFrame(columns=["ric", "period_end", "announced_at"]),
            ),
        ),
        (
            "yearly items (one field per request)",
            lambda: norm.annual_statement(
                c.get_data(
                    PROBE_RICS,
                    f.annual_fields("TR.DepreciationAmort"),
                    {**window, **f.YEARLY_STATEMENT_PARAMS},
                ),
                "TR.DepreciationAmort",
                pd.DataFrame(columns=["ric", "period_end", "announced_at"]),
            ),
        ),
    ]
    return _with_allowance(c, tries)


def _with_allowance(c: LsegClient, tries: list[tuple[str, Any]]) -> pd.DataFrame:
    """``[dataset, ok, rows, detail]`` for each try (:func:`~.probes.ask_lseg`), then the day's allowance left."""
    rows = ask_lseg(tries)
    limits = c.allowance()
    left = None if limits is None else limits.get("daily_request_remaining")
    rows.append(
        {
            "dataset": "allowance left today",
            "ok": left is not None,
            "rows": left or 0,
            "detail": "Workspace did not say"
            if limits is None
            else f"of {limits.get('daily_request_max')} requests; "
            f"{limits.get('daily_volume_remaining', 0) // 1000:,} of {limits.get('daily_volume_max', 0) // 1000:,} MB",
        }
    )
    return pd.DataFrame(rows)


def _whole_window(
    c: LsegClient,
    ric: str = "AAPL.OQ",
    fields_: Sequence[str] = tuple(f.HISTORY_FIELDS),
    first_year: int = 2014,
    trading_share: float = 0.95,
) -> pd.DataFrame:
    """One RIC's bars (Apple's) for one price window, in one request: LSEG must answer all of it.

    LSEG cuts a history at about 3,000 days; the error names the days answered, from which a shorter
    :data:`PRICE_WINDOW_YEARS` follows. ``trading_share``: the weekdays the market trades on (India's ~15 holidays a
    year leave 2,721 of 2009-2019's 2,869).
    """
    lo, hi = pd.Timestamp(first_year, 1, 1), pd.Timestamp(first_year + PRICE_WINDOW_YEARS - 1, 12, 31)
    bars = norm.price_bars(c.get_history([ric], list(fields_), lo.date().isoformat(), hi.date().isoformat()))
    expected = len(pd.bdate_range(lo, hi))
    if len(bars) < trading_share * expected or bars["trade_date"].min() > lo + pd.Timedelta(days=10):
        first = bars["trade_date"].min().date() if len(bars) else None
        raise ValueError(
            f"LSEG answered {len(bars)} of ~{expected} days of a {PRICE_WINDOW_YEARS}-year window (from {first}) - "
            "shorten PRICE_WINDOW_YEARS"
        )
    return bars


class ProbeExpectationError(ValueError):
    """LSEG answered, but not what a load relies on (a field renamed, a currency or rule changed)."""


def _expect(ok: object, what: str) -> None:
    if not ok:
        raise ProbeExpectationError(what)


def _value(cell: object) -> float:
    """An answer's cell as a number (LSEG's columns come typed as objects)."""
    return float(str(cell))


def _uk_members(c: LsegClient) -> pd.DataFrame:
    frames = []
    for code, chain in f.UK_MEMBERSHIP_CHAINS.items():
        snapshot = c.get_data([f"0#{chain}"], f.SNAPSHOT_FIELDS)
        _expect(len(snapshot) >= 90, f"{chain}: {len(snapshot)} members today")
        events = c.get_data([chain], f.EVENT_FIELDS, {"SDATE": START, "EDATE": dt.date.today().isoformat(), "IC": "B"})
        spells = norm.memberships(snapshot, events, START).assign(index=code)
        _expect(len(events) > 0 and pd.to_datetime(events["Date"]).min().year <= 2006, f"{chain}: events from 2006")
        frames.append(spells)
    out = pd.concat(frames, ignore_index=True)
    abroad = sorted(out.loc[out["ric"].map(rics.exchange_mic) != "XLON", "ric"].unique())
    _expect(not abroad, f"members not on the London Stock Exchange: {abroad[:10]}")
    return out


def _uk_closes(c: LsegClient) -> pd.DataFrame:
    bars = c.get_history(["VOD.L", "CS.L^D07"], f.UK_HISTORY_FIELDS, "2006-03-01", "2006-03-07")
    _expect(set(bars["Instrument"]) == {"VOD.L", "CS.L^D07"}, "official closes of a live and a retired RIC")
    _expect(bars["OFF_CLOSE"].notna().all(), "OFF_CLOSE blank")
    return bars


def _uk_currency(c: LsegClient) -> pd.DataFrame:
    days = {**f.DAILY_PARAMS, "SDate": "2026-10-19", "EDate": "2026-10-23"}
    px = c.get_data(["VOD.L"], f.PRICE_CURRENCY_FIELDS, days)
    _expect(set(px["Currency"].dropna()) == {"GBp"}, f"prices in {set(px['Currency'].dropna())}, not pence")
    return px


def _uk_codes(c: LsegClient) -> pd.DataFrame:
    attrs = norm.instruments(c.get_data(["VOD.L", "SJP.L"], f.INSTRUMENT_FIELDS))
    _expect(attrs["isin"].notna().all() and attrs["sedol"].notna().all(), "ISIN and SEDOL")
    _expect(attrs["cusip"].isna().all(), "a London share with a CUSIP")
    raw = c.get_data(["SJP.L"], ["TR.ExchangeTicker"])
    _expect(raw.iloc[0, -1] == "STJ", "St James's Place's exchange ticker is STJ, not its RIC's root")
    return attrs


def _uk_companies(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["GLEN.L", "SMT.L", "HICL.L"], f.UK_COMPANY_FIELDS)
    out = raw.rename(columns={"Instrument": "ric", **f.UK_COMPANY_COLUMNS}).set_index("ric")
    _expect(out.loc["GLEN.L", "incorporated"] == "JE", "Glencore incorporated in Jersey")
    _expect(out.loc["SMT.L", "trbc_industry"] == f.INVESTMENT_TRUST_INDUSTRY, "Scottish Mortgage an investment trust")
    _expect(out.loc["HICL.L", "trbc_industry"] == f.CLOSED_END_FUND_INDUSTRY, "HICL a closed-end fund")
    _expect(out["permid"].notna().all(), "PermIDs")
    return out


def _uk_dividends(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["SHEL.L"], f.DIVIDEND_CURRENCY_FIELDS, {"SDate": "2024-01-01", "EDate": "2024-12-31"})
    _expect(set(raw["Currency"].dropna()) == {"GBP"}, f"Shell's London dividends in {set(raw['Currency'])}")
    return raw


def _uk_first_reported(c: LsegClient) -> pd.DataFrame:
    item = ["TR.F.TotRevenue.periodenddate", "TR.F.TotRevenue", "TR.F.NetIncAfterMinIntr"]
    window = {"SDate": "2013-01-01", "EDate": "2015-12-31"}  # a period is in the window by its announcement
    halves = c.get_data(["TSCO.L"], item, {**window, **f.UK_STATEMENT_PARAMS})
    years = c.get_data(["TSCO.L"], item, {**window, **f.UK_YEARLY_PARAMS})
    restated = c.get_data(["TSCO.L"], item, {**window, **f.UK_YEARLY_PARAMS, "ReportingState": "Rsdt"})
    revenue = halves.columns[2]
    h = halves.set_index(pd.to_datetime(halves["Period End Date"]))[revenue].astype(float)
    y = years.set_index(pd.to_datetime(years["Period End Date"]))
    fy = pd.Timestamp("2015-02-28")
    _expect(abs(h.loc["2014-08-23"] + h.loc[fy] - _value(y.loc[fy, revenue])) < 1e6, "two halves make the year")
    net = years.columns[3]
    orig = _value(y.loc["2013-02-23", net])
    rsdt = _value(restated.set_index(pd.to_datetime(restated["Period End Date"])).loc["2013-02-23", net])
    _expect(orig != rsdt, f"Tesco's FY2013 net income as first reported ({orig:,.0f}) equals its restated one")
    return halves


def _uk_estimates(c: LsegClient) -> pd.DataFrame:
    fields_ = ["TR.EPSMean", "TR.EPSMean.calcdate"]
    months = {"SDate": "2015-01-01", "EDate": "2015-03-31", "Frq": "M", "Period": "FY1"}
    own = c.get_data(["SHEL.L"], fields_, months)
    gbp = c.get_data(["SHEL.L"], fields_, {**months, "Curn": "GBP"})
    rate = _value(own.iloc[0, 1]) / _value(gbp.iloc[0, 1])
    _expect(1.4 < rate < 1.6, f"dollars per pound {rate:.3f} in January 2015 (that month's rate is ~1.51)")
    return gbp


def _uk_levels(c: LsegClient) -> pd.DataFrame:
    bars = c.get_history(list(f.UK_LEVELS.values()), ["TRDPRC_1"], "2005-01-04", "2005-01-07")
    _expect(set(bars["Instrument"]) == set(f.UK_LEVELS.values()), "total-return levels from 2005")
    return bars


def probe_uk(client: LsegClient | None = None) -> pd.DataFrame:
    """What a London (FTSE UK) load relies on, one small request each: ``[dataset, ok, rows, detail]``.

    Each try checks a fact recorded in ``fields`` (London section) - not only that rows came back - so a change at LSEG
    shows here before a load is built on it. Nothing is stored; ~20 requests.
    """
    c = client or LsegClient()
    tries: list[tuple[str, Any]] = [
        ("members: FTSE 100 / 250 / SmallCap since 2000", lambda: _uk_members(c)),
        ("official closes (live and retired)", lambda: _uk_closes(c)),
        ("prices in pence", lambda: _uk_currency(c)),
        ("codes: ISIN, SEDOL, exchange ticker", lambda: _uk_codes(c)),
        ("company: PermID, incorporation, closed-end funds", lambda: _uk_companies(c)),
        ("dividends in pounds", lambda: _uk_dividends(c)),
        ("half-years as first reported", lambda: _uk_first_reported(c)),
        ("estimates in pounds at each month's rate", lambda: _uk_estimates(c)),
        ("total-return levels", lambda: _uk_levels(c)),
    ]
    return _with_allowance(c, tries)


#: A live share and a retired one (HDFC Ltd, merged into HDFC Bank in July 2023).
IN_PROBE_RICS = ["RELI.NS", "HDFC.NS^G23"]


def _in_listed(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data([f.IN_SCREEN], f.IN_SCREEN_FIELDS)
    shares = norm.nse_shares(raw)
    _expect(len(raw) >= 3000, f"the screen lists {len(raw)} NSE RICs")
    _expect(len(shares) >= 3000, f"{len(shares)} of them ordinary shares")
    kinds = set(raw.loc[raw["Instrument"].isin(shares["ric"]), "Instrument Type Code"].dropna())
    _expect({"ORD", "FULLPAID"} <= kinds, f"ordinary shares typed {sorted(kinds)[:6]}")
    return shares


def _in_delisted(c: LsegClient) -> pd.DataFrame:
    raw = c.search(
        f.IN_SEARCH_VIEW, f.IN_SEARCH_SELECT, f.IN_SEARCH_FILTER.format(lo="2023-01-01", hi="2024-01-01"), 500
    )
    _expect(len(raw) < 500, f"a year's retired shares fill a search ({len(raw)} rows): futures are back in it")
    shares = norm.delisted_shares(raw)
    _expect("HDFC.NS^G23" in set(shares["ric"]), "HDFC Ltd (retired July 2023) among the retired shares")
    _expect("HDFCau.NS^G23" not in set(shares["ric"]), "an auction book taken for a share line")
    return shares


def _in_isin_names_its_ric(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["INE001A01036"], ["TR.RIC"])
    _expect(len(raw) == 1 and raw.iloc[0, -1] == "HDFC.NS^G23", f"HDFC's ISIN names {raw.iloc[:, -1].tolist()}")
    return raw


def _in_codes(c: LsegClient) -> pd.DataFrame:
    attrs = norm.instruments(c.get_data(IN_PROBE_RICS, f.INSTRUMENT_FIELDS)).set_index("ric")
    _expect(attrs.loc["RELI.NS", "ticker"] == "RELIANCE", f"Reliance's NSE symbol {attrs.loc['RELI.NS', 'ticker']}")
    _expect(attrs["isin"].notna().all() and attrs["cusip"].isna().all(), "ISINs and no CUSIPs")
    _expect(attrs.loc["RELI.NS", "sedol"] is not None, "Reliance's SEDOL")
    _expect(set(attrs["currency"]) == {"INR"}, f"priced in {set(attrs['currency'])}")
    return attrs


def _in_isin_history(c: LsegClient) -> pd.DataFrame:
    days = {"SDate": START, "EDate": dt.date.today().isoformat()}
    held = norm.isin_history(c.get_data(["ASPN.NS"], f.ISIN_HISTORY_FIELDS, days))
    _expect(held["isin"].tolist() == ["INE021A01018", "INE021A01026"], f"Asian Paints' ISINs {held['isin'].tolist()}")
    _expect(held["valid_from"].iloc[-1] == pd.Timestamp("2013-07-29"), "its ISIN changed on 2013-07-29")
    return held


def _in_companies(c: LsegClient) -> pd.DataFrame:
    out = norm.companies(c.get_data(IN_PROBE_RICS, f.UK_COMPANY_FIELDS)).set_index("ric")
    _expect(out["permid"].notna().all(), "PermIDs")
    _expect(set(out["incorporated"]) == {"IN"}, f"incorporated in {set(out['incorporated'])}")
    sectors = norm.classification(c.get_data(IN_PROBE_RICS, f.CLASSIFICATION_FIELDS)).set_index("ric")
    _expect(sectors["sector"].notna().all(), "a sector for a live and a retired share")
    return out


def _in_closes(c: LsegClient) -> pd.DataFrame:
    bars = c.get_history(IN_PROBE_RICS, [*f.IN_HISTORY_FIELDS, "TRDPRC_1"], "2006-03-01", "2006-03-07")
    _expect(set(bars["Instrument"]) == set(IN_PROBE_RICS), "official closes of a live and a retired RIC")
    _expect(bars["OFF_CLOSE"].notna().all(), "OFF_CLOSE blank")
    last = bars["TRDPRC_1"] if "TRDPRC_1" in bars.columns else pd.Series(dtype=float)
    _expect(last.isna().all(), "TRDPRC_1 answers for India: the last trade could be asked")
    return bars


def _in_adjusted_closes(c: LsegClient) -> pd.DataFrame:
    """``TR.PriceClose`` is adjusted for India even unadjusted - but equals the official close after the last change."""

    def daily(rics_: list[str], lo: str, hi: str) -> pd.DataFrame:
        raw = c.get_data(rics_, f.DAILY_FIELDS, {"SDate": lo, "EDate": hi, **f.DAILY_PARAMS})
        return norm.daily_prices(raw, lo, hi)[["ric", "trade_date", "close"]]

    def official(rics_: list[str], lo: str, hi: str) -> pd.DataFrame:
        return norm.price_bars(c.get_history(rics_, f.IN_HISTORY_FIELDS, lo, hi))[["ric", "trade_date", "close"]]

    old = daily(["RELI.NS"], "2000-01-03", "2000-01-05").merge(
        official(["RELI.NS"], "2000-01-03", "2000-01-05"), on=["ric", "trade_date"], suffixes=("", "_official")
    )
    _expect(not old.empty, "Reliance's closes of January 2000")
    ratio = float((old["close"] / old["close_official"]).median())
    _expect(ratio < 0.2, f"TR.PriceClose of 2000 is {ratio:.3f} of the official close: no longer adjusted")
    pair = ["RELI.NS", "INFY.NS"]  # after their last capital changes (Reliance's bonus of 2024-10-28)
    agreeing = norm.closes_agree(daily(pair, "2025-11-03", "2025-11-14"), official(pair, "2025-11-03", "2025-11-14"))
    _expect(agreeing == set(pair), f"after the last capital change TR.PriceClose equals OFF_CLOSE only for {agreeing}")
    return old


def _in_dividends(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["RELI.NS"], f.DIVIDEND_CURRENCY_FIELDS, {"SDate": "2023-01-01", "EDate": "2024-12-31"})
    out = norm.dividends(raw)
    _expect(len(out) >= 2 and set(out["currency"]) == {"INR"}, f"Reliance's dividends in {set(out['currency'])}")
    return out


def _in_bonus_issues(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["RELI.NS"], f.UK_CAPITAL_CHANGE_FIELDS, {"SDate": "2017-01-01", "EDate": "2024-12-31"})
    closes = pd.concat(
        [
            norm.price_bars(c.get_history(["RELI.NS"], ["OFF_CLOSE"], lo, hi))
            for lo, hi in (("2017-09-01", "2017-09-12"), ("2024-10-22", "2024-10-31"))
        ]
    )[["ric", "trade_date", "close"]]
    changes = norm.capital_changes(
        raw, closes, columns=f.UK_CAPITAL_CHANGE_COLUMNS, confirm_share=IN.split_confirm_share
    )
    bonus = changes[(changes["action_type"] == "split") & changes["verified"]]
    found = {(d.date().isoformat(), round(float(r), 3)) for d, r in zip(bonus["ex_date"], bonus["ratio"], strict=True)}
    expected = {("2017-09-07", 2.0), ("2024-10-28", 2.0)}
    _expect(expected <= found, f"Reliance's 1:1 bonus issues, confirmed by the price: {sorted(found)}")
    return changes


def _in_counts(c: LsegClient) -> pd.DataFrame:
    window = {"SDate": "2017-06-01", "EDate": "2017-12-31", **f.MONTHLY}
    counts = norm.share_counts(
        c.get_data(IN_PROBE_RICS, f.SHARES_FIELDS, window), c.get_data(IN_PROBE_RICS, f.FREE_FLOAT_FIELDS, window)
    )
    kinds = counts.groupby("ric")["kind"].nunique()
    _expect(len(kinds) == 2 and (kinds == 2).all(), "counts and floats of a live and a retired RIC")
    own = counts[(counts["ric"] == "RELI.NS") & (counts["kind"] == "outstanding")].set_index("as_of_date")["shares"]
    doubled = float(own.loc["2017-09"].iloc[0] / own.loc["2017-08"].iloc[0])
    _expect(1.9 < doubled < 2.1, f"Reliance's count after the 2017 bonus x{doubled:.2f}")
    return counts


def _in_company_values(c: LsegClient) -> pd.DataFrame:
    """The screen ranks by ``TR.CompanyMarketCap``: it must be the official close times the line's own count."""
    window = {"SDate": "2017-08-01", "EDate": "2017-10-31", **f.MONTHLY}
    values = norm.company_values(c.get_data(IN_PROBE_RICS, f.IN_CAP_FIELDS, window))
    counts = norm.share_counts(c.get_data(IN_PROBE_RICS, f.SHARES_FIELDS, window), pd.DataFrame())
    closes = norm.price_bars(c.get_history(IN_PROBE_RICS, ["OFF_CLOSE"], "2017-08-01", "2017-10-31"))
    built = closes.rename(columns={"trade_date": "as_of_date"}).merge(counts, on=["ric", "as_of_date"])
    both = values.merge(built.assign(own=built["close"] * built["shares"]), on=["ric", "as_of_date"])
    _expect(both["ric"].nunique() == 2, "company values of a live and a retired RIC on a count's day")
    worst = float((both["value"] / both["own"] - 1).abs().max())
    _expect(worst < 0.03, f"TR.CompanyMarketCap differs from close x own count by {worst:.1%}")
    return both


def _in_first_reported(c: LsegClient) -> pd.DataFrame:
    item = ["TR.F.TotRevenue.periodenddate", "TR.F.TotRevenue", "TR.F.NetIncAfterMinIntr"]
    window = {"SDate": "2014-01-01", "EDate": "2016-12-31"}
    quarters = c.get_data(["RELI.NS"], item, {**window, **f.IN_STATEMENT_PARAMS})
    years = c.get_data(["RELI.NS"], item, {**window, **f.IN_YEARLY_PARAMS})
    restated = c.get_data(["RELI.NS"], item, {**window, **f.IN_YEARLY_PARAMS, "ReportingState": "Rsdt"})
    net = quarters.columns[3]

    def by_end(frame: pd.DataFrame) -> pd.Series:
        return frame.set_index(pd.to_datetime(frame["Period End Date"]))[net].astype(float)

    q, y, r = by_end(quarters), by_end(years), by_end(restated)
    fy2015 = float(q.loc["2014-04-01":"2015-03-31"].sum())
    _expect(len(q.loc["2014-04-01":"2015-03-31"]) == 4, "Reliance's four quarters of FY2015, the fourth too")
    _expect(abs(fy2015 / y.loc["2015-03-31"] - 1) < 0.005, "the quarters as first reported add up to the year")
    _expect(y.loc["2016-03-31"] != r.loc["2016-03-31"], "FY2016 as first reported equals its restatement")
    return quarters


def _in_estimates(c: LsegClient) -> pd.DataFrame:
    fields_ = ["TR.EPSMean", "TR.EPSMean.calcdate"]
    months = {"SDate": "2015-01-01", "EDate": "2015-03-31", "Frq": "M", "Period": "FY1"}
    own = c.get_data(["RELI.NS"], fields_, months)
    inr = c.get_data(["RELI.NS"], fields_, {**months, "Curn": "INR"})
    ratio = _value(own.iloc[0, 1]) / _value(inr.iloc[0, 1])
    _expect(abs(ratio - 1) < 1e-6, f"Reliance's EPS consensus in rupees is {ratio:.4f} of its own")
    return inr


def _in_levels(c: LsegClient) -> pd.DataFrame:
    levels = list(f.IN_LEVELS.values())
    # lseg-data pads a RIC without data with blank rows on the others' days: a level answered is one with a close
    bars = norm.price_bars(c.get_history(levels, ["TRDPRC_1"], "2006-01-02", "2006-01-06"))
    answered = set(bars["ric"])
    _expect(answered == set(levels) - {".NIMI150"}, f"levels of 2006 answered for {sorted(answered)}")
    rate = norm.fx_bars(c.get_history(["INR="], f.FX_HISTORY_FIELDS, "2000-01-03", "2000-01-07"), {"INR=": False})
    _expect(not rate.empty and 1 / 60 < rate["close"].iloc[0] < 1 / 30, "a rupee in dollars in January 2000")
    return bars


def _in_no_members(c: LsegClient) -> pd.DataFrame:
    raw = c.get_data(["0#.NIFTY500"], f.SNAPSHOT_FIELDS)
    _expect(raw.empty, f"LSEG lists {len(raw)} Nifty 500 members: India's universe could follow the index")
    return pd.DataFrame({"members": [0]})


def probe_in(client: LsegClient | None = None) -> pd.DataFrame:
    """What an India (NSE) load relies on, one small request each: ``[dataset, ok, rows, detail]``.

    Each try checks a fact recorded in ``fields`` (India section), so a change at LSEG shows here before a load is built
    on it. Nothing is stored; ~40 requests. The last try passes when LSEG has *no* Nifty membership - the reason the
    universe is derived (:func:`~equity_research.ingest.membership.rank_segments`).
    """
    c = client or LsegClient()
    tries: list[tuple[str, Any]] = [
        ("listed shares: the NSE screen", lambda: _in_listed(c)),
        ("delisted shares: the search", lambda: _in_delisted(c)),
        ("an ISIN names its retired RIC", lambda: _in_isin_names_its_ric(c)),
        ("codes: ISIN, SEDOL, NSE symbol, rupees", lambda: _in_codes(c)),
        ("ISINs dated through a face-value split", lambda: _in_isin_history(c)),
        ("companies: PermID, incorporation, sector", lambda: _in_companies(c)),
        ("official closes (live and retired)", lambda: _in_closes(c)),
        ("prices, one whole window", lambda: _whole_window(c, "RELI.NS", f.IN_HISTORY_FIELDS, 2009, 0.92)),
        ("TR.PriceClose: adjusted, then equal to the official close", lambda: _in_adjusted_closes(c)),
        ("dividends in rupees", lambda: _in_dividends(c)),
        ("bonus issues confirmed by the price", lambda: _in_bonus_issues(c)),
        ("share counts and free float", lambda: _in_counts(c)),
        ("company value = official close x own count", lambda: _in_company_values(c)),
        ("quarters as first reported add up to the year", lambda: _in_first_reported(c)),
        ("estimates in rupees", lambda: _in_estimates(c)),
        ("index levels and the rupee", lambda: _in_levels(c)),
        ("no Nifty membership (the universe is derived)", lambda: _in_no_members(c)),
    ]
    return _with_allowance(c, tries)
