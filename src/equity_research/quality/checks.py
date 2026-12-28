"""Data-quality checks, recorded in ``ops.check_result`` and used as gates.

    results = run_checks(engine, CORE_CHECKS, run_id=run.run_id)
    gate(results)                       # raises if any check failed: nothing downstream runs on bad data

A check measures one number with SQL and compares it with a warning and a failure threshold.
"""

from __future__ import annotations

from equity_research.ingest.reference import IN_RULE, NSE_INDEX, NSE_SIZE
from research_core.data.quality import NEVER, Check

#: India's exchanges, as an SQL list
IN_EXCHANGES = "'XNSE', 'XBOM'"

#: A trading day is one on which at least half the index members have a price: a vendor's index levels on an
#: exchange holiday (Refinitiv prints some) must not count every stock as missing that day.
#: Counted by sets, never member-day by member-day (tens of millions of them): the members on a day are a running
#: total of joins less leaves, the priced ones a join of the bars (one per listing and day, whichever vendors priced
#: it) with the spells, per index and only then per country, carried through the running total in one pass (the
#: spells joined to their indices first, or the priced counts joined back to the running total, and Azure's plan ran
#: for hours instead of seconds). Each
#: country's indices count on their own trading days - the days some of its members were priced: a London bank
#: holiday is not a day New York's shares went unpriced, nor Thanksgiving one London's did.
_MEMBER_DAYS_CTE = """
WITH bars AS (SELECT DISTINCT listing_id, trade_date FROM equity.price_bar),
priced_in AS (
    SELECT m.index_id, b.trade_date, COUNT(*) AS priced FROM bars b
    JOIN equity.index_membership m ON m.listing_id = b.listing_id AND b.trade_date >= m.start_date
         AND (m.end_date IS NULL OR b.trade_date < m.end_date)
    GROUP BY m.index_id, b.trade_date
),
priced AS (
    SELECT COALESCE(d.country, '') AS country, p.trade_date, SUM(p.priced) AS priced
    FROM priced_in p JOIN equity.index_definition d ON d.index_id = p.index_id
    GROUP BY COALESCE(d.country, ''), p.trade_date
),
moves AS (
    SELECT COALESCE(d.country, '') AS country, m.start_date AS day, 1 AS n
    FROM equity.index_membership m JOIN equity.index_definition d ON d.index_id = m.index_id
    UNION ALL SELECT COALESCE(d.country, ''), m.end_date, -1
    FROM equity.index_membership m JOIN equity.index_definition d ON d.index_id = m.index_id
    WHERE m.end_date IS NOT NULL
),
calendar AS (
    SELECT country, day, SUM(n) AS n, SUM(priced) AS priced, MAX(traded) AS traded
    FROM (
        SELECT country, day, n, 0 AS priced, 0 AS traded FROM moves
        UNION ALL SELECT country, trade_date, 0, priced, 1 FROM priced
    ) x
    GROUP BY country, day
),
running AS (
    SELECT country, day, traded, priced,
           SUM(n) OVER (PARTITION BY country ORDER BY day ROWS UNBOUNDED PRECEDING) AS members
    FROM calendar
),
by_day AS (SELECT country, day AS trade_date, members, priced FROM running WHERE traded = 1 AND members > 0),
trading_days AS (SELECT country, trade_date, members, priced FROM by_day WHERE priced >= 0.5 * members)
"""
MEMBER_DAYS = _MEMBER_DAYS_CTE + "SELECT CAST(SUM(priced) AS FLOAT) / NULLIF(SUM(members), 0) FROM trading_days"
#: every universe benchmark priced on every trading day of its country from its first price on (reporting needs it).
#: Hash joins only: left to choose, Azure loops over the benchmarks and counts the trading days again for each.
BENCHMARK_DAYS = (
    _MEMBER_DAYS_CTE
    + """,
benchmark_country AS (
    SELECT u.benchmark_listing_id AS listing_id, MIN(COALESCE(d.country, '')) AS country
    FROM equity.universe u JOIN equity.universe_component c ON c.universe_id = u.universe_id
    JOIN equity.index_definition d ON d.index_id = c.index_id
    WHERE u.benchmark_listing_id IS NOT NULL GROUP BY u.benchmark_listing_id
),
benchmark_bars AS (
    SELECT DISTINCT b.listing_id, b.country, p.trade_date
    FROM benchmark_country b JOIN equity.price_bar p ON p.listing_id = b.listing_id
),
benchmarks AS (
    SELECT listing_id, country, MIN(trade_date) AS first_day FROM benchmark_bars GROUP BY listing_id, country
),
expected AS (
    SELECT b.listing_id, t.trade_date FROM trading_days t
    JOIN benchmarks b ON b.country = t.country AND t.trade_date >= b.first_day
)
SELECT AVG(CASE WHEN x.trade_date IS NULL THEN 0.0 ELSE 1.0 END) FROM expected e
LEFT JOIN benchmark_bars x ON x.listing_id = e.listing_id AND x.trade_date = e.trade_date
OPTION (HASH JOIN)
"""
)

#: A share's price moving 2.5x or more in a day, up or down, that no split or spin-off explains: a missed split or
#: a bad price far more often than a real move. Equities only (index levels do not split).
_JUMPS = """
WITH p AS (
    SELECT b.listing_id, b.vendor_id, b.trade_date, b.[close], b.currency,
           LAG(b.[close]) OVER (PARTITION BY b.listing_id, b.vendor_id ORDER BY b.trade_date) AS prev_close,
           LAG(b.currency) OVER (PARTITION BY b.listing_id, b.vendor_id ORDER BY b.trade_date) AS prev_currency
    FROM equity.price_bar b
    JOIN core.listing l ON l.listing_id = b.listing_id AND l.instrument_type IN ('equity', 'fund')
),
r AS (
    SELECT listing_id, vendor_id, ex_date, EXP(SUM(LOG(ratio))) AS ratio FROM equity.corporate_action
    WHERE action_type IN ('split', 'spinoff') AND ratio > 0 GROUP BY listing_id, vendor_id, ex_date
),
jumps AS (
    SELECT p.listing_id, p.vendor_id, p.trade_date, p.prev_close, p.[close], r.ratio
    FROM p LEFT JOIN r ON r.listing_id = p.listing_id AND r.vendor_id = p.vendor_id AND r.ex_date = p.trade_date
    WHERE p.prev_close > 0 AND p.[close] > 0 AND ABS(LOG(p.[close] * COALESCE(r.ratio, 1.0) / p.prev_close)) > LOG(2.5)
      AND COALESCE(p.currency, '') = COALESCE(p.prev_currency, '')  -- a change of quote currency explains its move
)
"""
#: An index member's price halving in a day (a fall of 1.8x to 2.5x - below the 2.5x of the jumps above) with no
#: split or spin-off within 5 days, where something else says the shares changed: a sibling share line of the company
#: starting to trade in the 30 days before it or the 5 after (a new class handed to holders: Alphabet's class C of
#: 2014, Under Armour's of 2016 - trading "when issued" a week or two before), or the line's own count of shares
#: rising 1.7x or more across it (a missed split: C.H. Robinson's 2-for-1 of 2005). Research books such a day as a
#: loss of half the holding. A real collapse with new shares issued shows up too (Guaranty Financial, 2008).
_SUSPECT_HALVINGS = """
WITH p AS (
    SELECT b.listing_id, b.vendor_id, b.trade_date, b.[close],
           LAG(b.[close]) OVER (PARTITION BY b.listing_id, b.vendor_id ORDER BY b.trade_date) AS prev_close
    FROM equity.price_bar b
    JOIN core.listing l ON l.listing_id = b.listing_id AND l.instrument_type = 'equity'
),
halved AS (
    SELECT p.listing_id, p.vendor_id, p.trade_date, p.prev_close, p.[close], l.issuer_id
    FROM p JOIN core.listing l ON l.listing_id = p.listing_id
    WHERE p.[close] > 0 AND p.prev_close / p.[close] BETWEEN 1.8 AND 2.5
      AND EXISTS (SELECT 1 FROM equity.index_membership m WHERE m.listing_id = p.listing_id
                  AND p.trade_date >= m.start_date AND (m.end_date IS NULL OR p.trade_date < m.end_date))
      AND NOT EXISTS (SELECT 1 FROM equity.corporate_action a WHERE a.listing_id = p.listing_id
                      AND a.action_type IN ('split', 'spinoff') AND ABS(DATEDIFF(day, a.ex_date, p.trade_date)) <= 5)
),
first_px AS (SELECT listing_id, MIN(trade_date) AS first_trade FROM equity.price_bar GROUP BY listing_id),
suspect AS (
    SELECT h.*, sib.listing_id AS new_line_id, cb.shares AS shares_before, ca.shares AS shares_after
    FROM halved h
    OUTER APPLY (SELECT TOP 1 s.listing_id FROM core.listing s JOIN first_px f ON f.listing_id = s.listing_id
                 WHERE s.issuer_id = h.issuer_id AND s.listing_id <> h.listing_id
                   AND f.first_trade BETWEEN DATEADD(day, -30, h.trade_date) AND DATEADD(day, 5, h.trade_date)) sib
    OUTER APPLY (SELECT TOP 1 c.shares FROM equity.share_count c WHERE c.listing_id = h.listing_id
                   AND c.kind = 'outstanding' AND c.as_of_date < DATEADD(day, -3, h.trade_date)
                   AND c.as_of_date >= DATEADD(day, -100, h.trade_date) ORDER BY c.as_of_date DESC) cb
    OUTER APPLY (SELECT TOP 1 c.shares FROM equity.share_count c WHERE c.listing_id = h.listing_id
                   AND c.kind = 'outstanding' AND c.as_of_date > DATEADD(day, 3, h.trade_date)
                   AND c.as_of_date <= DATEADD(day, 100, h.trade_date) ORDER BY c.as_of_date) ca
    WHERE sib.listing_id IS NOT NULL OR ca.shares >= 1.7 * cb.shares
)
"""
#: A member (now or in the past) whose prices stop more than 45 days before its membership does: a leaver the
#: vendor's event list missed, or a listing whose prices are missing.
_MEMBERS_AFTER_LAST_PRICE = """
WITH last_px AS (SELECT listing_id, MAX(trade_date) AS last_day FROM equity.price_bar GROUP BY listing_id),
newest AS (SELECT MAX(trade_date) AS d FROM equity.price_bar),
stale AS (
    SELECT m.index_id, m.listing_id, m.start_date, m.end_date, p.last_day
    FROM equity.index_membership m CROSS JOIN newest n LEFT JOIN last_px p ON p.listing_id = m.listing_id
    WHERE p.last_day IS NULL OR p.last_day < DATEADD(day, -45, COALESCE(m.end_date, n.d))
)
"""

#: An Indian share line keeps one live code: a renamed one's old code is retired (``^`` and its month). Two live ones on
#: a listing are two companies LSEG's ISIN history confuses (National Standard under Protean eGov until 2026-12-27:
#: each refresh wrote the prices of whichever was asked last).
_IN_TWO_CODES = """
WITH joined AS (
    SELECT i.entity_id AS listing_id, MIN(i.value) AS one_code, MAX(i.value) AS another
    FROM core.identifier i JOIN core.listing l ON l.listing_id = i.entity_id
    WHERE i.entity_type = 'listing' AND i.id_type = 'RIC' AND i.value NOT LIKE '%^%' AND l.exchange_mic = 'XNSE'
    GROUP BY i.entity_id HAVING COUNT(DISTINCT i.value) > 1
)
"""

#: What an order would need right and a load can leave wrong: a share trading today has one RIC and one ISIN in use, an
#: exchange, and the currency of its last price.
_WRONG_FACTS = """
WITH live AS (
    SELECT l.listing_id, l.name, l.exchange_mic, l.currency FROM core.listing l
    WHERE l.instrument_type IN ('equity', 'fund') AND l.delisted_on IS NULL
      AND EXISTS (SELECT 1 FROM core.identifier i WHERE i.entity_type = 'listing' AND i.entity_id = l.listing_id
                  AND i.id_type = 'RIC' AND CHARINDEX('^', i.value) = 0)
),
wrong AS (
    SELECT v.listing_id, v.name, CONCAT('two ', i.id_type, 's') COLLATE DATABASE_DEFAULT AS fault,
           (MIN(i.value) + ', ' + MAX(i.value)) COLLATE DATABASE_DEFAULT AS found
    FROM live v JOIN core.identifier i ON i.entity_type = 'listing' AND i.entity_id = v.listing_id
    WHERE i.id_type IN ('RIC', 'ISIN') AND i.valid_to IS NULL AND CHARINDEX('^', i.value) = 0
    GROUP BY v.listing_id, v.name, i.id_type HAVING COUNT(DISTINCT i.value) > 1
    UNION ALL SELECT listing_id, name, 'no exchange', NULL FROM live WHERE exchange_mic IS NULL
    UNION ALL SELECT v.listing_id, v.name, 'not the currency of its last price', CONCAT(v.currency, ', ', p.currency)
    FROM live v
    CROSS APPLY (SELECT TOP 1 b.currency FROM equity.price_bar b WHERE b.listing_id = v.listing_id
                 AND b.vendor_id = 1 ORDER BY b.trade_date DESC) p
    WHERE COALESCE(v.currency, '') <> COALESCE(p.currency, '')
)
"""

#: Companies with accounts and no share: the share was given another company, and with it lost these accounts.
_ACCOUNTS_APART = (
    "SELECT c.issuer_id FROM core.issuer c WHERE EXISTS (SELECT 1 FROM equity.financial_fact f "
    "WHERE f.issuer_id = c.issuer_id) AND NOT EXISTS (SELECT 1 FROM core.listing l WHERE l.issuer_id = c.issuer_id)"
)

#: LSEG respells a RIC when its share leaves the market (``AES.N`` -> ``AES.N^L26``). Where the new spelling is another
#: listing than the one that held the RIC when it was stored, one share is recorded twice: the index memberships are on
#: the new listing, the prices on the old (26 US and London shares until 2026-12-27). The spelling's letter is the month
#: (A = January), its digits the year; one retired before the RIC was stored, or stored beside it, is another share.
_RETIRED_APART = """
WITH codes AS (
    SELECT entity_id AS listing_id, value, loaded_at FROM core.identifier
    WHERE entity_type = 'listing' AND id_type = 'RIC'
),
ended AS (
    SELECT listing_id, value, loaded_at, LEFT(value, CHARINDEX('^', value + '^') - 1) AS live,
           EOMONTH(TRY_CONVERT(DATE, CONCAT(CASE WHEN RIGHT(value, 2) < '70' THEN '20' ELSE '19' END, RIGHT(value, 2),
                   RIGHT(CONCAT('0', ASCII(UPPER(SUBSTRING(value, CHARINDEX('^', value) + 1, 1))) - 64), 2), '01'), 112)
           ) AS month_end
    FROM codes WHERE value LIKE '%^[A-La-l][0-9][0-9]'
),
apart AS (
    SELECT c.listing_id, c.value AS code, e.listing_id AS retired_listing, e.value AS retired_code
    FROM ended e JOIN codes c ON c.value = e.live AND c.listing_id <> e.listing_id
    WHERE e.month_end >= CAST(c.loaded_at AS DATE) AND CAST(e.loaded_at AS DATE) > CAST(c.loaded_at AS DATE)
)
"""

#: ``cut_short``: index members whose stored prices begin where a refresh began. A refresh asks for a few weeks by
#: ``get_data`` (its description names an ``SDate``), a build and a joiner's first load for whole histories (``start``):
#: a first bar a refresh wrote within days of the day it asked from is not where the share's prices begin, but where we
#: began to ask. Until 2026-12-27 every share that joined a US or London index after the build was loaded so (19 by
#: then), without the year of prices momentum needs; the next refresh asks for what is missing.
CUT_SHORT = """
WITH members AS (SELECT DISTINCT listing_id FROM equity.index_membership WHERE end_date IS NULL),
firsts AS (
    SELECT m.listing_id, MIN(b.trade_date) AS first_bar
    FROM members m JOIN equity.price_bar b ON b.listing_id = m.listing_id GROUP BY m.listing_id
),
cut_short AS (
    SELECT DISTINCT f.listing_id, f.first_bar
    FROM firsts f JOIN equity.price_bar b ON b.listing_id = f.listing_id AND b.trade_date = f.first_bar
    JOIN ingest.batch i ON i.batch_id = b.batch_id
    WHERE i.source LIKE 'lseg:prices:%"SDate": "%' AND f.first_bar <= DATEADD(
        day, 5, TRY_CONVERT(DATE, SUBSTRING(i.source, CHARINDEX('"SDate": "', i.source) + 10, 10)))
)
"""

#: India's shares trade within daily price bands (2 % to 20 %; shares with derivatives have none, but seldom move
#: further): a day an Indian share moved by more than a quarter either way, that no split or spin-off explains, is a
#: missed bonus issue far more often than a real move. A 1:1 bonus halves the price - within the 2.5x of the jumps
#: above, and a 1:2 bonus (x0.67) within the halvings too.
_IN_MOVES = f"""
WITH p AS (
    SELECT b.listing_id, b.vendor_id, b.trade_date, b.[close],
           LAG(b.[close]) OVER (PARTITION BY b.listing_id, b.vendor_id ORDER BY b.trade_date) AS prev_close
    FROM equity.price_bar b
    JOIN core.listing l ON l.listing_id = b.listing_id AND l.instrument_type = 'equity'
     AND l.exchange_mic IN ({IN_EXCHANGES})
),
r AS (
    SELECT listing_id, vendor_id, ex_date, EXP(SUM(LOG(ratio))) AS ratio FROM equity.corporate_action
    WHERE action_type IN ('split', 'spinoff') AND ratio > 0 GROUP BY listing_id, vendor_id, ex_date
),
m AS (
    SELECT p.listing_id, p.vendor_id, p.trade_date, p.prev_close, p.[close], r.ratio,
           p.[close] * COALESCE(r.ratio, 1.0) / p.prev_close AS move
    FROM p LEFT JOIN r ON r.listing_id = p.listing_id AND r.vendor_id = p.vendor_id AND r.ex_date = p.trade_date
    WHERE p.prev_close > 0 AND p.[close] > 0
),
moves AS (SELECT * FROM m WHERE move > 1.25 OR move < 0.75)
"""
#: India's derived indices hold their sizes (``reference.IN_RULE``: 100 / 150 / 250) on the first of every month from
#: 2002 (LSEG's NSE history begins in 2000, and the rule needs half a year of prices), or from their first month if
#: later (a trial's): a month a segment is more than 2 % off means prices or counts are missing for shares the rule
#: would have taken (``assign_segments`` fills each segment to its size wherever enough shares are eligible). The Nifty
#: 500 as we hold it (``reference.NSE_SIZE``) too, once ``eqr load-nse`` has run: a month more than 2 % short has
#: members we hold no listing for (January - September 2002: 469-484 held, the rest companies LSEG lacks, gone by
#: 2003; research starts in 2004).
_IN_SIZES = (
    """
WITH sizes(code, size) AS (SELECT * FROM (VALUES """
    + ", ".join(f"('{code}', {size})" for code, size in (*IN_RULE.segments, (NSE_INDEX, NSE_SIZE)))
    + """) v(code, size)),
spells AS (
    SELECT s.code, s.size, m.listing_id, m.start_date, m.end_date FROM equity.index_membership m
    JOIN equity.index_definition x ON x.index_id = m.index_id JOIN sizes s ON s.code = x.code
),
n AS (SELECT a.v + 10 * b.v + 100 * c.v AS i FROM (VALUES (0),(1),(2),(3),(4),(5),(6),(7),(8),(9)) a(v)
      CROSS JOIN (VALUES (0),(1),(2),(3),(4),(5),(6),(7),(8),(9)) b(v) CROSS JOIN (VALUES (0),(1),(2),(3),(4)) c(v)),
first_month AS (
    SELECT CASE WHEN MIN(start_date) > '2002-01-01' THEN DATEFROMPARTS(YEAR(MIN(start_date)), MONTH(MIN(start_date)), 1)
                ELSE CAST('2002-01-01' AS DATE) END AS d FROM spells
),
newest AS (  -- the latest spells are open: the months run to India's newest price
    SELECT MAX(b.trade_date) AS d FROM equity.price_bar b JOIN core.listing l ON l.listing_id = b.listing_id
    WHERE l.instrument_type = 'equity' AND l.exchange_mic IN ("""
    + IN_EXCHANGES
    + """)
),
months AS (
    SELECT DATEADD(month, n.i, f.d) AS d FROM n CROSS JOIN first_month f CROSS JOIN newest w
    WHERE DATEADD(month, n.i, f.d) <= w.d
),
counted AS (
    SELECT s.code, s.size, m.d, (SELECT COUNT(*) FROM spells p WHERE p.code = s.code AND p.start_date <= m.d
                                 AND (p.end_date IS NULL OR p.end_date > m.d)) AS members
    FROM sizes s CROSS JOIN months m
    WHERE s.code <> '"""
    + NSE_INDEX
    + """' OR EXISTS (SELECT 1 FROM spells p WHERE p.code = s.code)  -- the Nifty 500 once NSE's files are loaded
),
missized AS (SELECT * FROM counted WHERE ABS(members - size) > 0.02 * size)
"""
)

#: The canonical tables whose every row names the raw batch it came from.
PROVENANCED = (
    "core.listing",
    "core.identifier",
    "equity.index_membership",
    "equity.classification",
    "equity.price_bar",
    "equity.corporate_action",
    "equity.share_count",
    "equity.financial_fact",
    "equity.estimate",
    "equity.estimate_revision",
    "equity.estimate_actual",
    "equity.document",
    "equity.text_measure",
)
_OVERLAPPING_SPELLS = """
WITH overlaps AS (
    SELECT a.index_id, a.listing_id, a.vendor_id, a.start_date, a.end_date, b.start_date AS next_start
    FROM equity.index_membership a JOIN equity.index_membership b
      ON a.index_id = b.index_id AND a.listing_id = b.listing_id AND a.vendor_id = b.vendor_id
     AND a.start_date < b.start_date AND COALESCE(a.end_date, '9999-12-31') > b.start_date
)
"""
#: A universe's indices never share a member (S&P 500 / 400 / 600, FTSE 100 / 250 / SmallCap, India's 100 / 150 / 250,
#: the Nifty 500's tiers): a listing in two at once is a replay's inferred date left standing
#: (``ingest.membership.disjoint`` settles them on the next universe replay). Two universes may share members (India's
#: 500 and the Nifty 500 are two views of one market).
_IN_TWO_INDICES = """
WITH spells AS (
    SELECT m.index_id, m.listing_id, m.vendor_id, m.start_date, m.end_date
    FROM equity.index_membership m
),
together AS (
    SELECT DISTINCT a.index_id AS one, b.index_id AS other FROM equity.universe_component a
    JOIN equity.universe_component b ON b.universe_id = a.universe_id AND a.index_id < b.index_id
),
twice AS (
    SELECT a.listing_id, a.vendor_id, a.index_id, a.start_date, a.end_date, b.index_id AS other_index_id,
           b.start_date AS other_start, b.end_date AS other_end
    FROM spells a JOIN together t ON t.one = a.index_id JOIN spells b
      ON a.listing_id = b.listing_id AND a.vendor_id = b.vendor_id AND b.index_id = t.other
     AND a.start_date < COALESCE(b.end_date, '9999-12-31') AND b.start_date < COALESCE(a.end_date, '9999-12-31')
)
"""
_BEFORE_FIRST_TRADE = """
WITH first_px AS (SELECT listing_id, MIN(trade_date) AS first_trade FROM equity.price_bar GROUP BY listing_id),
early AS (
    SELECT m.index_id, m.listing_id, m.vendor_id, m.start_date, f.first_trade
    FROM equity.index_membership m JOIN first_px f ON f.listing_id = m.listing_id
    WHERE m.start_date < DATEADD(day, -7, f.first_trade)
)
"""


CORE_CHECKS: tuple[Check, ...] = (
    Check(
        "member_day_price_coverage", MEMBER_DAYS, warn=0.999, fail=0.99, describe="share of member-days with a price"
    ),
    Check(
        "benchmark_day_coverage",
        BENCHMARK_DAYS,
        warn=0.999,
        fail=0.5,  # reporting only (betas and returns come from the members' prices): a gap warns, it does not stop
        describe="share of trading days each universe benchmark has a level, from its first one",
    ),
    Check(
        "unexplained_price_jumps",
        _JUMPS + "SELECT CAST(COUNT(*) AS FLOAT) FROM jumps",
        warn=0,
        fail=NEVER,  # some moves are real (a bankruptcy, a buyout): each one is looked at, none stops a load
        higher_is_better=False,
        describe="days a share moved 2.5x or more that no split or spin-off explains",
        examples=_JUMPS + "SELECT TOP 50 j.*, l.name FROM jumps j JOIN core.listing l ON l.listing_id = j.listing_id "
        "ORDER BY ABS(LOG(j.[close] * COALESCE(j.ratio, 1.0) / j.prev_close)) DESC",
    ),
    Check(
        "suspect_halvings",
        _SUSPECT_HALVINGS + "SELECT CAST(COUNT(*) AS FLOAT) FROM suspect",
        warn=0,
        fail=NEVER,  # some are real (a collapse with new shares issued): each one is looked at, none stops a load
        higher_is_better=False,
        describe="days a member's price halved, unexplained, as a new share line began or its share count doubled",
        examples=_SUSPECT_HALVINGS + "SELECT TOP 50 s.*, l.name FROM suspect s "
        "JOIN core.listing l ON l.listing_id = s.listing_id ORDER BY s.trade_date",
    ),
    Check(
        "members_after_last_price",
        _MEMBERS_AFTER_LAST_PRICE + "SELECT CAST(COUNT(*) AS FLOAT) FROM stale",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="membership spells that go on more than 45 days after the listing's last price (a missed leaver)",
        examples=_MEMBERS_AFTER_LAST_PRICE
        + "SELECT TOP 50 d.code, s.*, l.name FROM stale s JOIN core.listing l ON l.listing_id = s.listing_id "
        "JOIN equity.index_definition d ON d.index_id = s.index_id ORDER BY s.last_day",
    ),
    Check(
        "equity_listings_without_issuer",
        "SELECT CAST(COUNT(*) AS FLOAT) FROM core.listing WHERE instrument_type = 'equity' AND issuer_id IS NULL",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="equity listings no company is attached to",
    ),
    Check(
        "accounts_without_a_share",
        f"SELECT CAST(COUNT(*) AS FLOAT) FROM ({_ACCOUNTS_APART}) a",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="companies with accounts and no share: a refresh gave the share another company, and the backtests "
        "no longer see these accounts",
        examples=f"SELECT TOP 50 i.issuer_id, i.name, i.loaded_at FROM ({_ACCOUNTS_APART}) a "
        "JOIN core.issuer i ON i.issuer_id = a.issuer_id ORDER BY i.issuer_id",
    ),
    Check(
        "facts_published_before_period_end",
        "SELECT CAST(COUNT(*) AS FLOAT) FROM equity.financial_fact WHERE period_end > CAST(published_at AS DATE)",
        warn=0,
        fail=0,
        higher_is_better=False,
        describe="financial facts about a period that had not ended when they were published (impossible: bad data)",
        examples="SELECT TOP 50 f.*, i.name FROM equity.financial_fact f "
        "JOIN core.issuer i ON i.issuer_id = f.issuer_id "
        "WHERE f.period_end > CAST(f.published_at AS DATE) ORDER BY f.period_end DESC",
    ),
    Check(
        "overlapping_membership_spells",
        _OVERLAPPING_SPELLS + "SELECT CAST(COUNT(*) AS FLOAT) FROM overlaps",
        warn=0,
        fail=0,  # a share counted twice in an index: weights and member counts would be wrong
        higher_is_better=False,
        describe="membership spells of one listing in one index (one vendor) that overlap",
        examples=_OVERLAPPING_SPELLS + "SELECT TOP 50 o.*, l.name FROM overlaps o "
        "JOIN core.listing l ON l.listing_id = o.listing_id",
    ),
    Check(
        "members_of_two_indices",
        _IN_TWO_INDICES + "SELECT CAST(COUNT(*) AS FLOAT) FROM twice",
        warn=0,
        fail=NEVER,  # the next universe replay settles them; until then each is looked at
        higher_is_better=False,
        describe="spells of one listing in two of a universe's indices at once (they never share a member)",
        examples=_IN_TWO_INDICES + "SELECT TOP 50 t.*, l.name FROM twice t "
        "JOIN core.listing l ON l.listing_id = t.listing_id ORDER BY t.start_date",
    ),
    Check(
        "members_before_first_trade",
        _BEFORE_FIRST_TRADE + "SELECT CAST(COUNT(*) AS FLOAT) FROM early",
        warn=0,
        fail=NEVER,  # the next universe replay clips them; until then each is looked at
        higher_is_better=False,
        describe="membership spells starting over a week before the listing's first price (a join the vendor missed)",
        examples=_BEFORE_FIRST_TRADE + "SELECT TOP 50 e.*, l.name FROM early e "
        "JOIN core.listing l ON l.listing_id = e.listing_id ORDER BY e.first_trade DESC",
    ),
    Check(
        "bars_outside_their_range",
        "SELECT CAST(COUNT(*) AS FLOAT) FROM equity.price_bar WHERE high < low "
        "OR [close] > high * 1.0001 OR [close] < low * 0.9999",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="daily bars whose close lies outside their own high / low (a vendor mixing two days)",
    ),
    Check(
        "rows_without_provenance",
        "SELECT "
        + " + ".join(f"(SELECT CAST(COUNT(*) AS FLOAT) FROM {t} WHERE batch_id IS NULL)" for t in PROVENANCED),
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="canonical rows that do not name the raw batch they came from",
    ),
    Check(
        "issuers_with_cik_without_facts",
        """SELECT COALESCE(CAST(SUM(CASE WHEN f.issuer_id IS NULL THEN 1 ELSE 0 END) AS FLOAT) / NULLIF(COUNT(*), 0), 0)
           FROM core.identifier i
           LEFT JOIN (SELECT DISTINCT issuer_id FROM equity.financial_fact) f ON f.issuer_id = i.entity_id
           WHERE i.entity_type = 'issuer' AND i.id_type = 'CIK'""",
        warn=0.10,
        fail=0.50,
        higher_is_better=False,
        describe="matched companies with no financial statements loaded (none matched, as in London: nothing missing)",
    ),
    Check(
        "annual_reports_without_text_measures",
        # by document (its address), not by batch: the SEC's site adds a script line of its own to a page, another each
        # time, so a report downloaded again (its file was gone) is a second batch - its measures stay under the first
        """SELECT COALESCE(CAST(SUM(1 - measured) AS FLOAT) / NULLIF(COUNT(*), 0), 0)
           FROM (SELECT b.source, MAX(CASE WHEN m.batch_id IS NULL THEN 0 ELSE 1 END) AS measured
                 FROM ingest.batch b
                 LEFT JOIN (SELECT DISTINCT batch_id FROM equity.text_measure) m ON m.batch_id = b.batch_id
                 WHERE b.dataset = 'annual_report'
                 GROUP BY b.source) d""",
        warn=0.01,
        fail=0.10,
        higher_is_better=False,
        describe="landed 10-K documents with no text measures (a load stopped between landing and measuring)",
    ),
    Check(
        "in_unexplained_moves",
        _IN_MOVES + "SELECT CAST(COUNT(*) AS FLOAT) FROM moves",
        warn=0,
        fail=NEVER,  # some are real (a fraud's collapse, a share with derivatives): each is looked at
        higher_is_better=False,
        describe="days an Indian share moved more than 25 % that no split or spin-off explains (a missed bonus)",
        examples=_IN_MOVES
        + "SELECT TOP 50 v.*, l.name FROM moves v JOIN core.listing l ON l.listing_id = v.listing_id "
        "ORDER BY ABS(LOG(v.move)) DESC",
    ),
    Check(
        "retired_shares_recorded_twice",
        _RETIRED_APART + "SELECT CAST(COUNT(*) AS FLOAT) FROM apart",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="shares that left the market whose retired code is a second listing: the backtests lose their history",
        examples=_RETIRED_APART
        + "SELECT TOP 50 a.*, l.name FROM apart a JOIN core.listing l ON l.listing_id = a.listing_id "
        "ORDER BY a.listing_id",
    ),
    Check(
        "joiners_without_history",
        CUT_SHORT + "SELECT CAST(COUNT(*) AS FLOAT) FROM cut_short",
        warn=0,
        fail=NEVER,  # the next refresh puts it right
        higher_is_better=False,
        describe="index members whose prices begin where a refresh began: no momentum until they have a year of them",
        examples=CUT_SHORT
        + "SELECT TOP 50 c.*, l.name FROM cut_short c JOIN core.listing l ON l.listing_id = c.listing_id "
        "ORDER BY c.listing_id",
    ),
    Check(
        "wrong_listing_facts",
        _WRONG_FACTS + "SELECT CAST(COUNT(*) AS FLOAT) FROM wrong",
        warn=0,
        fail=NEVER,  # research reads none of them (a price carries its own currency); an order would
        higher_is_better=False,
        describe="shares trading today with two current RICs or ISINs, no exchange, or not the currency of their price",
        examples=_WRONG_FACTS + "SELECT TOP 50 * FROM wrong ORDER BY fault, listing_id",
    ),
    Check(
        "in_two_live_codes",
        _IN_TWO_CODES + "SELECT CAST(COUNT(*) AS FLOAT) FROM joined",
        warn=0,
        fail=NEVER,
        higher_is_better=False,
        describe="Indian shares holding two codes LSEG has not retired: two companies stored as one listing",
        examples=_IN_TWO_CODES
        + "SELECT TOP 50 v.*, l.name FROM joined v JOIN core.listing l ON l.listing_id = v.listing_id "
        "ORDER BY v.listing_id",
    ),
    Check(
        "in_universe_size",
        _IN_SIZES + "SELECT CAST(COUNT(*) AS FLOAT) FROM missized",
        warn=0,
        fail=NEVER,  # one gate stops every market's refresh: India's shortfall is looked at, it stops none of them
        higher_is_better=False,
        describe="months from 2002 (or India's first) an Indian index (100 / 150 / 250; the Nifty 500 as we hold it)"
        " was more than 2 % off its size",
        examples=_IN_SIZES + "SELECT TOP 50 * FROM missized ORDER BY d DESC",
    ),
)


def by_name(name: str) -> Check:
    """A core check by its name."""
    return next(c for c in CORE_CHECKS if c.name == name)
