# QuantResearch - architecture

A vendor-neutral platform for point-in-time research and backtesting, built for one to a few researchers: a shared
core and one package per asset class, mirrored in the database by one schema each. Equities are built in full and
bond indices from their constituents; this document describes both.
This document records the decisions and the reasons for them; the code follows it.

## 1. Principles

1. **Vendor neutrality.** Research code never sees a vendor. Vendors are adapters that land raw data and normalise it
   into one canonical model; swapping or adding a vendor touches only `ingest/vendors/<vendor>/`.
2. **Never fetch twice.** Every vendor response is landed unchanged in the raw zone (immutable, with a batch record)
   before it is normalised. Fixing a mapping or a formula re-normalises from the raw zone - it never re-downloads.
3. **Store facts, derive the rest.** The database holds what vendors report: unadjusted prices, corporate actions,
   accounting items as reported, index membership events. Adjusted prices, total returns, TTM figures and ratios are
   computed when read, at the decision date - one formula, applied to any vendor.
4. **Two clocks on every fact.** `published_at` - when the world could know it (filing / announcement / trade date);
   `loaded_at` - when we knew it. A backtest decision at time *t* sees only facts published before *t*; a replay
   "as known on day *k*" also requires `loaded_at <= k`.
5. **Company and listing are different things.** Accounts belong to an **issuer** (one CIK, one set of statements);
   prices belong to a **listing** (GOOG and GOOGL, BRK.A and BRK.B). Identifiers (ticker, RIC, CUSIP, ISIN, CIK)
   live in one history table with validity dates - a reused ticker is two rows, never a merged company.
6. **Functional core, imperative shell.** Normalisation, identity matching, panel building, factors, weighting and
   backtesting are pure functions over DataFrames, unit-tested without a database or network. I/O lives at the edges
   (vendor clients, raw store, repositories, cache).
7. **Gates between steps.** Each pipeline step ends with data-quality checks (coverage, freshness, plausibility); a
   failed gate stops everything downstream instead of letting it run on partial data.
8. **Research discipline is enforced, not advised.** Every backtest run is registered (config hash, code version,
   data snapshot, results), so the number of trials is known; a hold-out date fence must be opened explicitly.
9. **Typed, linted, tested.** `mypy --strict`, `ruff`, `pytest`; a change is done when all three pass.

## 2. Storage

| Layer | Technology | Holds | Why |
|---|---|---|---|
| **System of record** | Azure SQL Database (serverless, free offer, 32 GB) | reference data, canonical facts, ingest batches, ops, research run registry, later live trading | shared by several people from anywhere, transactional, roles per person, no server to run |
| **Raw zone** | files: Parquet (tabular) or the original JSON / zip, under `data/<azure|local>/<database>/raw/<vendor>/<dataset>/` | every vendor response, unchanged, with the request that produced it | immutable source for re-normalisation; a load resumes by reading back requests already answered. The database keeps a copy of every file but the SEC's (`ingest.raw_file`) |
| **Research cache** | Parquet + DuckDB per researcher, under `data/<azure|local>/<database>/cache/<asset class>/` | a local, incrementally synced copy of the canonical tables | backtests read millions of rows; local columnar reads are fast and cost no cloud compute |

The raw zone and the cache belong to one database (the folder is named after it), so two databases never mix
files. Both folders can be made again from the database alone: the cache by `eqr sync-cache`, and a raw file the folder
lacks is written back, its sha256 checked, when its batch is asked for. So a database (or its backup) and the source
are enough to run the research and to go on loading. Only the SEC's files are not in it - 13 GB, twice the rest, and
free to download again (`raw_store.FILE_ONLY_VENDORS`): a load that needs one that is gone downloads it. A database is
built and verified locally (SQL Server Express), then copied to Azure table by table with
every id unchanged (`eqr copy-database`, which checks rows and a checksum per table on both sides), or restored on
another SQL Server from a backup. There are two of the same name since 2026-12-24, `quant_research` on Azure and on
the local server, and `EQR_DB_TARGET` says which one a program uses. A load goes to one of them only, so the two
drift apart from the first load on.

Free-tier compute (100k vCore-seconds a month) is spent on loads and syncs, not on research reads. A load that
downloads for hours (the SEC's 10-Ks) stages its files and lands them in short write phases, each under the writer
lock, so the serverless database can pause in between.

Research results kept in the artifact store are keyed by the cache's **data version** - the latest `loaded_at` it has
synced. Filing text (`equity.document`, `equity.text_measure`) has a version of its own (`artifacts.SEPARATE_TABLES`):
loading it does not make every price- and accounts-based result stale, and research that reads it keys its results
by both versions.

## 3. Data model (SQL Server, Azure SQL)

The database is laid out as the code is. `research_core` owns four schemas; each asset-class package owns one, named
after it, and declares all its tables there. A table moves only with the code that owns it.

| Schema | Owner | Holds |
|---|---|---|
| `core` | `research_core` | the asset classes, vendors and security master: issuers, listings, identifiers, and what a listing can be and how it can be identified |
| `ingest`, `ops` | `research_core` | the raw files landed; job runs and quality checks |
| `research` | `research_core` | the run registry and the strategies' rule sets, each row naming its asset class |
| `equity` | `equity_research` | sectors, indices, universes, prices, corporate actions, share counts, filings, accounting facts, filing text, analysts' estimates |
| `fixed_income` | `fixed_income_research` | bond indices, their levels and constituents, bond analytics, the provider's issuer classification |

So a database user separates the asset classes by schema - `equity.index_definition` and
`fixed_income.index_definition` are the two kinds of index, `equity.price_bar` and `fixed_income.bond_analytics`
their facts - and, in the shared tables, by a column: a run's or a rule set's `asset_class`, a listing's
`instrument_type` (whose row in `core.instrument_type` names its asset class). Schemas also carry permissions (section 6).

How the code keeps the two the same: each asset-class package registers its schema module under the entry point
`research_core.asset_classes` (`pyproject.toml`, the asset class's name = its schema's name);
`schema.load_asset_classes()` imports them all and refuses a table outside its package's schema, so whatever walks the
whole database - the migrations, `copy-database`, an issuer merge - sees every asset class whichever command runs it.
`tests/unit/test_database_layout.py` checks the ownership, `tests/integration/test_migrations.py` that a migrated
database differs from the declarations in nothing. Each asset class's research cache and artifacts have a folder of
their own too: `data/<azure|local>/<database>/cache/<asset class>/`, `data/<azure|local>/<database>/research/<asset class>/`.

### `core` - who is who, shared by every asset class
| Table | Key | Notes |
|---|---|---|
| `asset_class` | `asset_class` | the asset classes (`equity`, `fixed_income`): each is a package and a schema of the same name |
| `instrument_type` | `instrument_type` | what a listing can be, and the asset class that loads and studies it: equity, etf, fund (a closed-end fund, a UK investment trust: an index member, but research leaves it out) and index (an equity index's level) are the equity research's; bond the fixed income research's; fx (one unit of a currency priced in US dollars: an exchange rate) belongs to none - every asset class may convert with it |
| `id_type` | `id_type` | the kinds of code an issuer or listing is known by, each described |
| `vendor` | `vendor_id` | the data sellers with fixed small ids (1 refinitiv / LSEG, 2 sec, 3 yahoo, 4 financedatabase, 5 norgate, 6 tiingo, 7 simfin, 8 sraf - Notre Dame's Loughran-McDonald dictionary, 9 repository - corrections this repository states itself, 10 ice - its bond indices' constituent files, 11 fred - their official levels, 12 nse - NSE Indices' own files of the Nifty 500), used by every other table and the same in every database |
| `issuer` | `issuer_id` | a company (or another issuer: a bond's):  name, `domicile_country` (where it is run - not where its shares trade, which is the listing's exchange), `incorporation_country` (where it is registered: UK stamp duty follows it) |
| `listing` | `listing_id` | one tradable line - a share class, an index level, an exchange rate, a bond: the same security whatever it was called (every RIC it had is an identifier: a ticker change does not split its history): `issuer_id` (none for an index level or an exchange rate), share class, exchange (MIC), `currency` (what it is priced in: `USD`, `GBX`, later `USDT`), `instrument_type` (one of `core.instrument_type`), `listed_on`, `delisted_on` |
| `identifier` | `identifier_id`; unique (`id_type`, `value`, `valid_from`, `market`) | (`entity_type` issuer / listing, `entity_id`, `id_type` - one of `core.id_type`: TICKER / RIC / CUSIP / ISIN / CIK / SEDOL / FIGI / PERMID / YAHOO / NORGATE / SIMFIN / ICE, `value`, `valid_from`, `valid_to`, `market`, `vendor_id` that told us); insert-only - a code held by another entity is reported, never moved. A ticker names a share only among one country's exchanges (London's AAL is Anglo American, Nasdaq's American Airlines), so its `market` (`US`, `GB`, `IN`, from its listing's exchange) is part of the key; other codes are the same everywhere (`''`). A vendor's tickers match only listings on that vendor's markets |

The reference rows - asset classes, vendors, instrument types, identifier codes - are written by the migrations, alike
in every database (`schema.SEEDED`: a copy compares them, never copies them).

### `equity` - shares (`equity_research/data/schema.py`)
| Table | Key | Notes |
|---|---|---|
| `classification` | (`issuer_id`, `vendor_id`, `scheme`, `valid_from`) | a company's sector / industry group / industry / sub-industry per vendor and scheme (GICS), with the dates each held; a change closes the old row and opens a new one, so history builds from the day it was first recorded |
| `index_definition` | `index_id` | an index (our codes SP500 / SP400 / SP600, FTSE100 / FTSE250 / FTSESC; IN100 / INMID150 / INSMALL250 - India's, by our own rule; NIFTY500 - NSE's list - and N500LARGE / N500MID / N500SMALL, its members by our rank, for their costs): name, provider, currency, the listing carrying its level |
| `index_membership` | (`index_id`, `listing_id`, `start_date`) | point-in-time intervals; `end_date` exclusive; `vendor_id` |
| `universe`, `universe_component` | | a research universe = indices x segment (cost, borrow) and a benchmark; defined in `ingest/reference.py` |
| `price_bar` | (`listing_id`, `vendor_id`, `trade_date`) | **unadjusted** open / high / low / close, volume, currency |
| `corporate_action` | (`listing_id`, `vendor_id`, `action_type`, `ex_date`) | cash dividend (amount), split (ratio), spin-off; `published_at` when known |
| `share_count` | (`listing_id`, `vendor_id`, `kind`, `as_of_date`) | shares per share class: `outstanding`, and `float` (the part that trades - what index weights use) |
| `filing` | (`issuer_id`, `vendor_id`, `filing_ref`) | each report: form, period end, fiscal year / period, `published_at` |
| `financial_fact` | (`issuer_id`, `vendor_id`, `item`, `period_type`, `period_end`, `published_at`) | canonical accounting items: `period_type` Q (3-month flow), YTD, FY (fiscal-year flow), I (balance at an instant). SEC facts are as first reported, each restatement a new row with a later `published_at`; LSEG facts are its quarterly figures dated by their first announcement; SimFin facts are its latest figures, dated by their first publication where the SEC's first report has the same value, else by when SimFin last re-dated them (usually a year later). Every vendor goes through the same ratio code, which is how they are compared |
| `estimate` | (`listing_id`, `vendor_id`, `measure`, `period`, `as_of_date`) | analysts' consensus (I/B/E/S, through LSEG) as it stood at each month end: mean, median, standard deviation, number of estimates and the fiscal year's end, for EPS, revenue, EBIT, dividends and cash flow per share and ROE, FY1-FY3. Per listing - a per-share forecast belongs to a share class; per-share figures in the shares of their own date (LSEG restates them for every later split; the loader undoes that with LSEG's splits), so a later split never rewrites them |
| `estimate_revision` | (`listing_id`, `vendor_id`, `measure`, `period`, `as_of_date`) | how many analysts raised and lowered their EPS estimate (FY1, FY2), at each month end, for that day's index members. **Live only**: the vendor answers with the counts of the day it is asked, whatever date is named, so a count is its date's only when loaded within `REVISION_LIVE_DAYS` (31) of it - the loader asks no older month end, research skips the rest (the build of 2026-11-17 asked 2000-2026: 99.6 % equal each listing's latest), and the audit lists them |
| `document` | (`issuer_id`, `vendor_id`, `filing_ref`) | every 10-K, 10-Q and 8-K (and amendment) a company filed since 2003, from its EDGAR index: form, filing date, the period or event date, `published_at` - the instant EDGAR accepted it, when it became public - and an 8-K's item codes (2.02 results, 5.02 an officer leaving, 4.02 a restatement...) |
| `text_measure` | (`issuer_id`, `vendor_id`, `filing_ref`, `section`, `measure`) | what research reads of an annual report's text, which stays in the raw zone (gzip-compressed EDGAR HTML: forty thousand reports would fill the database): word counts by Loughran-McDonald category for the whole report, its MD&A and its risk factors; cosine and Jaccard similarity to the company's previous annual report; FinBERT's tone of sampled MD&A sentences. Each row names its `method` (dictionary edition, model), so a new one re-measures from the raw zone |
| `estimate_actual` | (`listing_id`, `vendor_id`, `measure`, `period_end`) | each fiscal year's reported figure as the analysts' service counts it (comparable to the estimates) and when it was reported |

### `fixed_income` - bonds (`fixed_income_research/data/schema.py`)
| Table | Key | Notes |
|---|---|---|
| `index_definition` | `index_id` | a bond index by its provider's code (`H0A0`): name, provider, currency |
| `index_level` | (`index_id`, `vendor_id`, `as_of_date`) | its official total-return level on each month end (FRED, which serves three years: loaded monthly and kept) |
| `index_constituent` | (`index_id`, `listing_id`, `as_of_date`) | the index after the rebalance of that month end - its members and weights for the month that follows - with the weight a month before, face value and cash |
| `bond_analytics` | (`listing_id`, `vendor_id`, `as_of_date`) | what is true of the bond whatever index holds it: its issuer that month, coupon, maturity, rating, subordination, its four industry levels (ICE classifies each bond), price, accrued interest, spreads (bp), yields (%), durations, convexities, total and excess return over the month just ended (%) |
| `issuer_classification` | (`issuer_id`, `vendor_id`, `as_of_date`) | the provider's four industry levels, country and region of the issuer, month by month (its largest bond's, where its bonds disagree) |

A bond is a `core.listing` (`instrument_type` `bond`) with its ISIN and CUSIP in `core.identifier`; its issuer is ICE's ticker (`id_type` `ICE`), which files a company and its financing subsidiaries together. Bond issuers are not merged with the equity issuers of the same company: a shared ticker is a hint, and merging is an explicit step (`identity.merge_issuers`). A bond that left the index at a rebalance is in no file for its last month (about 2 % of the weight each month): gate `bond_index_weight_leaving_without_return`.

### `ingest`, `ops`, `research`
| Table | Notes |
|---|---|
| `ingest.batch` | one row per landed raw file: `vendor_id`, dataset, request (`source`), path, checksum, rows, `fetched_at`, status |
| `ingest.raw_file` | the file itself, one row per batch (`batch_id`, `content`): every vendor's but the SEC's, and not what was superseded; written in the same transaction as its batch, never read by research |
| `ops.job_run` | one row per pipeline run / step with status, rows, detail; an application lock prevents overlapping writers |
| `ops.check_result` | the outcome of every quality gate |
| `research.run` | every backtest: its `asset_class` (equity, fixed_income), config, config hash, code version, data snapshot (max `loaded_at`), metrics, whether it touched the hold-out |
| `research.rule_set` | a named set of rules one strategy applies together (`gems-2026-11`: QGARP's cleaning limits): its asset class, strategy, description, source and the checksum of its rules |
| `research.strategy_rule` | one rule of a set: its subject (a factor, a composite, `*` for the strategy), its type (`lower_limit`, `upper_limit`, `exclude_financials`, `invert`, `weight`, `threshold`, `setting`) and its value |

### Adding an asset class (crypto, FX, futures, rates...)

The shared tables were shaped so that a new asset class changes none of them:

1. a package `<asset class>_research` importing `research_core` only, with `ASSET_CLASS = "<asset class>"` and its
   tables in `data/schema.py`, all in the schema `<asset class>`, registered under `research_core.asset_classes`;
2. one migration that creates the schema and its tables and inserts its rows: `core.asset_class`, its instrument types
   (`crypto` and `perp`, `future` and `option`...) in `core.instrument_type`, its identifier codes in `core.id_type`,
   its vendors in `core.vendor` (and `VENDORS`);
3. what is specific stays in its schema - contract terms, intraday bars, funding and deposit rates - and what it shares
   is a row of the core: a listing without an issuer, priced in its quote currency (`listing.currency` holds a crypto
   code such as `USDT`), its codes in `core.identifier` (`market` may name a venue where a symbol is unique to one).

**Data two asset classes need moves to `core`, with the code that owns it.** Exchange rates are the first case to
expect: today the equity research alone converts currencies, so the rates of `fx` listings are bars in
`equity.price_bar`, loaded by its LSEG pipeline; when a second asset class needs them, they move to a core table
read through `research_core`.

Every canonical row carries `batch_id` (provenance back to the raw file) and `loaded_at`.

**Strategy rules** are shared through the database and owned by the repository. Each rule set is a file beside
`equity_research/strategies/rules.py`, versioned and tested with the code; `eqr load-rules` writes it to the two tables, and research
reads it from there through the cache - so everyone, and any other tool, applies the same rules. A set is **never
changed once loaded**: a run's registered settings name the set it used, and the loader refuses a file whose rules
differ from the loaded set of the same code (by checksum). A changed rule is a new file under a new code. The tables
are copied whole at each cache sync and do not move the data version.

### Choosing vendors, adding one

* **One place chooses.** `preferences.vendor_preferences()` says which vendor supplies prices, benchmarks, memberships,
  accounts and sectors, in priority order, and which sources a build or refresh runs (each overridable in the
  environment, e.g. `EQR_PRICE_VENDORS`, `EQR_SOURCES`). Research and notebooks read it; none names a vendor.
* **Two vendors never mix silently.** Prices take the first preferred vendor with data per listing and day; each
  index's membership comes from the first preferred vendor that has that index; sectors from the first that classifies
  the company; a company's accounts, on each decision date, from the first preferred vendor that knows its trailing
  net income then (default SEC, then LSEG). Each vendor's figures are built from its own facts, and all of a company's
  figures on one date come from one vendor - so LSEG answers before the SEC's XBRL accounts begin (2009-2011) and
  through the year the SEC's first filings need to build four quarters, and one company's quarters never interleave
  two vendors' figures. (Cutting LSEG at the SEC's first *period end* left most companies without accounts in
  2008-2011: the SEC's first filings report the year before as comparatives, published only years later.) LSEG's
  figures are its latest corrected ones dated by first announcement: for those years a later correction can show
  early.
* **A new vendor** is an adapter (`ingest/vendors/<vendor>/`), a row in `core.vendor` (a migration), an entry in
  `pipelines/sources.py`, and a word in the preferences. Its securities attach to our listings through
  `identity.match_listings` (ISIN, then CUSIP, then ticker on the day; a code two listings hold is flagged, never
  guessed); unmatched ones become new listings.
* **Replacing LSEG with Norgate** is configuration only: `EQR_SOURCES=norgate,yahoo,financedatabase,sec`,
  `EQR_PRICE_VENDORS=norgate`, `EQR_MEMBER_VENDORS=norgate`, `EQR_CLASSIFICATION_VENDORS=norgate,financedatabase` (or
  the same words as the defaults in `preferences.py`). Index levels are found by any vendor's code (`.SPX`, `$SPX`,
  `^GSPC`), so the index definitions and Yahoo's benchmarks attach to whichever listing exists. Norgate has no
  statements: accounts stay with the SEC, or come from SimFin (`EQR_FUNDAMENTALS_VENDOR=simfin`, `simfin` in
  `EQR_SOURCES`).
* **Prices from Tiingo** are configuration too: `tiingo` in `EQR_SOURCES` after the source that creates the listings,
  and first in `EQR_PRICE_VENDORS` to prefer it. Tiingo knows only tickers, so it creates nothing and each listing's
  prices are checked against another vendor's before they are written.
* **API keys** (Tiingo, SimFin) live in the keyring (`equity_research` / `tiingo_api_key`, `simfin_api_key`) or
  `EQR_TIINGO_API_KEY` / `EQR_SIMFIN_API_KEY`; they travel in a request header, never in a URL, so no landed
  batch's `source` holds one.
* **Market values from each share line's own count.** A listing's value is its price times its own outstanding
  count (``equity.share_count``, dated, never restated); a company's value is the sum over its listings. A count from
  the accounts is used only where a listing has none: LSEG's company counts carry today's share basis back in time
  (Alphabet's 2015 count in post-2022 shares, twenty times too many), so a value built from them is wrong for any
  company that has split since.
* **One currency per universe.** A universe is in its indices' currency: the S&P universes in US dollars (LSEG statements
  are requested converted, `Curn=USD`), the FTSE ones in pounds (`Curn=GBP`), India's in rupees (`Curn=INR`). London
  prices are stored as quoted, in
  pence (`GBX` - never `GBp`, which a case-insensitive database reads as pounds), and read as pounds;
  research refuses prices in another currency and leaves out accounting facts in one, saying how many.

### Rules every load keeps (and the gates that check them)

* **One spell per membership.** Spells of one listing in one index never overlap: two codes of one share line (a RIC
  before and after a rename) each bring a spell, and once both name the same listing they are merged
  (`ingest/membership.py`). Gate `overlapping_membership_spells` fails on any.
* **A share that leaves the market keeps its listing.** LSEG respells the RIC of a share that stopped trading
  (`AES.N` -> `AES.N^L26`: December 2026) and gives the new spelling no ISIN for weeks. The listing that held the RIC
  takes the new spelling (`normalize.just_retired`, `LsegLoad._follow_retired`), its ticker ends the day after its last
  trade, and a second listing made for it is folded into it. An earlier holder of the RIC, or a retired one stored
  beside the live one (Supernus beside Indivior, which bought it and took its ticker), is another share. LSEG may have
  no prices under the new spelling at first: a refresh asks for a missing last month until it comes (for 100 days).
  Gate `retired_shares_recorded_twice` lists any left. Until 2026-12-27 each leaver became a new listing: 26 US and
  London shares lost their index history or their prices, about 0.6 % of all member-years.
* **A share keeps its company.** Accounts belong to the company, so a share given another one loses them. LSEG names a
  share's company anew when it reorganises under a holding company or moves abroad (another CUSIP or PermID), and now
  and then answers nothing for a share. A share whose company is known by a code keeps it, and a code nobody has is
  added to that company (`LsegLoad._keep_companies`; the report's `companies_kept` names them). Gate
  `accounts_without_a_share` lists companies left with accounts and no share. Until 2026-12-28 the share moved to a new
  company: Sysco's and IG Group's accounts from before December 2025 were out of the backtests' sight.
* **A share that joins an index is held like the members a build loaded.** A refresh asks everyone for the last weeks,
  and the shares whose first membership began within 100 days of them for all a build would have asked: dividends,
  splits, share counts, statements and estimates from the start (`load_lseg.joiner_rics`, `LsegLoad.asks`). Their
  prices, and those of a share back in an index after years out, are asked once, as histories, by what is missing
  (`LsegLoad._history_missing`). Gate `joiners_without_history` lists members whose prices begin where a refresh began.
  Until 2026-12-27 only India's new shares got their earlier prices: 19 shares that joined a US or London index in
  November and December 2026 had none before 2 November, so no momentum and no trailing dividends.
* **A refresh never replaces a good price with an adjusted one.** LSEG's `get_data` closes, which a refresh asks because
  they cost one request per 50 shares, come adjusted for every split, spin-off and special dividend after their day,
  whatever `Adjusted` says. A share's are taken only where they equal the closes already stored
  (`normalize.closes_agree`); one whose do not is asked by history (a few a month). Capital changes are asked for the
  last year: LSEG's window goes by a day before the ex-date (it seems the announcement's), so a refresh that asked from
  the first of the month never saw Bosch's 1-to-20 split of 2026-12-23, four others nor a spin-off. Until 2026-12-27
  only India's closes were checked: twenty US and London shares had the first half of November overwritten (SiTime's
  417.90 became 139.30), so a split showed as a loss.
* **The open spells are today's member lists.** The replay starts from them, but the events between miss whole reviews:
  of the FTSE review of June 2026 LSEG has none. Today's list wins (`membership.moves_events_miss`), and the move is
  dated by LSEG's member lists of past days (`_MemberLists.day_of`): the first quarterly review whose list shows it,
  between the first of our own landed lists that does and the one before. Each past list is asked once, ever. A member
  since the start that leaves with no event keeps its history from the first list landed. A refresh notes each such move
  (`moves_events_miss`). Until 2026-12-27 seven of 521 London members were no longer in an index, seven were missing
  and twelve stood in the wrong one.
* **A share's codes and currency are today's.** Names and codes are asked again each month; a RIC, ISIN, CUSIP or SEDOL
  that is no longer the share's ends the day the new one took effect, or was first seen
  (`LsegLoad._close_replaced_codes`), and a listing's currency is its latest price's. A RIC that ended is no longer asked
  for prices: it answers with the leftover trades of the exchange the share left (General Motors in New York after its
  move to Nasdaq in November 2026), and each refresh wrote the one over the other. The new RIC joins the listing that
  holds its ISIN (`_follow_moved`), so the share keeps its history. Gate `wrong_listing_facts` lists live
  shares with two current RICs or ISINs, no exchange or another currency.
* **One index of a market at a time.** A market's indices never share a member (S&P 500 / 400 / 600, FTSE 100 / 250 /
  SmallCap), but a replay can leave a listing in two: a leaver with no join event is dated a member since the window
  opened, a joiner with no leave event a member until today - LSEG's London events miss many moves before 2010 (3i in
  both the FTSE 100 and the SmallCap from 2005 to 2009). `ingest/membership.disjoint` keeps what the events and today's
  member lists say and moves the dates the replay inferred to fit them; a move into today's index that no event dates
  (Computacenter, from the FTSE 250 to the 100 some time after 2009) is dated from past lists like the ones above, one
  between two past spells is put halfway, and two contradicting events go to the larger index.
  Gate `members_of_two_indices` lists any left; research's `indices.segments` puts each listing-day in one index too.
* **No member before it traded.** A vendor replaying today's members backwards dates a member with no join event to
  the start of its window (LSEG misses some joins - Arcosa's 2018 spin-off). A spell never starts before the
  listing's first price; gate `members_before_first_trade` lists any left (a listing priced after the replay).
  A build and a refresh replay the members once the prices are in (from the raw zone, no requests), so a new
  listing's first trade and a leaver's last reach its spells in the same run, and a repeat writes nothing.
* **No fact about the future.** A financial fact whose period ends after it was published is a filer's tagging slip
  (debt "at 2041-03-15" in a 2011 10-K) and is dropped; gate `facts_published_before_period_end` fails on any.
* **A bar is consistent or partial.** A close outside its own high / low (LSEG's bars of 2006-10-24 mix two days)
  keeps the close and loses the range; gate `bars_outside_their_range`.
* **Every row names its batch** - the raw file it came from, each row its own when a load read several (one
  instruments batch per bucket of RICs). Lists we keep ourselves (the Yahoo benchmarks, Norgate's index levels) are
  landed like a vendor answer first. Gate `rows_without_provenance`; every batch read is marked `normalized`.
* **Every equity has a company** - by CUSIP, else by its share's ISIN, else (LSEG sends neither) by its own RIC until
  the SEC's CIK joins it to the right one; gate `equity_listings_without_issuer`.
* **A split is what the price says.** Capital changes on one day act together (their factors multiply: Motorola's
  reverse split and spin-off of 2011-01-04); a split the unadjusted price does not confirm within a factor of 2 on its
  day or the next is left out (a phantom "100-for-1" would multiply a day's return a hundredfold) - unless the shares
  outstanding confirm it: they move by the split's inverse (within 10%) from the last monthly count before its day to
  the first after. The count also finds a split LSEG lacks or dates weeks off, at a jump of 2.5x no action explains,
  when its ratio is a whole exchange (n-for-1, 1-for-n, 3-for-2...): Capital & Regional's 1-for-10 of 2020, Grainger's
  5-for-1 of 2005. A crash that met an issue of shares matches the count too but no whole exchange (National City,
  2008), so it stays a crash. A build or refresh replays the actions after the share counts (no requests). Gate
  `unexplained_price_jumps` lists the moves no action explains. LSEG's answer cannot tell a row it repeated from a
  second action of one factor on one day (COEG's 1-for-5 of 2006 came three times; Tech Mahindra's face-value split and
  1:1 bonus of 2015-03-19 came as two 0.5s): a day's distinct factors are taken, unless their full product fits the price
  at least twice as closely (none of the US and London actions changed). India's split must move the price at least half
  its ratio its way (within a factor of 2, a flat day three days on confirmed Tech Mahindra's bonus), the count finds a
  split at a jump of 1.25x (a 1:1 bonus halves the price; NSE's daily band is 20 %), and gate `in_unexplained_moves`
  lists Indian moves beyond 25 % no action explains (a 1:2 bonus LSEG lacks: Motherson Sumi's of 2013-12).
* **A spin-off is reinvested, not lost.** A capital change near 1 that lowers the price (a spin-off, a rights issue:
  stored as `spinoff` with ratio > 1) adjusts prices and returns like a split - the spun-off value is treated as
  reinvested in the parent - but never share counts. Like a split, it is what the price says: placed on the vendor's
  date or one of the two trading days after, whichever the price drops on, and left out when no drop within half its
  size confirms it (LSEG dates many US spin-offs a day early, some London ones days). Ratios below 1 (consolidations
  that come with a special payout) are not applied: the price does not rise by them. The method has a version
  (`panels.RETURNS_VERSION`) in every research artifact's key, so a change to it rebuilds cached results. Gate
  `suspect_halvings` lists the halvings left: a new share class handed out or a missed split.
* **What no vendor recorded, the repository states.** A corporate action every vendor lacks - a new share class
  handed to holders (Alphabet's class C of 2014, Under Armour's of 2016), a split LSEG never had (C.H. Robinson's
  2-for-1 of 2005) - is a row of `ingest/corrections/corporate_actions.csv`, named by RIC and saying what happened.
  `eqr load-corrections` (source `repository`, last in a build or refresh) lands the file in the raw zone and writes it
  to `corporate_action` under vendor 9 `repository`; a distribution's ratio is the holder's value on its ex-date over
  the parent's price, from both lines' closes. Research takes a correction only where the prices' vendor has no split
  or spin-off within 5 days of it, so a vendor that records the event later does not count it twice. A correction
  comes from evidence (`suspect_halvings`, the share counts), never from a rule guessed from prices alone: a new share
  line or a halving is also what a collapse with new shares looks like (Guaranty Financial, 2008).
* **A figure is not known before its period ends** - for any vendor: an LSEG announcement dated before its quarter
  ended belongs to another quarter (LSEG lines announcement dates up by row), so the figure is dated conservatively.
* **A leaver the vendor missed still leaves.** An open membership of a listing that stopped trading ends the day after
  its last trade (Norgate's daily series stop at 1; LSEG's event list misses some S&P 600 leavers).
* **The research cache only gains rows.** A repair that deletes rows in the database (re-deriving facts from the raw
  zone) must be followed by `eqr sync-cache --rebuild <table>`, or the cache keeps the deleted rows.

## 4. Code layout

Three packages under `src/`. `research_core` is shared and imports no asset-class package; `equity_research` holds
everything that knows about shares and imports `research_core` only; `fixed_income_research` does the same for bonds.
Asset-class packages never import one another (`tests/unit/test_dependency_rules.py`). The database follows the same
lines: `research_core`'s schemas, then one per asset class (section 3).

```
src/research_core/         shared by every asset class
  settings.py              configuration (environment variables, then .env, then the keyring), no secrets in code
  charts.py                the notebooks' charts, one consistent style
  data/
    db/                    engine, schema (the schemas core / ingest / ops / research: asset classes, vendors,
                           instrument and identifier types, issuers, listings, identifiers, batches, job runs, check
                           results, the run registry, strategy rules; and the asset classes' registry),
                           upsert (change-only writes),
                           migrate (Alembic from Python), copy (a database copied table by table and proved)
    raw_store.py           the raw zone: land a vendor response, register its batch, keep it in the database, read it
                           back from either, prune
    ops.py                 job runs and the writer lock
    quality.py             a check, its outcome, running checks as gates
    identity.py            vendor identifiers -> issuer / listing (matching rules, conflicts, merges)
    cache.py               the research cache: tables mirrored as Parquet, queried with DuckDB
    artifact_store.py      research results as Parquet with a sidecar, keyed by config, data snapshot and an asset
                           class's method versions
    calendars.py           trading days read off the prices, rebalance dates, the periods in a year
  engine/
    backtest.py            books to daily returns, with costs, borrow fees and buying taxes; a drift band
    portfolio.py           weights: quantile (top and bottom, or every quantile), buffered, by size, capped,
                           beta-neutral
    quantiles.py           whether a score sorts its universe: each quantile a book against the average member, the
                           t-statistic of every step down, the eras its order held; refuses a score that ties many
    tilt.py                a benchmark plus active tilts on a factor risk model: score over specific risk, neutral
                           to chosen factors and beta, bounded per name, scaled to a budget of active risk
    allocation.py          predictions to books: deciles and top-K; equal, inverse-volatility, HRP and mean-variance
                           weights; volatility-target, drawdown and Kelly overlays
    registry.py            the run registry, trial counts, deflated Sharpe and the hold-out fence
    finish.py              a finished backtest measured and registered, the same for every strategy (daily or
                           monthly periods)
  analytics/
    performance/           metrics (CAGR, volatility, Sharpe, drawdown; active measures and their t-statistics, up
                           and down capture),
                           tracking (tracking error, by year), periods (returns and risk over a dashboard's periods),
                           holdings (overlap, active share, concentration, exposures)
    risk/                  statistics (historical VaR and CVaR, bias and Q statistics, Kupiec, conditional moves)
    signals/               labels (forward returns, triple barrier, trend scanning), evaluation (IC and its
                           inference, decay, quantiles and transitions between them, triage), validation
                           (walk-forward folds, purged k-fold)

src/equity_research/       everything that knows about shares
  cli.py                   the `eqr` command, one sub-command per pipeline
  preferences.py           which vendor supplies what, in priority order
  regression.py            the regression check: existing strategies rerun and the risk model rebuilt, against a
                           baseline
  data/
    schema.py              the equity tables: sectors, indices, universes, prices, actions, share counts, filings,
                           facts, filing text, estimates
    cache.py               the research cache's table list; artifacts.py: the artifact store bound to the returns
                           method
    reads.py               the cache reads research loaders share, always in one row order (the same data gives the same
                           book on any database), and the first preferred vendor's row
    panels.py              point-in-time panels: prices (raw, adjusted for splits and spin-offs, total return),
                           membership, accounts as of t
    accounting.py          TTM figures, earnings surprises and items as known on a date (vendor-neutral)
    ratios.py              ratios at decision dates; compare.py checks two vendors' ratios against each other
    sectors.py             the sector a company had on a day
    universe.py            everything a backtest needs for one universe (`UniverseData`)
  ingest/
    vendors/<vendor>/      fetch + normalise for one vendor: refinitiv (LSEG, live), norgate, sec (XBRL facts;
                           filing indexes and the text of annual reports), yahoo, financedatabase, tiingo, simfin,
                           sraf (the Loughran-McDonald dictionary), nse (the Nifty 500's files: parse, resolve,
                           replay)
    countries.py           country names as vendors write them -> ISO codes
    membership.py          membership spells made consistent: overlaps merged, none before the first trade;
                           India's rule (`RankRule`, `rank_segments`, `assign_segments`, `segment_spells`); the
                           Nifty 500's cost tiers (`tier_members`)
    reference.py           our indices and universes (codes, costs, benchmarks); India's rule (`IN_RULE`)
    classification.py      sector history: record what a vendor says today, close what changed
    corrections/           corporate actions no vendor recorded (corporate_actions.csv), stated by the repository;
                           NSE names and symbols no file resolves (nse_names.csv)
  quality/                 the equity data-quality checks used as gates; the audit (architecture rules, fitness)
  pipelines/               sources (the list a build / refresh runs), load_lseg, load_norgate (+ probe),
                           load_benchmarks, load_financedatabase, load_sec, load_tiingo (+ probe), load_simfin
                           (+ probe), load_estimates (+ probe), load_sec_text, load_rules, load_corrections, load_nse,
                           refresh; probe_lseg (what each market's load relies on, asked before it runs), probes (what
                           the probes share)
  strategies/
    factors.py             momentum (plain and residual), value, quality, low volatility, net share issuance,
                           cash-flow yield, accruals, magic formula
    factor_strategy.py     one config -> a registered factor run (long-only or long-short): the factor mix, the
                           construction (quantile, or tilted on the risk model), the benchmark; a book empty on a
                           rebalance date is refused
    construction.py        books on the risk model: the universe by market value plus tilts by a score
    learned_value.py       a learned value score: the book's ratios -> next year's return, fitted walk-forward (and a
                           steadier one: a rank target, shallow trees averaged over seeds)
    garp.py                the S&P 500 GARP strategy rebuilt from its published rules
    qgarp.py               QGARP reconstructed: factors, composites and a QGARP book; qgarp_estimates.py its
                           I/B/E/S factors; qgarp_math.py
    rules.py               strategies' rule sets: their files, checks and checksum, read back through the cache
    runs.py                a registered run rebuilt from its config: its book on a day, its backtest again; a run
                           found by its settings
    quarterly_list.py      the quarter's orders for a small India account: QGARP in 20 names and whole shares
                           (`eqr quarterly-list`); reads the cache only
    markets.py             each strategy of 3.1-3.7 in every market (S&P 1500, FTSE All-Share, India 500): its
                           headline settings unchanged, only the universe chosen; the comparison table and how much
                           of each market the signals cover
  analytics/
    indices.py             rebuild an index (by market value or equally) from its members
    dashboard.py           the stock traits behind a factor dashboard; the default dashboard's factor books
    screen.py              today's ranking of any registered strategy, with the numbers behind it
    strategy_report.py     what notebooks 3.1-3.7 report about a run: its record against its benchmark, its years and
                           eras, its holdings, two versions side by side, the findings in words
    risk/                  risk_styles (BFRE's substyles), risk_data (its inputs), risk_model (exposures, factor
                           returns, covariance, specific risk), portfolio_risk (a portfolio's risk, VaR, stress)
  ml/                      the machine-learning plan: features, model_features, text_features, linear, boosting,
                           deep, latent, autoencoder, causal, ml_strategy, assessment, synthetic; study (the
                           universe, window, folds, inputs and stored models that notebooks 5.1-5.11 share)
  research/                helpers for the notebooks only (inventory, notebook; strategy_notebook: the tables and
                           charts of notebooks 3.1-3.7, one call a cell)

src/fixed_income_research/ bond indices from their constituents (ICE's month-end files)
  cli.py                   the `fir` command: load-ice, reload-ice, load-index-levels, checks, sync-cache
  data/                    schema (the bond tables), cache (its own folder: loading bonds never moves the
                           equity data version), index_data (one index as monthly panels, cut at a date, or as
                           one row per month end and bond for the desk's model), workbooks (the Excel files the
                           notebooks leave for the desk)
  ingest/                  ice (the constituent files -> canonical rows; a weekend month end's file may be dated
                           the Friday before), fred (official index levels),
                           reference (the indices we know)
  pipelines/               load_ice (a folder of files, new ones only, in any order), load_index_levels
  quality/                 the fixed income gates
  analytics/               replication: an index rebuilt from its members, and what it is made of; the leavers'
                           last month given the index's return, so any book is measured as the index is
  strategies/
    factors.py             value (spread over the fitted spread), momentum, size (issuer weight), low risk
                           (maturity and rating), the composite of their percentiles
    factor_strategy.py     one config -> every fifth of every signal backtested monthly against the index, the best
                           fifths registered; the measures, spreads, tilts, point-in-time proof and today's ranking
    factor_model.py        the credit desk's model (its notebook FI_factor.ipynb) over the canonical rows: the four
                           factors on row windows, a composite and regime composites, quintile baskets (1 the best,
                           leavers left out, no costs), analytics, ICs, transitions, the point-in-time proof, a
                           month's audit and the screens; each signal's best bucket run through the engine and
                           registered
    credit_backtest.py     factor_model's signals held as books walked forward through the engine (the best fifth
                           bought, kept inside a buffer, leavers at the index's return, costs), registered; the
                           bridge from factor_model's bucket to the book, break-even costs, exposures, holdings

migrations/                Alembic: one database and one history for every asset class (versions/, from 0001)
tests/                     unit tests (pure, no I/O) and integration tests (database, marked)
notebooks/equity/          parameters, explanations and displays - no logic; numbered folder.position
  1_data_ingestion/        1.1 initial load, 1.2 refresh, 1.3 filing text
  2_index_replication/     2.1 S&P 500, 2.2 FTSE All-Share, 2.3 the Nifty 500 from NSE's own files, beside
                           our India 500 (derived by rule)
  3_investment_strategies/ us/, uk/, india/: 3.1 index tilt (specified before it ran; docs/STRATEGY_REVIEW.md),
                           3.2 multi-factor, 3.3 with earnings surprise, 3.4 GARP, 3.5 QGARP, 3.6 long-short,
                           3.7 multi-factor with learned value, one notebook each per market, 2004 to the end of 2026
                           with no hold-out (markets.full_configs), India's on NSE's Nifty 500 too;
                           strategies_across_markets (3.8): every strategy in every market side by side, then the
                           hold-out; india_500_vs_nifty_500 (3.9): India's seven on both universes side by side
  4_portfolio_analytics/   4.1 factor dashboard, 4.2 risk model, 4.3 stock screen
  5_machine_learning/      docs/ML4T_PLAN.md: 5.1 research protocol, 5.2 features, 5.3 linear models, 5.4 gradient
                           boosting, 5.5 ML strategies, 5.6 strategy assessment, 5.7 latent factors, 5.8 deep
                           learning, 5.9 causal ML, 5.10 text features, 5.11 synthetic markets
notebooks/fixed_income/    1.1 index constituents (load), 2.1 US High Yield (the index rebuilt), 3.1 US High Yield
                           factors (the desk's model: value, momentum, size, low risk and their composites), 3.2
                           those signals as books walked forward (QGARP's rules, costs, against 3.1's numbers)
```

What the shared core assumes about an instrument is little: an integer id (`listing_id`: a share line, a fund, an
index level, an exchange rate, a bond), a return per period, and a number of periods in a year that every annualising
function takes as a keyword. Tables register on one shared metadata when their package's schema module is imported;
each package registers that module as its asset class (entry point `research_core.asset_classes`), so whatever walks
the metadata (the migrations, a database copy, an issuer merge) loads every asset class first.

## 5. Building a database

From an empty database, which `eqr create-database` makes (notebook 1.1, or `eqr build`, or one source at a time:
`eqr load-lseg`, `eqr load-benchmarks`, `eqr load-sec`...):

* `load_lseg --market UK` - London: the FTSE 100 / 250 / SmallCap the same way, with what differs there (checked live,
  `eqr probe-lseg-uk`): official closes (`OFF_CLOSE` - London's last trade is often after the closing auction), in pence;
  tickers from LSEG (London RICs do not spell them: `SJP.L` is STJ); companies by PermID (no CUSIPs), with where they
  are incorporated; closed-end funds as `fund` listings, by their TRBC industry - "UK Investment Trusts" and "Closed End
  Funds" (Guernsey and Jersey funds: HICL, BH Macro, Renewables Infrastructure Group; until 2026-12-24 these 84 were
  typed equity and sat in the research universe); dividends in pounds; statements half-yearly and yearly **as
  first reported** (`TR.F.*`, `ReportingState=Orig`), the first half stored as a six-month year to date and the year as
  reported (not its halves added up) - research builds a half-year's trailing year as last year + this half - last
  year's half. Capital changes are dated by their ex-date (a rights issue's effective date is weeks later). Some
  London lines change the currency they are quoted in (IHG: pence to dollars, 2026) and LSEG's histories do not say:
  each bar's currency is today's quote and, walking back, changes where the price jumps by an exchange rate. Dividends
  are kept as declared (Anglo American's in dollars); daily exchange rates are `fx` listings, and research converts
  prices and dividends into the universe's currency on their day. Each market's requests name only its own RICs, so
  loading London never changes a US request.
  `load_estimates --market UK` asks I/B/E/S in pounds. Sources `refinitiv_uk` and `estimates_uk`, in the default
  `EQR_SOURCES` after New York's (a London refresh: a few hundred requests a day, its I/B/E/S after each month end). LSEG
  lacks some London consolidations or dates them weeks off: the share count confirms most (Capital & Regional's of
  2020); Wolseley's 1-for-10 of 2009 (no counts that year) and Shell's unification of 2005 (0.287 new shares per old,
  no whole exchange) stay among `unexplained_price_jumps`.
* `load_lseg --market IN` - India's NSE (checked live, `eqr probe-lseg-in`). LSEG has no Indian index membership, so
  the universe is derived and stored: step `discover` lands a screen of NSE's ordinary shares (`TR.ExchangeMarketIdCode`
  XNSE, ISINs `INE....01...`), a search of its retired RICs (`EQUITY_QUOTES`, by retirement month: a window that fills
  the search's 10,000 rows is split) and every one's monthly company value (`TR.CompanyMarketCap`, the close times its
  own count); the candidates are those among the 1,200 largest at some month end, asked over their span (from 400 days
  before their first such month to a month after their last). Only candidates are described and priced. Step
  `members` (no requests) ranks each month end's eligible shares by
  `reference.IN_RULE` - traded on 90 % of the last 126 days, among the 1,000 most traded by value, ranked by free-float
  value (full value in a month floats cover under 90 % of them) - into IN100 / INMID150 / INSMALL250 (ranks 1-100,
  101-250, 251-500, the SEBI size classes) with 10 % buffers at each edge; a spell starts the day after the month end.
  The first month ranked is the first whose own counts are known for 90 % of the eligible (a count is used the day
  after its date, and the build's first are dated 2000-01-31: India's indices start 2000-02-29). It
  refuses to write when the smallest member is no larger than the largest company the screen left out (widen
  `candidate_cut`: many Indian shares trade too little to be eligible, so the 500th eligible can sit far down the list -
  1,108th by company value in 2001-2003, against a first cut of 1,000), reads the market's rows 1,000 listings a query
  (SQL Server takes 2,100 parameters a statement), lands the spells (dataset `rule_membership`) and replaces India's rows under vendor 9 `repository`
  (`preferences.members` reads them after LSEG's). Universes IN100 / INMID / INSMALL / IN500 (benchmark the Nifty 500
  total return, `.NIF500TRI`; long-only, costs with the 0.1 % securities transaction tax each way and 1.5 bps stamp
  duty on purchases). What differs from London: official closes (`OFF_CLOSE`; `TRDPRC_1` is empty), in rupees; a
  refresh's `TR.PriceClose` comes adjusted for capital changes after its day, so it is taken only where it equals the
  stored closes, else that RIC gets a history; statements quarterly and yearly as first reported (`FQ`, `Orig`), the
  fourth quarter derived as the year less three; share lines joined by their ISINs' history (a face-value split
  changes the ISIN, often the RIC: Asian Paints, 2013), but never two codes trading today under two ISINs (LSEG's
  history gives National Standard the ISIN of Protean eGov: `normalize.own_isins`, gate `in_two_live_codes`), the
  retired symbol dated over its line's life. NSE opens some
  weekends (Budget day, Diwali's Muhurat session): the audit takes those bars where India's shares and levels all
  traded. Gate `in_universe_size` counts months from 2002 an index was 2 % off its size. Sources `refinitiv_in` and
  `estimates_in`, in the default `EQR_SOURCES` after London's since 2026-12-23 (a refresh: prices, actions and
  rates daily, ~200 requests; discovery, listings, counts, statements, members and I/B/E/S on the first refresh
  after a month end, ~650 more); a trial: `--start --end --candidates 50`.
* `load_nse` (`eqr load-nse`; no LSEG request) - the Nifty 500 as NSE Indices published it, index `NIFTY500` under
  vendor 12 `nse` (migration 0003), beside our rule's IN500, which it leaves as it is. No one sells its history, but
  NSE publishes it in pieces that overlap: the change file `IndexInclExcl.xls` (every inclusion and exclusion by
  company name, August 1998 - September 2020), monthly constituent lists (April 2013 - March 2022, CSV then PDF, a zip
  a month), press releases since June 2020 (reviews, replacements, demergers' temporary dummies), the list CSV (name,
  symbol, ISIN: today's, and the Internet Archive's copies from 2006), and the symbol-change, name-change and
  listed-shares files. Each is landed as downloaded; a month's zip, a release and an archived copy once ever. Step
  `members` (no downloads) resolves each row to one of our companies - by ISIN; by symbol (a dummy's real symbol,
  the ISIN NSE's lists pair it with, our NSE ticker, the symbol-change chain); by name (the name a company had on the
  row's date, from the name-change file - "Bajaj Auto" was Bajaj Holdings' until 2008 - then the symbols NSE paired
  the name with, nearest the row's date first, then one listing's name); else `corrections/nse_names.csv` - replays the
  events in date order, makes each of the 130 complete lists agree on its date (an event within 5 days explains a
  difference), and holds each company's spells on its share line of the time: a face-value split hands it to the new
  line, a second line trading beside the first (LSEG files IDBI Bank's 1999-2005 shares under IDBI) neither takes it
  nor ends it. A name marked "-Old" / "(Erstwhile)" is a company of its own only while its plain namesake is a member
  too. Members we hold no listing for (Tata Motors' DVR line, kept out on purpose; REITs, since September 2026;
  companies LSEG lacks, mostly gone by 2003) keep NSE's key and still count, so the replay's size is checked whole;
  those LSEG lists (the screen, the retired search) are landed as `member_rics`, which `LsegLoad.candidates` reads (and
  marks read; a newer list supersedes an unread one), so the next India load fetches them and the next `members` step
  holds them. The members are then ranked each month end
  by our free-float value into cost tiers N500LARGE / N500MID / N500SMALL (100 / 150 / the rest; vendor `repository`,
  source `nifty500-tiers-v1`), costed as IN100 / INMID150 / INSMALL250; universe NIFTY500 (benchmark `.NIF500TRI`).
  Built 2026-12-24 (on Azure 2026-12-25): 1,773 spells, 10 list differences, a priced listing for 99.8 % of member month ends since 2004.
  NSE's files say "not to be used for any commercial purpose": research only, never redistributed. Not in
  `EQR_SOURCES`: rerun after a review (March and September) or a replacement.
* `load_lseg` - members of the S&P 500 / 400 / 600 since 2000 (today's lists replayed backwards through every joiner
  and leaver; LSEG's S&P 400 history begins 2001-07-20 and its S&P 600's 2001-01-16 - before then the S&P 1500 is the
  S&P 500 alone), listings, codes and sectors, unadjusted daily prices, dividends, splits (confirmed by the price) and
  spin-offs, monthly share counts and float, quarterly statements with their announcement dates, and yearly items
  LSEG answers only one field per request (cash flows, depreciation, inventories, unusual items, bank lines). LSEG allows 10,000
  requests (and 5 GB) a day, reset at midnight; a price history costs one request per RIC (lseg-data asks per
  instrument) and returns up to ~3,000 days, so prices are asked in 11-year windows - three from 1998; a whole US build
  took 7,933 requests (2026-11-15). The client reads the allowance left from Workspace before each call and stops before it runs out;
  every request is landed with its description, so the next run continues.
* `load_norgate` (instead of LSEG, or beside it) - every symbol ever in the S&P 500 / 400 / 600 (Norgate's "current &
  past" watchlists, delisted ones as `TICKER-YYYYMM`), daily membership turned into intervals, unadjusted prices
  recovered from Norgate's split-adjusted ones (`Unadjusted Close` / `Close` is each day's factor; a change in it is a
  split, or a spin-off when small), dividends, the index levels ($SPX, $MID, $SML), today's GICS and domicile. NDU runs
  on this computer, so there is no daily limit. A trial reaches back about two years; `eqr probe-norgate` shows how
  far.
* `load_benchmarks` - index levels and the SPY / RSP funds from Yahoo, filed under the same listing where LSEG or
  Norgate supplies the same index.
* `load_financedatabase` - the open-source FinanceDatabase equities file: ISIN / FIGI / Yahoo codes, the country a
  company is run from (filled only where no other source has one), its own sector labels (scheme `FD`).
* `load_sec` - XBRL company facts, as first reported and as restated: income, balance sheet and cash flows, with
  depreciation, financing flows (dividends, share issues and buybacks, borrowing), unusual items and the bank lines
  (capital ratios as pure numbers). Companies are matched to SEC registrants by
  ticker, by CUSIP, and - where a CUSIP names several registrants - by the name each files under (the bulk file's
  `entityName`). A company's main CIK is the one its ticker or CUSIP names; a CIK matched by name only fills the
  periods before the main one begins - a company that re-registered (Disney 2019, Cigna 2018: a new holding company,
  a new CIK) keeps its earlier accounts, while a subsidiary filing its own accounts for the same years (Duke Energy
  Carolinas, a REIT's operating partnership) adds nothing. Companies sharing a main CIK are merged; a name never
  merges two.
* `load_tiingo` (after the source that creates the listings) - unadjusted daily prices, dividends and splits for every
  listing ever in one of our indices, under its last ticker and only within its life; tickers Tiingo does not list
  (its free supported-tickers file) cost no request. Closes must agree with another vendor's where both exist (median
  within 2%), else the ticker is another company's at Tiingo and nothing is written. A free account allows few
  requests an hour: the load stops at Tiingo's 429 (or `--max-requests`) and the next run continues.
* `load_simfin` (after `load_sec`, whose CIKs it uses) - SimFin's bulk quarterly statements (general, banks,
  insurers) as financial facts, its companies matched by SimFin id, CIK, ISIN or ticker on the day they last
  published; its sector labels under scheme `SF`. US-dollar statements only. SimFin re-dates a quarter whenever a
  later report repeats it, so a figure is dated by its first publication only when the SEC's first report confirms
  it (within 0.5%), else by that later date - run it after `load_sec`. The free plan holds about five years ending
  about a year ago (2020-11 to 2025-09 on 2026-10-24): useful history and a cross-check of the SEC, not current
  accounts. `eqr probe-simfin` shows what the account's plan includes and which codes the companies file carries.

* `load_estimates` (after `load_lseg`, whose listings and splits it uses) - analysts' consensus history, reported
  actuals and revision counts from LSEG (`eqr load-estimates`, `eqr probe-estimates`); ~400 requests from nothing
  (2026-11-15, from 2000: 300 for the consensus, 100 for the actuals - the 1,264 then spent on past revision counts
  are no longer asked), resumable. The consensus answers as a monthly history (one call per group of ~165 RICs, measure and
  period); the revision counts only one date at a time, and only for the latest month end (asked for an older date
  they answer today's counts) - asked as a history they never answer, and lseg-data re-sends
  the request at one request each until the client's runaway guard stops it. It is a source of its own
  (`estimates`, after `refinitiv` in `EQR_SOURCES`), so `eqr build` and `eqr refresh` run it; the load ends at the
  last month end (fixed request descriptions all month), and a refresh asks only once a new month end has passed
  (~400 requests). A month end counts as held when its revision counts, the last thing asked, are stored (one
  transaction a date), so a load that stopped part way is taken up again by the next refresh.

Afterwards `eqr refresh` keeps everything current (the daily job) and ends with the quality gates.

## 6. Environments and people

One database; separation by **role**, not by copies: `loader` writes `core`, `ingest`, `ops` and every asset class's
schema (`equity`, `fixed_income`); `researcher` reads them and writes `research`. A role can be given one asset class
only - its schema, plus `core` - because each asset class's tables are in a schema of their own. Each person has their
own login and their own local cache (README, *Sharing the database*, has the statements for a researcher's login).
Schema changes go through Alembic migrations only.

## 7. Running a strategy month by month (design - not built yet)

*Proposed 2026-11-08 for review; nothing below exists in code yet.* (Since 2026-12-26 `eqr quarterly-list` prints one
small India account's orders by the same principles - only removals, each with a reason from this section's list - but
keeps its record in files the user saves, not in these tables.) A tested strategy can be run as a **book**: each
month the system builds the portfolio the strategy would hold, a person reviews it and may only remove names, and
both books - the systematic one and the one actually held - are tracked from then on. The person's judgement is
then measured, not assumed: after a year the gap between the two books says whether the vetoes earned or cost money.

### Why this shape

* **The strategy picks; the person checks.** The edge measured in research belongs to the whole book - every name at
  its weight. A person who chose favourites from a screen would run a different, untested strategy; a person who
  removes a name for a stated reason (a pending deal, a restatement, bad data) applies information the model cannot
  see - 5.10 found that 8-K events carry news prices and accounts do not.
* **Every decision is recorded.** An unrecorded override is an untested trial (principle 8); a veto names its reason
  from a fixed list, and the book without vetoes - the **shadow book** - is always computable.
* **Decisions are facts.** What was targeted, removed and held on a date happened; it is stored once and never
  recomputed (principle 3: store facts, derive the rest - returns and the shadow comparison are derived).
* **Paper first.** A book can run in `paper` mode (no money) from any registered run: from its start it trades on
  data nobody has seen, the cleanest forward test there is. `live` mode needs the strategy's hold-out look recorded
  (a run with `holdout_opened`), so money follows evidence.

### Tables (schema `book`, one migration)

| Table | One row per | Holds |
|---|---|---|
| `book.strategy` | book | name, its `asset_class` (an equity book, a bond book), the registered `run_id` it runs, mode (`paper` / `live`), start date, status, the veto rules' version |
| `book.target` | book x rebalance date x listing | the systematic weight, score and rank; the code version and data snapshot that built it. Rebuilt freely until approved, then frozen |
| `book.veto` | removal | book, date, listing, reason (`pending_deal`, `restatement`, `data_error`, `news_event`, `cannot_trade`), a note, who, when. A veto lasts one rebalance: next month the name is reviewed afresh |
| `book.holding` | book x date x listing | the weights held after the vetoes, as approved; later the shares and fills a broker reports |

A `manager` role writes `book`; `researcher` reads it. A book is a portfolio of any asset class, so the schema is
`research_core`'s, like the run registry, and each book names its asset class.

### The monthly cycle

1. **Refresh** (`eqr refresh`) early in the month, while the free compute allowance has room; the gates must pass.
2. **`eqr rebalance --book <name>`** - refuses if the last refresh failed a gate or the data is stale; refits the
   strategy by its registered rule (the yearly refit of the walk-forward), builds today's book through the same code
   as the backtest (`runs.snapshot`) and writes `book.target`; writes a **review sheet**: names entering and leaving,
   weights, each name's scores and ratios (`screen`), and its 8-Ks of the last quarter (`equity.document`).
3. **Review** - `eqr veto --book <name> <ticker> --reason <code> --note "..."`; nothing can be added or reweighted.
4. **`eqr approve --book <name>`** - the strategy's own allocator runs again without the vetoed names (so the
   constraints - net, gross, risk - still hold), the result is written to `book.holding`, and a trade list (CSV, from
   the previous holding) is written for the broker. Orders are placed by hand until a broker is connected.
5. **Report** - a notebook: the held book against the shadow book, both valued from prices and charged the same cost
   model; each veto's outcome (the removed name against its replacement over the month); exposures (`dashboard`).

### Code (when built)

* `research_core/engine/book.py` - pure functions, for any asset class: today's target from a snapshot, applying vetoes,
  the trade list, the two books' returns, each veto's outcome. Unit-tested without a database.
* `equity_research/strategies/runs.py` - a snapshot for the ML4T strategies (notebook 5.5's books: the composite or a model's scores,
  the allocators of `allocation.py`), beside the factor, GARP and QGARP snapshots it has.
* `pipelines/rebalance.py` - I/O: the gate check, writing targets and holdings under the writer lock.
* CLI `rebalance`, `veto`, `approve`, `books`; a migration adding the schema `book`; notebook *book review*; integration tests on a
  scratch database, as every pipeline has.

### Order of work

B0 the ML4T snapshot -> B1 the `book` tables -> B2 rebalance, veto, approve -> B3 the report -> **paper** from the
first rebalance after B3 (notebook 3.8 has opened the hold-out, 2025 on, so only new months are unseen data) -> a
year of paper results -> `live`, if the evidence holds. A broker connection, and whether to run long-short (borrowing) or long-only, are decided then, on that evidence.
