# QuantResearch - working notes for Claude

Read `docs/ARCHITECTURE.md` (the design and its rules) and `CONTRIBUTING.md` (the working rules) before changing
code. This file adds what a session needs to work here safely. Machine-learning work follows `docs/ML4T_PLAN.md`
(phases, compatibility rules, progress): read it first and keep its boxes and log current.

## Packages

* Three packages under `src/`: `research_core` (shared: storage, the backtest engine, analytics - imports no
  asset-class package), `equity_research` (everything about shares - imports `research_core` only) and
  `fixed_income_research` (bond indices from ICE's constituent files; command `fir`). Asset-class packages
  never import one another;
  `equity_research/research/` is for the notebooks only. `tests/unit/test_dependency_rules.py` enforces it.
* The database is laid out as the packages are: `research_core` owns the schemas `core` (asset classes, vendors,
  instrument and identifier types, issuers, listings, identifiers), `ingest`, `ops` and `research` (runs and rule
  sets, each naming its `asset_class`); each asset class owns one schema named after it (`equity`, `fixed_income`)
  and registers its schema module under the entry point `research_core.asset_classes` (`pyproject.toml`). A new
  table goes in its owner's schema; a new asset class adds a package, a schema, and its rows in `core.asset_class`,
  `core.instrument_type`, `core.id_type` - never a column on a shared table. `tests/unit/test_database_layout.py` and
  `tests/integration/test_migrations.py` enforce it (docs/ARCHITECTURE.md section 3).
* Equity notebooks are under `notebooks/equity/`, fixed income ones under `notebooks/fixed_income/`, numbered
  folder.position; each says what it needs and produces.
* Strategy notebooks (`3_investment_strategies/us|uk|india/`, the same seven in each) run from the easiest to explain
  to the hardest: 3.1 index tilt, 3.2 multi-factor, 3.3 multi-factor + earnings surprise, 3.4 GARP, 3.5 QGARP, 3.6
  long-short, 3.7 multi-factor + learned value; 3.8 compares markets, 3.9 the India 500 with NSE's Nifty 500.
  Renumbered on 2026-12-26 with the keys of `strategies.markets` (index tilt was 3.7 "revised long-only", family
  `revised_lo`, now `index_tilt`); the documents use today's numbers, old log entries included;
  old commits do not.
  `docs/STRATEGY_REVIEW.md` says where each strategy stands: bring its section 1 up to date when 3.8 or 3.9 is rerun.
* The 21 notebooks 3.1-3.7 hold settings, words and one call a cell: what they compute is
  `equity_research/analytics/strategy_report.py` (tested), what they show `equity_research/research/strategy_notebook.py`.
  Folder 5's share `equity_research/ml/study.py`: its settings are part of every stored result's key, so changing one
  recomputes them all (about 3 hours). A change to any of these reaches many notebooks: rerun them, compare the outputs.
* Runs registered before 2026-12-26 were deleted from both `quant_research` databases at the user's request (the rule
  set stays), so the deflated Sharpe ratio counts only the trials since and flatters. Trials until then:
  `multi_factor_lo` 48, `qgarp` 24, `multi_factor_ls` 13, `garp_sp500` 13, `revised_lo` 10. A database's run numbers
  carry on from the old ones.
* Fixed income: month-end files `<index>-<MMDDYYYY>.xlsx` in the folder `EQR_ICE_DIR`, loaded by `fir load-ice`
  (new files only, any order); `fir reload-ice` reads every loaded file again from the raw zone after the tables
  gain a column (each bond's own industry, 2026-12-11). A weekend month end may come dated the Friday before
  (October 2026: `H0A0-10302026.xlsx`): it loads under the month end, unless the month end has a file of its own.
  The file of a month end is the index after its rebalance: next month's weights, the past month's returns; a bond
  that left has no return for its last month. Each asset class's research cache and artifacts have their own
  folder: `data/<azure|local>/<db>/cache/<asset class>/`, `data/<azure|local>/<db>/research/<asset class>/`.
* The repository was called EquityResearch until November 2026 (the `EQR_*` settings, the keyring service
  `equity_research` and the `eqr` command keep their names).
* Migrations: one history from `0001` in `migrations/versions` (started 2026-11-15 with the multi-asset layout).
  The first history (0001-0011, schemas `ref` / `market` / `fund`) was removed on 2026-11-20 (git history has it):
  Azure's `equity_research` is still on it, and the code no longer reads it.

## Environment

* Windows, Git Bash and PowerShell. Python 3.13 or later via `uv` (this machine's venv runs 3.14); run tools from
  `.venv/Scripts/` (`.venv/Scripts/python`, `.venv/Scripts/eqr`, `.venv/Scripts/ruff`, `.venv/Scripts/mypy`) - the
  shell's `VIRTUAL_ENV` may point at another project.
* Databases: `quant_research` on two servers, one switch: `EQR_DB_TARGET=azure` (the default from 2026-12-24) or
  `EQR_DB_TARGET=local`, from the environment or `.env` (every program reads it from 2026-12-26,
  `research_core.settings`; a shell variable wins over it, and with neither it is Azure). **Azure**: the shared
  `quant_research` on the owner's Azure server (serverless General Purpose on the free offer -
  100,000 vCore-seconds a month, then paused until the month ends; 0.5-2 vCores, pauses after an hour idle), server
  and login from the keyring (this repository is public: never write the server's name, a login or anyone's internet
  address in it), data folder `data/azure/quant_research/`. The first connection after a pause waits up
  to a minute while it resumes, and so does any later connection that finds it pausing or resuming (error 40613 "not
  currently available": two notebooks failed so an hour into their runs on 2026-12-24 before the engine retried every
  new connection, `engine.connect_waiting`). Its firewall admits named addresses only: from any other the login fails with
  error 40615 until a rule is added (`az sql server firewall-rule create`). **Local**: `quant_research` on `MENONPC\SQLEXPRESS` (the keyring's
  `local_db_server`, or `EQR_DB_LOCAL_SERVER`), Windows authentication, data folder `data/local/quant_research/`.
  Both were copies of one local build on 2026-12-24 (`quant_research_local`: it and the old-layout
  `equity_research_local` were deleted on 2026-12-27 at the user's request): a load or a refresh goes to one of
  them only, so they drift apart from the first one. Any other local database is chosen by `EQR_DB_SERVER='MENONPC\SQLEXPRESS' EQR_DB_NAME=<name>`
  (the server named outright overrides the target), data folder `data/local/<name>/`. Azure's `equity_research` (old
  layout) is no longer read.
* The local SQL Server Express `MENONPC\SQLEXPRESS` (Windows authentication) is for what must not touch Azure
  first: integration tests (they create and drop scratch databases - never on Azure), new loaders and trial builds,
  verified there before they reach Azure. `quant_research_gate` is an empty, migrated database the integration tests
  run in (their own scratch databases have fixed names - `equity_research_test*` - and are dropped after: never give
  a database one of those names). Confirm before
  anything destructive on Azure (emptying a table, a migration that rewrites data, a rebuild).
* Secrets live in the OS keyring (service `equity_research`): never in files, never printed, never in a URL. Vendor
  keys: `eqr set-key tiingo|simfin`.
* Each database has its own data folder `data/<azure|local>/<db name>/` (raw zone + research cache), named after its
  server and its name, so the Azure database and its local copy never share one; `data/` is not in git.
* Source and database alone are enough (the user's rule from 2026-12-26: a database handed over must run). The cache is
  rebuilt by `eqr sync-cache` and `fir sync-cache` (7 minutes, 0.5 GB; no notebook builds it), and the vendors' files
  are in the database too (`ingest.raw_file`, migration 0004, 1.1 GB): landed there in the batch's transaction, written
  back to the raw zone when a batch is asked for and its file is gone. The SEC's 13 GB stay in the folder only
  (`raw_store.FILE_ONLY_VENDORS`): a load that needs a missing one downloads it. A new reader of raw files goes through
  `raw_store` (`get_batch`, `find_batch`, `dataset_batches`), never `raw_dir / raw_path` alone. A database from before
  0004 needs `eqr store-raw` once, run where its raw zone is. The syncs, `eqr refresh` and `eqr build` refuse a database
  at another migration than the code's (`migrate.require_latest`); `eqr create-database` starts an empty one.

## Gate - a change is done when all pass

```sh
.venv/Scripts/ruff format . && .venv/Scripts/ruff check . && .venv/Scripts/mypy        # mypy covers src and tests
.venv/Scripts/python -m pytest -q                                                          # unit: no database, no network
EQR_DB_SERVER='MENONPC\SQLEXPRESS' EQR_DB_NAME=quant_research_gate EQR_SEC_USER_AGENT="t t@example.com" \
  .venv/Scripts/python -m pytest -q -m integration                                         # scratch databases, dropped after
```

Data checks: `eqr checks` (the gates) and `eqr audit` (every architecture rule and fitness for research, year by year).

## Conventions

* Match the surrounding code: comments and docstrings say *why* in plain words; module docstrings describe the steps.
* Pure functions for normalisation, matching, panels and research; I/O only in clients, the raw store and pipelines.
* Every vendor answer is landed in the raw zone before use; every canonical row names its `batch_id`; batches read
  are marked `normalized`.
* A rule found while fixing data becomes code (with a test) and, where it can, a gate or an audit rule.
* Do not commit unless asked. Confirm before anything destructive or outward-facing (dropping a database, Azure).

## Vendor facts worth knowing

* **LSEG** (Workspace on this PC): 10,000 requests and 5 GB a day, reset at midnight local time; check with
  `LsegClient().allowance()` (Workspace's proxy port is whatever it wrote to `.portInUse`, `client.workspace_port()`:
  9005 on 2026-12-22, not 9000). `get_history` costs one request **per RIC** and returns up to
  ~3,000 days, so prices go in 11-year windows; `get_data` costs one per call. lseg-data cannot build a history mixing
  index levels (no volume) with stocks - levels are asked apart. Builds start on 2000-01-01 (prices from 1998, a year
  before for momentum): three price windows per RIC; a full build of both markets with their estimates took ~14,200
  requests, two days of the allowance (2026-11-15/16: US 7,933, its estimates 1,674, London 3,552, its estimates
  1,069 - of which 1,908 were past revision counts, no longer asked); loads resume. Everything answers from 2000, but LSEG's S&P 400 history begins 2001-07-20 and its S&P 600's 2001-01-16
  (every member "joins" that day): before then the S&P 1500 is the S&P 500 alone - start S&P 1500 research in 2002.
  A refresh asks its prices by `get_data` (`TR.PriceClose`: one request per 50 RICs) and starts on the first of a month,
  so a rerun the same day reads back what it landed; a daily refresh costs ~1,050 requests, most of them the fixed
  actions / shares / statements / yearly-items buckets. **Those closes are adjusted** for every split, spin-off and
  special dividend after their day, whatever `Adjusted` says: they are taken only where they equal the stored ones
  (`normalize.closes_agree`), else the share is asked by history. Until 2026-12-27 only India's were checked and 20 US
  and London shares had November overwritten (SiTime, Sandisk, Costco, Lancashire).
  Its window for capital changes (`SDate`) goes by an earlier day than the ex-date, it seems the announcement's: asked
  from 1 December, Bosch's split of 2026-12-23 was missing; asked for the last year it is there (a refresh asks that).
  A share that changes exchange gets a second live RIC, the old one still quoting leftovers (General Motors, `GM.N` then
  `GM.OQ`, 2026-11): `_follow_moved` keeps the listing, `_close_replaced_codes` ends the old RIC.
  Its index events miss whole reviews (the FTSE's of June 2026, most of December's): today's list wins, and
  `TR.IndexConstituentRIC` with an `SDate` gives the list of a past day (one request), which dates the move. Those are
  not always right: `.FTSE`'s repeats what the events miss, `.MID`'s before 2019 lacks members.
  Its statement share counts (`TR.F.ComShrOutsTot`) are restated to today's share basis; research values listings
  from their own counts (`equity.share_count`, never restated).
  I/B/E/S estimates (`eqr load-estimates`): per-share history is restated to today's shares too (the loader stores it
  in the shares of its own date). Never ask the revision counts (`TR.NumEstRevisingUp`/`Down`) as a history
  (`EDate`/`Frq`): no answer comes and lseg-data re-sends the request at a request each (~1,000 lost on 2026-10-30);
  the client's runaway guard stops such a call. The same can happen once to any plain question at night (three RICs'
  closes, 2026-12-28 at 01:32: a whole refresh of Azure lost), so the client asks once more in a new session, and a load
  left without an answer stops like at the daily limit instead of failing: the next refresh goes on. And asked for a past date (`SDate`) they answer **today's** counts:
  99.6 % of those the 2026-11-17 build asked for 2000-2026 equal each listing's latest. So the loader asks only month
  ends a month old at most, research reads only counts loaded within `REVISION_LIVE_DAYS` (31) of their date
  (`qgarp_estimates.live_revisions`), and the audit lists the rest; backtests use the consensus revisions instead.
  Yearly statement items (cash flows, depreciation, bank lines: `fields.ANNUAL_ITEMS`) answer one field per request
  only (two or more: "Backend error"), banks only beside total assets' period end; LSEG's capital ratios are broker
  estimates (never stored). Share issues, buybacks, borrowing and the capital ratios come from the SEC alone.
* **LSEG London** (`--market UK`; facts in `fields.py`'s London section, `eqr probe-lseg-uk` repeats them): prices in
  pence (`GBX`), official closes `OFF_CLOSE` (not `TRDPRC_1`); dividends in pounds; tickers from `TR.ExchangeTicker`;
  companies by PermID; closed-end funds (`fund`, left out of research) by TRBC industry: "UK Investment Trusts" and
  "Closed End Funds" (`fields.FUND_INDUSTRIES`; the second, mostly Guernsey/Jersey funds, was missed until 2026-12-24).
  Some funds sit under "Investment Management & Fund Operators" beside real managers (HarbourVest, NB Private Equity,
  TwentyFour Income beside Man Group, Jupiter) and are still typed equity: TRBC cannot tell them apart.
  "Investment Holding Companies" are mostly operating companies bought out (Safeway), filed as their buyer's shell.
  Statements `TR.F.*` half-yearly with `ReportingState=Orig` (as first reported); an unknown `TR.F.*` name is silently
  left out of the answer - check the columns.
* **LSEG India** (`--market IN`, NSE only; facts in `fields.py`'s India section, `eqr probe-lseg-in` repeats them): no
  Indian index membership at all (`0#.NIFTY500` is empty), so the universe is derived by our rule (`reference.IN_RULE`)
  from a screen, a search of retired RICs and monthly company values, stored under vendor `repository`
  (docs/ARCHITECTURE.md section 5). Prices `OFF_CLOSE` / `ACVOL_UNS` in rupees (`TRDPRC_1` empty); `TR.PriceClose` comes
  adjusted for later capital changes even with `Adjusted:0` (equal to `OFF_CLOSE` only after a line's last one); share
  lines change ISIN (and often RIC) at a face-value split - joined by `TR.ISIN` history; quarters `FQ` + years with
  `ReportingState=Orig` (standalone quarters before about FY2020); levels `.NIF500TRI`, `.NIFTY100`, `.NIMI150` (from
  2019 only), `.NISM250`; `INR=` in rupees per dollar. `.NIF500TRI` printed a level on a holiday (2012-09-19) and three
  one-day prints reversed the next day (2015-09-03, 2015-12-03, 2019-08-21; `.NIFTY500` has none): universes drop
  holiday prints (`trading_days`), `vendor_returns(days=)` too, and active measures are monthly, so they cancel. Capital
  changes repeat identical factors on one day for separate actions (Tech Mahindra 2015-03-19: two 0.5s), and LSEG lacks
  some bonuses (Motherson Sumi's 1:2 of 2013-12): India's split rules are stricter (`Market.split_confirm_share`,
  `split_jump`), gate `in_unexplained_moves` lists what is left (mostly non-member days and moves after gaps; 8 one-day
  spikes that reverse, none on a month end). The candidates are the 1,200 largest companies at any month end (3,366 of
  ~4,800 RICs): a cut of 1,000 left 2000-2003's smallest member ranked up to 1,108th, and the `members` step refuses a
  month whose smallest member is not above the cut. The rule starts in 2000-02, the first month whose own share counts
  cover 90 % of the eligible (`RankRule.count_coverage`). The full build on `quant_research_local` (2026-12-22/23, to
  2026-12-22) cost ~9,000 requests over two days, its estimates 659 more: large I/B/E/S calls cost ~2 requests each
  against the allowance, so the client's own count (403) understates them. `refinitiv_in` and `estimates_in` are in the
  default `EQR_SOURCES` since 2026-12-23: a daily refresh asks India ~200 requests (prices, actions, rates), the first
  after a month end ~650 more (discovery, listings, counts, statements, members, I/B/E/S). A full `load-lseg --market
  IN` re-asks prices whenever candidates are added (each price window asks the sorted candidates 50 at a time, so the
  chunks shift) and always for the 155 listings LSEG has never priced: price only the new listings (~330 requests
  were lost learning this on 2026-12-24).
* **Two Indian companies under one ISIN**: LSEG's ISIN history gives National Standard (`NATI.NS`) the ISIN of Protean
  eGov (`PROO.NS`) for 2014, so until 2026-12-27 the two were one listing: Protean's share counts and accounts were
  mixed with the other's, each refresh rewrote its prices, and notebook 1.2 stopped at "a repeat wrote data". Two codes
  trading today under two ISINs are never joined now (`normalize.own_isins`), and gate `in_two_live_codes` counts such
  listings. Neither was ever in the India 500.
* **A share that leaves the market**: LSEG respells its RIC (`AES.N` -> `AES.N^L26`) and gives no ISIN for weeks, so until
  2026-12-27 each refresh loaded it as a new share and the backtests lost its history (26 US and London shares since the
  November build, about 0.6 % of member-years; both `quant_research` databases repaired that day). `LsegLoad._follow_retired` keeps the listing; gate `retired_shares_recorded_twice`. US and UK notebook outputs
  saved before then predate the repair.
* **A share whose company LSEG names anew** (Sysco under a holding company, IG Group moved to Jersey, both 2026-12) or passes
  over once (Innovex, 2026-12-28): until 2026-12-28 a refresh gave it a second, new company and its accounts stayed with
  the first. `LsegLoad._keep_companies` keeps it; gate `accounts_without_a_share`.
* **A share that joins an index**: until 2026-12-27 a refresh asked it for the last weeks only (India's prices excepted),
  so 19 US and London joiners had no price, dividend or share count before November 2026. `LsegLoad.asks` and
  `_history_missing` now ask what a build would have (~30 requests a refresh); gate `joiners_without_history`; a
  database is put right by its next refresh. Any new step of a refresh goes through `asks`.
* **Accounts published together**: a company that lists files years of accounts at one moment; `accounting.as_of` must
  sort them stably or an old year answers as the latest (fixed 2026-12-26: 47 of the India 500's names on 2026-12-22;
  India QGARP moved 0.02 points a year). Notebook outputs saved before then predate the fix, in every market.
* **Demergers in India** are filed as a `split` (or `spinoff`) with the factor the price fell by, an odd ratio
  (Vedanta 2.66179, 2026-04-30), while the trailing accounts still hold what left: the company scores as cheap for a
  year. `quarterly_list.split_ups` flags them for a person; the backtests do not correct for it.
* **NSE** (`eqr load-nse`, vendor 12 `nse`, migration 0003 - on both databases, Azure's from 2026-12-25; no LSEG
  request, but a database new to it needs `eqr load-nse`, the India load of the members LSEG missed, then
  `eqr load-nse --no-fetch`: on Azure 91 requests, pricing the 7 new listings alone): the Nifty 500 as NSE
  published it, rebuilt from NSE's own files (change file 1998-2020, monthly lists 2013-2022, press releases since
  2020-06, today's list and the Internet Archive's copies from 2006, symbol- and name-change files) as index `NIFTY500`
  beside our IN500 (universe NIFTY500, cost tiers N500LARGE / MID / SMALL by our float rank; the India strategy
  notebooks set both books side by side; notebooks 2.3 and 3.9). The files say "not to be used for any commercial
  purpose": research only. Names are the trap, so resolution is date-aware: NSE gives a renamed company's old name to
  another (Bajaj Auto, Max India, Future Retail - the name-change file dates each), and one name to two symbols over
  time (Tube Investments: TUBEINVEST to 2017, TIINDIA after); "-Old" / "(Erstwhile)" is a company of its own only
  while its plain namesake is a member too (IDBI Bank 1999-2005); only "(India)" / "(I)" are dropped from names
  (United Breweries (Holdings) is not United Breweries). LSEG lacks some members (mostly gone by 2003) and has no company value for some retired RICs (JB
  Chemicals' old line), so the India screen missed them: `member_rics` names them and the India load fetches them as
  candidates (7 listings on 2026-12-24). LSEG files some acquired companies' lines under their buyer (IDBI Bank's
  1999-2005 shares under IDBI): a line trading beside another of its issuer never takes or ends the spell. Tata
  Motors' DVR line (a member 2016-2024) and the REITs (from 2026-09) are not held; Ramco Systems' ISIN in NSE's 2006
  list is wrong (one of the 10 list differences).
* **SEC**: XBRL accounts begin 2009-2011, so research reads accounts SEC-first, LSEG answering on any date the SEC
  cannot yet (before XBRL, during its first four quarters, a company it lacks) - one vendor per company and date.
  Companies are matched to CIKs by ticker, CUSIP and registrant name; a name-matched CIK only fills the periods
  before the company's main CIK begins (a re-registration's earlier years, never a subsidiary's same years).
  An annual report filed for two companies together (Exelon and Pepco) is one document at two addresses, landed under
  one of them: look its file up by filing (`load_sec_text._landed_by_filing`), never by a company's own address (1.3
  stopped on it on 2026-12-27, run without a raw zone).
* **Norgate**: membership is a daily 1/0 series - a delisted share's spell is closed at its last trade.
* GitHub's raw file host resets connections from this PC; files fetched from GitHub have a jsDelivr fallback.
