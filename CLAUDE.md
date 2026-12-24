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
* Fixed income: month-end files `<index>-<MMDDYYYY>.xlsx` in the folder `EQR_ICE_DIR`, loaded by `fir load-ice`
  (new files only, any order); `fir reload-ice` reads every loaded file again from the raw zone after the tables
  gain a column (each bond's own industry, 2026-12-11). A weekend month end may come dated the Friday before
  (October 2026: `H0A0-10302026.xlsx`): it loads under the month end, unless the month end has a file of its own.
  The file of a month end is the index after its rebalance: next month's weights, the past month's returns; a bond
  that left has no return for its last month. Each asset class's research cache and artifacts have their own
  folder: `data/<db>/cache/<asset class>/`, `data/<db>/research/<asset class>/`.
* The repository was called EquityResearch until November 2026 (the `EQR_*` settings, the keyring service
  `equity_research` and the `eqr` command keep their names).
* Migrations: one history from `0001` in `migrations/versions` (started 2026-11-15 with the multi-asset layout).
  The first history (0001-0011, schemas `ref` / `market` / `fund`) was removed on 2026-11-20 (git history has it):
  `equity_research_local` and Azure's `equity_research` are still on it, and the code no longer reads them.

## Environment

* Windows, Git Bash and PowerShell. Python 3.13 or later via `uv` (this machine's venv runs 3.14); run tools from `.venv/Scripts/` (`.venv/Scripts/python`,
  `.venv/Scripts/eqr`, `.venv/Scripts/ruff`, `.venv/Scripts/mypy`) - the shell's `VIRTUAL_ENV` may point at another
  project.
* Databases: the working database is the local `quant_research_local` (new history, built from the vendors from
  2026-11-15; `.env` names it), data folder `data/quant_research_local/`. Only VS Code reads `.env`: the settings read
  the environment, then the keyring, so a shell command without `EQR_DB_SERVER='MENONPC\SQLEXPRESS'
  EQR_DB_NAME=quant_research_local` connects to Azure - set both on every command. The shared **Azure** database
  `equity_research` (with no `EQR_DB_SERVER` set) is still on the old layout: it is to be replaced by a copy of
  `quant_research_local` (`eqr copy-database` into an empty database on the new history) - confirm with the user
  first. It is serverless: the first connection after a pause waits up to a minute while it resumes.
* A local SQL Server Express `MENONPC\SQLEXPRESS` (Windows authentication), chosen by
  `EQR_DB_SERVER='MENONPC\SQLEXPRESS' EQR_DB_NAME=<name>`, is for what must not touch Azure first: integration tests
  (they create and drop scratch databases - never on Azure), new loaders and trial builds, verified there before
  they reach Azure. `quant_research_gate` is an empty, migrated database the integration tests run in (their
  own scratch databases have fixed names - `equity_research_test*` - and are dropped after: never give a database
  one of those names). `equity_research_local` (old layout, migration 0011, rebuilt 2026-11-12) is kept unchanged
  at the user's request: never migrate, empty or drop it. `quant_research_in_trial` (new history, 2026-12-22) holds
  India's trial build (2015-2016, 50 candidates) and its own raw zone. Confirm before anything destructive on Azure
  (emptying a table, a migration that rewrites data, a rebuild).
* Secrets live in the OS keyring (service `equity_research`): never in files, never printed, never in a URL. Vendor
  keys: `eqr set-key tiingo|simfin`.
* Each database has its own data folder `data/<db name>/` (raw zone + research cache); `data/` is not in git.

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
  A refresh asks its prices by `get_data` (`TR.PriceClose`, unadjusted: one request per 50 RICs, equal to the
  histories bar for bar) and starts on the first of a month, so a rerun the same day reads back what it landed;
  a daily refresh costs ~1,050 requests, most of them the fixed actions / shares / statements / yearly-items
  buckets.
  Its statement share counts (`TR.F.ComShrOutsTot`) are restated to today's share basis; research values listings
  from their own counts (`equity.share_count`, never restated).
  I/B/E/S estimates (`eqr load-estimates`): per-share history is restated to today's shares too (the loader stores it
  in the shares of its own date). Never ask the revision counts (`TR.NumEstRevisingUp`/`Down`) as a history
  (`EDate`/`Frq`): no answer comes and lseg-data re-sends the request at a request each (~1,000 lost on 2026-10-30);
  the client's runaway guard stops such a call. And asked for a past date (`SDate`) they answer **today's** counts:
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
  after a month end ~650 more (discovery, listings, counts, statements, members, I/B/E/S).
* **SEC**: XBRL accounts begin 2009-2011, so research reads accounts SEC-first, LSEG answering on any date the SEC
  cannot yet (before XBRL, during its first four quarters, a company it lacks) - one vendor per company and date.
  Companies are matched to CIKs by ticker, CUSIP and registrant name; a name-matched CIK only fills the periods
  before the company's main CIK begins (a re-registration's earlier years, never a subsidiary's same years).
* **Norgate**: membership is a daily 1/0 series - a delisted share's spell is closed at its last trade.
* GitHub's raw file host resets connections from this PC; files fetched from GitHub have a jsDelivr fallback.
