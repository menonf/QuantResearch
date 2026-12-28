# QuantResearch

A point-in-time research and backtesting platform for a small team, built so that **no backtest can see data it
could not have had on the day it trades**, and so that **no data vendor is wired into the research**. It is one
shared core (`research_core`: storage, the backtest engine, analytics) and one package per asset class: shares
(`equity_research`) and corporate bonds (`fixed_income_research`).

| Market | Universe | From |
|---|---|---|
| United States | the S&P 1500 (S&P 500, 400 and 600), in dollars | 2000 (the 400 and 600 from 2001) |
| United Kingdom | the FTSE All-Share (FTSE 100, 250 and SmallCap), in pounds | 2000 |
| India | our own India 500, derived by rule, and the Nifty 500 as NSE published it, in rupees | 2000 |
| US high-yield bonds | the ICE BofA US High Yield index | December 2004 |

Companies that later failed or were bought are in every one of them.

**Where to start**

| You want to | Read |
|---|---|
| run the notebooks, on your own computer's database or the shared one on Azure | [Quick start](#quick-start) |
| give someone else the database, or put it on Azure | [Sharing the database](#sharing-the-database) |
| see what each notebook does | [The notebooks](#the-notebooks) |
| try other weights in a strategy | [Changing a strategy's weights](#changing-a-strategys-weights) |
| load new data, or build a database from nothing | [Loading data](#loading-data) |
| change the code | [CONTRIBUTING.md](CONTRIBUTING.md) (the working rules), then [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (the design and its reasons) |

## Quick start

You need this source code and the database, in one of two places. Nothing else: no vendor, no API key, no data folder.
The notebooks run the same on both, and only steps 1 to 3 differ.

| | **Local**: on your own computer | **Azure**: the shared one |
|---|---|---|
| You are given | a backup, `quant_research.bak` (about 6.6 GB) | an address, a user name and a password, and the owner lets your internet address in ([how](#sharing-the-database)) |
| Choose it to | work alone or offline, or change anything freely | work with others: one load of data serves everyone, and everyone's backtests are counted together |
| Mind that | nobody else sees what you load or run | it sleeps after an hour without use, so the first connection can take a minute, and its free compute can run out before the month ends |

The commands are for PowerShell on Windows.

**1. Install the programs.**

```powershell
winget install --id Microsoft.msodbcsql.18              # the driver Python connects through
winget install --id astral-sh.uv                        # installs Python and the packages
winget install --id Microsoft.VisualStudioCode          # to open the notebooks; add its Python and Jupyter extensions
```

*Local* also needs the server. The backup comes from SQL Server 2025, and an older version cannot restore it:

```powershell
winget install --id Microsoft.SQLServer.2025.Express    # the database server, free
winget install --id Microsoft.Sqlcmd                    # runs the restore below
```

**2. Restore the database** - *local* only: *Azure* has nothing to restore. Put the backup in a folder the server can
read (`C:\handover`, not your own Documents) and open a new terminal:

```powershell
sqlcmd -S "localhost\SQLEXPRESS" -E -C -Q "RESTORE DATABASE quant_research FROM DISK = 'C:\handover\quant_research.bak' WITH STATS = 10"
```

**3. Install the packages and choose the database**, in a new terminal in this repository's folder:

```powershell
uv sync --group notebooks      # everything but the machine-learning notebooks (folder 5: uv sync --all-groups, +3 GB)
copy .env.example .env         # the settings file; it says EQR_DB_TARGET=local
```

*Local* is ready. For *Azure*, change that line of `.env` to `EQR_DB_TARGET=azure` and store the login in the Windows
keyring, never in a file. Each command asks for a "password": paste the value its comment names (nothing is shown).

```powershell
uv run keyring set equity_research db_server            # the address, like <server>.database.windows.net
uv run keyring set equity_research db_user              # the user name
uv run keyring set equity_research db_password          # the password
```

**4. Build the research cache** - a copy of the database's tables on your computer (0.5 GB; about 7 minutes from a local
database, 12 from Azure), which the notebooks read. They do not build it themselves:

```powershell
uv run eqr sync-cache          # shares
uv run fir sync-cache          # bonds
```

**5. Run a notebook.** Open the folder in VS Code, choose the `.venv` interpreter as the kernel and run
[UK multi-factor](notebooks/equity/3_investment_strategies/uk/02_multi_factor.ipynb) (one minute). The figures should
be the saved ones, except the run's number and the deflated Sharpe ratio, which counts the runs in *your* database -
unless data has been loaded into it since.

**If something stops**

| It says | Do |
|---|---|
| `no database is chosen` | step 3: `.env` is missing |
| `universe ... is not in the research cache`, `no bond index ... in the cache` | step 4 |
| `the database is at version ...` | the database and the code are of different days: the message says which command brings the database up to date (on Azure that is for its owner, as it changes the database for everyone) |
| `Cannot open database "quant_research"` | step 2: the restore did not finish |
| `Server is not found or not accessible` | the server is not running, or has another name: set `EQR_DB_LOCAL_SERVER` in `.env` |
| Azure: `Client with IP address ... is not allowed` | your internet address is not let in, or has changed: send the owner the one in the message |
| Azure: `Login failed for user` | step 3: store `db_user` and `db_password` again |
| Azure: `is not currently available` | it is waking up. The programs wait two minutes; after that, run the command again |
| Azure: error `42119` | the month's free compute is used up: use a local database until the first of the next month |
| `MemoryError`, or the kernel dies | notebook 3.8 needs 14 GB of memory at its peak (22 GB with the Windows page file), those on the S&P 1500 up to 12 GB, the others less: run one at a time, and close a finished notebook's kernel, which keeps its memory until then |
| the restore cannot find its folder | the server keeps its files elsewhere: add `, MOVE 'quant_research' TO '<folder>\quant_research.mdf', MOVE 'quant_research_log' TO '<folder>\quant_research_log.ldf'` after `STATS = 10` |

## Sharing the database

The vendors' data may be passed on only as far as their licences allow, whichever way you share it. The local and the
Azure database are two separate ones: what is loaded into one does not reach the other.

**As a backup**, made on the computer that has the local database, on the same day as the copy of the code, so that they
match. (Azure cannot write a `.bak`.)

```powershell
sqlcmd -S "localhost\SQLEXPRESS" -E -C -Q "BACKUP DATABASE quant_research TO DISK = 'C:\handover\quant_research.bak' WITH COPY_ONLY, CHECKSUM, STATS = 10"
```

**As a login to the Azure database.** Its owner does two things for each person, then sends them the address, the user
name and the password. First, let their internet address in (Azure's command line: `winget install --id
Microsoft.AzureCLI`, then `az login`; the portal does it too, under the server's *Networking*):

```powershell
az sql server firewall-rule create -g <resource group> -s <server> -n <person> --start-ip-address <address> --end-ip-address <address>
```

Then give them a login of their own, never the administrator's. In the portal, open the database `quant_research`, then
*Query editor*, and run:

```sql
CREATE USER colleague WITH PASSWORD = '<a strong password>';
ALTER ROLE db_datareader ADD MEMBER colleague;     -- read everything
GRANT INSERT ON SCHEMA::research TO colleague;     -- register backtests: all that the notebooks of folders 2 to 5 write
-- ALTER ROLE db_datawriter ADD MEMBER colleague;  -- only for someone who also loads data (`eqr refresh`)
```

**On an Azure server of your own.** Set up a local database first (steps 1 to 3). Then create a server, with a name
nobody else uses and a password of letters, digits, `-` and `_`:

```powershell
az group create -n <resource group> -l uksouth
az sql server create -g <resource group> -n <server> -l uksouth --admin-user <name> --admin-password (Read-Host "password")
```

Let your own address in as above, and create the database on Azure's free offer (100,000 vCore-seconds of compute a
month and 32 GB). The answer must say `"useFreeLimit": true`: Azure charges for a database without it.

```powershell
az sql db create -g <resource group> -s <server> -n quant_research --edition GeneralPurpose --family Gen5 --compute-model Serverless --capacity 2 --min-capacity 0.5 --max-size 32GB --auto-pause-delay 60 --backup-storage-redundancy Local --use-free-limit true --free-limit-exhaustion-behavior AutoPause
```

Choose it as in step 3 (`EQR_DB_TARGET=azure` and the three `keyring` commands); if this computer used another Azure
database before, delete its folder `data\azure\quant_research` first. Then copy the local database into it:

```powershell
uv run eqr copy-database "localhost\SQLEXPRESS" quant_research
```

This creates the tables, copies them and compares each one with its original. It takes about an hour and refuses a
database that already holds data. Copying the whole project used less than a quarter of a month's free compute.

## The notebooks

Written for an undergraduate in finance, economics or a quantitative subject: standard terms (look-ahead bias,
tracking error, information ratio...) are used and defined, with the method behind each result. Each says under its
title what it **needs** and what it **produces**, and refers to the others by number, *folder.position*: 3.2 is the
second strategy. The equity ones are under `notebooks/equity/`, the bond ones under `notebooks/fixed_income/`.

From the command line, one notebook is run and its results saved in it by

```powershell
$env:PYTHONUTF8 = 1; uv run jupyter execute --inplace --timeout=-1 notebooks/equity/2_index_replication/01_sp500.ipynb
```

Folder 1 loads data and needs the vendors; every other folder needs only the cache and the database.

**`1_data_ingestion/`** - building and maintaining the database

| | Notebook | What it does |
|---|---|---|
| 1.1 | [Initial load](notebooks/equity/1_data_ingestion/01_initial_load.ipynb) | builds the database from nothing: every dataset, where it comes from and why it is needed |
| 1.2 | [Refresh](notebooks/equity/1_data_ingestion/02_refresh.ipynb) | keeps it current |
| 1.3 | [Filing text](notebooks/equity/1_data_ingestion/03_filing_text.ipynb) | the SEC's filing index, every annual report since 2003 and their text measures; only 5.10 needs it |

**`2_index_replication/`** - rebuilding real indices from our own data, the first check that it is right

| | Notebook | What it does |
|---|---|---|
| 2.1 | [S&P 500](notebooks/equity/2_index_replication/01_sp500.ipynb) | rebuilds the S&P 500 by market value and equally, against ^GSPC, SPY, ^SPXEW and RSP |
| 2.2 | [FTSE All-Share](notebooks/equity/2_index_replication/02_ftse_all_share.ipynb) | rebuilds the FTSE All-Share and its three segments in pounds, against LSEG's index levels |
| 2.3 | [Nifty 500](notebooks/equity/2_index_replication/03_nifty_500.ipynb) | the Nifty 500 as NSE Indices published it, rebuilt from NSE's own files (`eqr load-nse`): how much of it we hold, where its lists corrected the replay, its overlap with our India 500, against NSE's levels |

**`3_investment_strategies/`** - strategies from simple to advanced, each backtested and registered

Each strategy has one notebook per market, in `us/` (S&P 1500), `uk/` (FTSE All-Share without closed-end funds) and
`india/` (India 500, our rule's): 21 in all, from 2004 to the end of 2026 with no hold-out, each showing performance
against its market's benchmark, years and eras, holdings and signals. India's also run their strategy on the Nifty
500 as NSE published it (notebook 2.3): both books are drawn on the growth chart and against the benchmark, and a table
sets them side by side with the weight they share and the t-statistic of the gap between them; graphs of each fifth of
the ranking on both lists show whether the score sorts the stocks (Q1, the best fifth, ahead of Q2, and so on down).
The settings are each strategy's headline version (`equity_research.strategies.markets`), designed on the S&P 1500 from
2004 to 2024; the single-market notebooks that designed them are in git history (commit `08f6f6a`).

| | Strategy | What it does |
|---|---|---|
| 3.1 | Index tilt: [US](notebooks/equity/3_investment_strategies/us/01_index_tilt.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/01_index_tilt.ipynb), [India](notebooks/equity/3_investment_strategies/india/01_index_tilt.ipynb) | stays close to the index, leaning towards the better companies: a risk-model tilt of the cap-weighted universe within a 2 % tracking-error budget, specified before it ran ([docs/STRATEGY_REVIEW.md](docs/STRATEGY_REVIEW.md)) |
| 3.2 | Multi-factor: [US](notebooks/equity/3_investment_strategies/us/02_multi_factor.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/02_multi_factor.ipynb), [India](notebooks/equity/3_investment_strategies/india/02_multi_factor.ipynb) | value, quality, momentum, low volatility and net issuance; the top 30 % held by market value, monthly |
| 3.3 | Multi-factor with earnings surprise: [US](notebooks/equity/3_investment_strategies/us/03_multi_factor_earnings_surprise.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/03_multi_factor_earnings_surprise.ipynb), [India](notebooks/equity/3_investment_strategies/india/03_multi_factor_earnings_surprise.ipynb) | 3.2 with a sixth signal: how far the latest quarter's earnings beat their own seasonal pattern |
| 3.4 | GARP: [US](notebooks/equity/3_investment_strategies/us/04_garp.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/04_garp.ipynb), [India](notebooks/equity/3_investment_strategies/india/04_garp.ipynb) | growth at a reasonable price by S&P's published GARP rules, rebalanced twice a year |
| 3.5 | QGARP: [US](notebooks/equity/3_investment_strategies/us/05_qgarp.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/05_qgarp.ipynb), [India](notebooks/equity/3_investment_strategies/india/05_qgarp.ipynb) | QGARP reconstructed from production's rules (rule set `gems-2026-11`): quality, growth, value and revisions within industry groups |
| 3.6 | Long-short: [US](notebooks/equity/3_investment_strategies/us/06_long_short.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/06_long_short.ipynb), [India](notebooks/equity/3_investment_strategies/india/06_long_short.ipynb) | a beta-neutral book, long the top tenth and short the bottom tenth on four factors |
| 3.7 | Multi-factor with learned value: [US](notebooks/equity/3_investment_strategies/us/07_multi_factor_learned_value.ipynb), [UK](notebooks/equity/3_investment_strategies/uk/07_multi_factor_learned_value.ipynb), [India](notebooks/equity/3_investment_strategies/india/07_multi_factor_learned_value.ipynb) | 3.2 with a machine-learned value score (after *Build Your Own AI Investor*), trained walk-forward on the market's own data |
| 3.8 | [Every strategy in every market](notebooks/equity/3_investment_strategies/strategies_across_markets.ipynb) | 3.1-3.7's headline versions, unchanged, side by side on the S&P 1500, the FTSE All-Share and the India 500, 2004-2024; then the hold-out (2025-2026), opened once |
| 3.9 | [India 500 against Nifty 500](notebooks/equity/3_investment_strategies/india_500_vs_nifty_500.ipynb) | 3.1-3.7 on our rule's India 500 and on NSE's Nifty 500 side by side, 2004-2026: what the membership alone changes |

**`4_portfolio_analytics/`** - performance, risk and attribution of what the strategies hold

| | Notebook | What it does |
|---|---|---|
| 4.1 | [Factor dashboard](notebooks/equity/4_portfolio_analytics/01_factor_dashboard.ipynb) | S&P's monthly factor dashboard for any registered strategies of one universe: returns, risk, overlap, exposures |
| 4.2 | [Risk model](notebooks/equity/4_portfolio_analytics/02_risk_model.ipynb) | a fundamental factor risk model after BlackRock's BFRE: a portfolio's risk by source, its VaR, stress tests |
| 4.3 | [Stock screen](notebooks/equity/4_portfolio_analytics/03_stock_screen.ipynb) | any registered strategy ranking today's companies by its own score, and the book it would hold today |

**`5_machine_learning/`** - the machine-learning plan ([docs/ML4T_PLAN.md](docs/ML4T_PLAN.md)), after *Machine
Learning for Trading* (3rd edition); each notebook reads what the ones before it kept in the artifact store

| | Notebook | What it does |
|---|---|---|
| 5.1 | [Research protocol](notebooks/equity/5_machine_learning/01_research_protocol.ipynb) | the rules every later notebook follows, the labels, and whether the data can support the plan |
| 5.2 | [Features](notebooks/equity/5_machine_learning/02_features.ipynb) | about fifty company features, each triaged alone against next month's return |
| 5.3 | [Linear models](notebooks/equity/5_machine_learning/03_linear_models.ipynb) | ridge, lasso, elastic net and logistic regression, tuned inside each walk-forward fold |
| 5.4 | [Gradient boosting](notebooks/equity/5_machine_learning/04_gradient_boosting.ipynb) | LightGBM with three losses, a grid and an Optuna search; SHAP importance |
| 5.5 | [ML strategy](notebooks/equity/5_machine_learning/05_ml_strategy.ipynb) | four out-of-sample signals as 44 registered portfolios |
| 5.6 | [Strategy assessment](notebooks/equity/5_machine_learning/06_strategy_assessment.ipynb) | break-even costs, tail risk, signal drift, the Fundamental Law, White's Reality Check |
| 5.7 | [Latent factors](notebooks/equity/5_machine_learning/07_latent_factors.ipynb) | PCA, RP-PCA, IPCA and a conditional autoencoder against the risk model's factors |
| 5.8 | [Deep learning](notebooks/equity/5_machine_learning/08_deep_learning.ipynb) | NLinear, LSTM and TSMixer on weekly returns; an MLP ensemble on the features |
| 5.9 | [Causal ML](notebooks/equity/5_machine_learning/09_causal_ml.ipynb) | double machine learning of momentum's effect; a factor-zoo check |
| 5.10 | [Text features](notebooks/equity/5_machine_learning/10_text_features.ipynb) | the words of 10-Ks and 8-Ks: dictionary tone, year-on-year change, FinBERT, events |
| 5.11 | [Synthetic data](notebooks/equity/5_machine_learning/11_synthetic_data.ipynb) | three generators of synthetic markets, and 5.5's books run on them |

**`notebooks/fixed_income/`** - nothing from the equity notebooks; only 1.1 needs a folder of ICE's month-end files
(`EQR_ICE_DIR`)

| | Notebook | What it does |
|---|---|---|
| 1.1 | [Index constituents](notebooks/fixed_income/1_data_ingestion/01_index_constituents.ipynb) | loads the files (bonds, issuers, weights, analytics), the index's official level from FRED, runs the gates, syncs the cache |
| 2.1 | [US High Yield](notebooks/fixed_income/2_index_replication/01_us_high_yield.ipynb) | rebuilds the ICE BofA US High Yield Index from its bonds, against the official index; its spread, yield, duration and ratings |
| 3.1 | [US High Yield factors](notebooks/fixed_income/3_investment_strategies/01_us_high_yield_factors.ipynb) | value, momentum, size and low risk in the index: every fifth of every signal backtested, each signal's best fifth registered |
| 3.2 | [US High Yield backtest](notebooks/fixed_income/3_investment_strategies/02_us_high_yield_backtest.ipynb) | 3.1's signals held as real books, month by month, with trading costs: how much of the edge survives |

Four things to know before running everything:

* the notebooks of folder 1 call the vendors and write to the database: run them to load data, not as a test;
* a strategy notebook registers its run each time. A configuration registered before is not another trial, so running
  it again does not change the trial counts or the deflated Sharpe ratios. The strategy notebooks run to the last price
  loaded, with no hold-out;
* a strategy notebook takes 2 to 15 minutes, 3.8 (all three markets, two periods) up to two hours;
* the machine-learning notebooks (folder 5) take about three and a half hours the first time (on 20 processors and a
  GPU; longer on less) and run in order; afterwards they read what they kept.

### Changing a strategy's weights

Try other weights in a copy of the strategy's notebook, not in the source code: the code's weights are shared by every
market and by notebooks 3.8 and 3.9. The steps are the same in all 21 notebooks 3.1-3.7; only the setting's name
differs.

1. **Copy the notebook** in its own folder (`05_qgarp_momentum.ipynb`), so the original keeps its saved results. The
   rest is done in the copy, in the first code cell.
2. **Import `replace`**, in the cell's first line:

   ```python
   from dataclasses import replace
   ```

3. **Put the new weights in place of the line `config = mk.full_configs(MARKET)[STRATEGY]`.** Name every input the
   strategy should use, not only the ones you change: what is not named is left out. `CHANGES` is one of these three:

   ```python
   # 3.1, 3.2, 3.3, 3.6 and 3.7: here 3.2's five with value doubled. Each notebook's own names are in the table below:
   # start from those (copied into 3.7, this example would drop the learned value it is about)
   CHANGES = dict(factors=(("value", 2.0), ("quality", 1.0), ("momentum", 1.0), ("low_vol", 1.0), ("issuance", 1.0)))
   ```

   ```python
   # 3.4 GARP: the scores inside each of its two steps
   CHANGES = dict(
       growth_weights={"eps_growth": 2.0, "sales_growth": 1.0},
       quality_value_weights={"leverage": 1.0, "roe": 1.0, "earnings_yield": 1.0},
   )
   ```

   ```python
   # 3.5 QGARP: here with momentum added at 20 % and the others scaled down to make room
   CHANGES = dict(
       qgarp_weights={
           "pct_rank_quality_alpha": 0.16,
           "pct_rank_quality_defensive": 0.08,
           "pct_rank_growth_composite": 0.24,
           "pct_rank_value_composite": 0.24,
           "zscore_earnings_revisions_1_mth": 0.08,
           "zscore_momentum_composite": 0.20,
       }
   )
   ```

   and under it, whichever it is:

   ```python
   config = replace(mk.full_configs(MARKET)[STRATEGY], **CHANGES)
   print(config)  # the weights in full: the settings table under the cell cuts them short
   ```

4. **India only:** the notebook runs the strategy a second time, on NSE's Nifty 500. Replace the line that starts
   `nse_config =` too, or it compares your weights with the old ones:

   ```python
   nse_config = replace(mk.full_configs("India (NSE)")[STRATEGY], **CHANGES)
   ```

5. **Run all the cells**, then correct the copy's introduction, which still describes the original weights.

What each notebook weighs now, and what else it can:

| | Setting | Weights now | Can be added |
|---|---|---|---|
| 3.1 | `factors` | `quality`, `issuance`, `earnings_value`, `consensus_revisions`: 1 each | the factors of 3.2 and 3.3, `cash_flow_yield`, `dividend_yield`, `accruals`, `residual_momentum`, `magic_formula`, `high_beta` |
| 3.2 | `factors` | `value`, `quality`, `momentum`, `low_vol`, `issuance`: 1 each | as 3.1, and 3.1's own |
| 3.3 | `factors` | 3.2's five and `earnings_surprise`: 1 each | as 3.2 |
| 3.4 | `growth_weights` | `eps_growth`, `sales_growth`: 1 each | nothing: the published rules have these only |
| | `quality_value_weights` | `leverage`, `roe`, `earnings_yield`: 1 each | nothing |
| 3.5 | `qgarp_weights` | `pct_rank_growth_composite` 0.3, `pct_rank_value_composite` 0.3, `pct_rank_quality_alpha` 0.2, `pct_rank_quality_defensive` 0.1, `zscore_earnings_revisions_1_mth` 0.1 (no data before November 2026, so the backtest hardly sees it) | `zscore_momentum_composite`, `zscore_consensus_revisions_1_mth`, `zscore_consensus_revisions_4_mth` |
| 3.6 | `factors` | `value`, `quality`, `momentum`, `low_vol`: 1 each | as 3.2 |
| 3.7 | `factors` | 3.2's five, with `ml_value` (the learned score) in place of `value`: 1 each | as 3.2 |

Worth knowing first:

* **Only the proportions matter**: 2, 1, 1 is half, a quarter and a quarter. A higher score is always the better one, so
  no weight is negative. To drop an input, leave it out. A misspelt name stops the run with the list of the valid ones.
* **`factors` is pairs in brackets**, as above; the other settings take `{name: weight}`.
* **`ml_value` is for 3.7 only**, the one strategy whose model is trained early enough for a book from 2004.
* **Each new set of weights is one more trial.** It is registered in the database `.env` names (the shared one, on
  Azure) and lowers the deflated Sharpe ratio of its family for everyone who uses it. The more sets are tried, the
  likelier the best one is luck: decide on the weights, and why, before running them. The same proportions in other
  numbers (4, 2, 2) count as a new trial too, and so does another order of `factors`.
* **To adopt the weights for good**, change the strategy's function in
  [markets.py](src/equity_research/strategies/markets.py), as a change to the code ([CONTRIBUTING.md](CONTRIBUTING.md)):
  it changes every market and notebooks 3.8 and 3.9, whose saved results are then out of date.
* **`eqr quarterly-list` follows neither**: the weights it trades are set in `config()` in
  [quarterly_list.py](src/equity_research/strategies/quarterly_list.py), and a test fails until it is changed with them.

The bond notebooks 3.1 and 3.2 need none of this: their weights are written in the first code cell of each
(`FACTOR_WEIGHTS` and `REGIME_WEIGHTS`), so change them there, in a copy.

## Loading data

A restored database is complete up to its last load. To add new data you need your own access to the vendors: LSEG
Workspace signed in on the same computer, and a contact for the SEC (`EQR_SEC_USER_AGENT` in `.env`). One command brings
everything up to date, checks it and updates the cache:

```powershell
uv run eqr refresh
```

It continues from what the database holds, the vendors' own files included, so no other folder is needed. The SEC's
filings (13 GB) are the exception: they are not in the database, and a load that needs one downloads it again, free.

**From nothing**, without a backup: give the new database a name (`EQR_DB_NAME` in `.env`) and run notebook 1.1, which
creates it, loads every source, runs the quality checks and builds the cache, explaining each step. `uv run eqr build`
does the first two alone; `eqr checks` and `eqr sync-cache` follow it.

### The commands

```sh
uv run eqr sources           # every data source: what it supplies, what it needs, whether this build runs it
uv run eqr probe             # each source of this build answers questions with known answers (before a long load)
uv run eqr create-database   # an empty database with its tables, named by EQR_DB_NAME (`eqr build` does it too)
uv run eqr build             # every source in the preferences (EQR_SOURCES), from nothing or continuing a build
uv run eqr refresh           # every source, incrementally, then the gates, the cache and the clean-up (daily)
uv run eqr checks            # the data quality gates
uv run eqr audit             # every architecture rule and the fitness for research, year by year (read-only)
uv run eqr sync-cache        # refresh your local research cache
uv run eqr prune-raw         # remove superseded copies of public files (the SEC's bulk file) from the raw zone
uv run eqr store-raw         # put the vendors' files landed before the database kept them into it (once per database)
uv run eqr load-lseg         # one source alone (--market UK or IN for London, India) - also load-norgate, load-sec,
                             #   load-benchmarks, load-financedatabase, load-tiingo, load-simfin, load-estimates; and
                             #   probe-lseg, probe-lseg-uk, probe-lseg-in, probe-norgate, probe-tiingo, probe-simfin,
                             #   probe-estimates
uv run eqr load-sec-text --tone --tone-device cuda
                             # filing index, annual reports (10-K) and their text measures; --tone adds FinBERT
uv run eqr load-rules        # the repository's strategy rule sets (QGARP's cleaning limits...) into the shared
                             #   tables research.rule_set / research.strategy_rule; a loaded set is never changed
uv run eqr load-corrections  # corporate actions no vendor recorded (ingest/corrections/corporate_actions.csv:
                             #   Alphabet's class C shares of 2014...), written under vendor `repository`
uv run eqr load-nse          # the Nifty 500's own history from NSE's files (after the India load; --no-fetch
                             #   replays what is landed): index NIFTY500 under vendor `nse`, beside our IN500
uv run fir load-ice          # bonds: ICE's month-end index files in EQR_ICE_DIR, new ones only (then fir checks);
                             #   fir load-index-levels adds the official index level, fir reload-ice reads the
                             #   loaded files again after the tables gain a column
uv run eqr copy-database "localhost\SQLEXPRESS" quant_research
                             # copy a local database into the empty one the settings choose (Azure) - every asset
                             #   class's tables, on the same migration history - checked per table
uv run eqr quarterly-list --cash 100000
                             # the India QGARP orders for a small account, in whole shares (below)
```

### The sources

| Source | Supplies | Needs |
|---|---|---|
| `refinitiv` (LSEG) | US: index members with history, listings and codes, sectors, daily prices, dividends and splits, share counts and float, statements | LSEG Workspace signed in; a full build uses ~7,900 of its 10,000 daily requests and resumes if stopped |
| `estimates` (LSEG) | analysts' estimates (I/B/E/S): monthly consensus history, reported actuals, revision counts | LSEG Workspace; ~400 requests from nothing (revision counts only for the latest month end) |
| `refinitiv_uk`, `estimates_uk` (LSEG) | London: FTSE 100 / 250 / SmallCap members, official closes in pence, dividends, splits, share counts, half-yearly statements as first reported, estimates in pounds | LSEG Workspace; ~4,000 requests from nothing |
| `refinitiv_in`, `estimates_in` (LSEG) | India (NSE): shares listed and retired, official closes in rupees, dividends, bonus issues, quarterly statements, estimates; the India 500 is derived from them by our own rule | LSEG Workspace; ~9,700 requests from nothing |
| `norgate` | index members with history, listings incl. delisted, unadjusted prices, splits and dividends, GICS | Norgate Data Updater with a subscription |
| `sec` | company accounts as first reported, with every correction | a contact name and e-mail (the SEC asks for one) |
| `yahoo` | benchmark index levels and funds (^GSPC, SPY, RSP, ^SPXEW, SPTM, SPGP, ^SP400, ^SP600) | nothing |
| `financedatabase` | codes (ISIN, FIGI, Yahoo symbol), where a company is run from, its own sector labels | nothing |
| `tiingo` | unadjusted prices, dividends and splits for listings other sources found, cross-checked | an API key |
| `simfin` | standardised statements, banks and insurers included; its own sector labels | an API key |
| NSE's own files (`eqr load-nse`, run by hand) | the Nifty 500's members since 1998, as NSE published them | nothing; research use only |

The default build runs `refinitiv, estimates, refinitiv_uk, estimates_uk, refinitiv_in, estimates_in, yahoo,
financedatabase, sec, repository` (the repository's own corrections, last), in that order - about 22,000 LSEG requests,
so three days of its allowance; a build stopped by the allowance continues the next day. Choosing others is a setting:
a build without LSEG, for example, has these lines in `.env`:

```
EQR_SOURCES=norgate,yahoo,financedatabase,sec
EQR_PRICE_VENDORS=norgate
EQR_MEMBER_VENDORS=norgate
```

Filing text is loaded apart (`eqr load-sec-text`, notebook 1.3): the SEC's filing index, every annual report since
2003 (about 10 GB of documents, kept in the raw zone) and their text measures, with the Loughran-McDonald dictionary
from Notre Dame's SRAF; all free.

## The quarter's orders for a small India account

QGARP (notebook 3.5) held in 20 names, traded by hand once a quarter. `eqr quarterly-list` prints what to sell, keep and
buy; it places no order, registers no run and writes to no database. After the last close of March, June, September or
December, with LSEG Workspace open:

```sh
uv run eqr refresh                                                # prices, accounts and members; stops if a check fails
uv run eqr quarterly-list --cash 100000 --out data/books/india/2026-12.csv                  # the first time
uv run eqr quarterly-list --cash 1200 --holdings data/books/india/holdings.csv --out data/books/india/2027-03.csv
```

* `--holdings` is a CSV with the columns `ticker,shares` (NSE symbols or ISINs), copied from the broker each time: a
  split or a bonus changes the count. `--cash` is the money in the account that is not invested.
* `--remove TICKER=reason` takes a name out and the next-best takes its place: `pending_deal`, `restatement`,
  `data_error`, `news_event` or `cannot_trade`. Nothing can be added - that would be another strategy.
* **Read `LOOK AT THESE FIRST`, when it is there, before anything else.** `CHECK: price went from ...` is most often a
  split that is not on file yet: the share then looks many times cheaper than it is (Bosch, December 2026).
  `CHECK: demerger...` means the accounts may still be the company's from before it split up. Look the company up, and
  leave it out with `--remove TICKER=data_error` if so.
* It refuses to make a list before the quarter is over, more than a month after, or from prices that stop before the
  quarter does. `--on YYYY-MM-DD` previews another day. `--account nri` charges a non-resident's brokerage.

## Settings

Everything is optional but the database, and set in `.env` (copied from `.env.example`) or as an environment variable,
which wins. The full list, with defaults, is at the top of [settings.py](src/research_core/settings.py); which vendor
supplies what is in [preferences.py](src/equity_research/preferences.py).

* **Which database.** `EQR_DB_TARGET=local` is `quant_research` on this computer, with your Windows login. `azure`, the
  default without a `.env`, is the shared one, with the address and login you stored in the keyring (Quick start,
  step 3). Changing this one line switches every notebook and command; each database then needs its own cache (step 4).
* **Vendor keys** go in the keyring too: `uv run eqr set-key tiingo|simfin`.
* **Files.** Each database has a folder of its own, `data/local/<name>/` or `data/azure/<name>/`: `cache` (the research
  cache), `raw` (vendors' files) and `research` (results kept between notebooks). All of it can be made again: deleting
  it costs time, not data.
* **Optional packages.** `uv sync --all-groups` installs them all: `ml` (LightGBM, Optuna: notebook 5.4), `deep` (torch:
  5.7, 5.8), `text` (FinBERT: 1.3) and `vendors` (Norgate). On Windows torch is its CUDA build and uses the processor
  when there is no GPU. With pip: `pip install -r requirements.txt`, the same versions.

## How it fits together

```
vendors ──> raw zone ──────────────────> canonical model ──────────> local cache ──────> research
            the answers, unchanged        SQL Server / Azure SQL       Parquet + DuckDB     panels, factors,
            one ingest.batch per answer   core / equity / fixed_income per researcher       backtests, registry
                                          facts as reported
```

* **Canonical model** - issuers and listings with an identifier history; unadjusted prices and corporate actions;
  accounting facts as reported, every version dated by publication. No vendor field reaches research code.
* **Research** - adjusted prices, total returns, trailing-twelve-month figures and ratios are computed at each
  decision date from facts known strictly before it.

## A backtest

```python
from research_core.data.db.engine import get_engine
from equity_research.data.cache import ResearchCache
from equity_research.strategies.factor_strategy import StrategyConfig, run_strategy

cfg = StrategyConfig(family="value_quality_ls", universe="SP1500", factors=(("value", 1.0), ("quality", 1.0)))
result = run_strategy(ResearchCache(), cfg, engine=get_engine())  # fenced, backtested, registered
result.metrics  # cagr, vol, sharpe, max_drawdown, turnover, trials, deflated_sharpe
```

## Project layout

```
src/
  research_core/            shared by every asset class - it imports none of them
    settings.py             which database, data folder, hold-out start (environment, then .env, then the keyring)
    charts.py               the notebooks' charts
    data/                   db/ (engine, the shared tables, change-only upserts, migrations, database copy),
                            raw_store (the vendors' files), ops (job runs, writer lock), quality (checks as gates),
                            identity (issuers, listings, identifiers), cache (the research cache), artifact_store,
                            calendars
    engine/                 backtest (books to returns), portfolio (scores to weights), tilt (a benchmark plus tilts
                            on a risk model), allocation, quantiles (does a score sort the stocks?), registry
                            (runs, trials, deflated Sharpe, hold-out), finish (a run measured and registered)
    analytics/              performance/ (metrics, tracking, periods, holdings), risk/ (statistics),
                            signals/ (labels, evaluation, validation)
  equity_research/          everything that knows about shares - it imports research_core only
    cli.py                  the `eqr` command
    preferences.py          which vendor supplies what
    data/                   the equity tables, the research cache's table list, the artifact store bound to the
                            returns method, reads, panels, accounting, ratios, compare, sectors, universe (a
                            backtest's data)
    ingest/                 vendors/<vendor>/ adapters, membership, reference, classification, countries, corrections
    pipelines/              sources, load_<vendor>, load_estimates, load_sec_text, load_rules, load_corrections, refresh
    quality/                the equity gates; the audit
    strategies/             markets (the seven strategies in each market), factors, factor_strategy, construction,
                            learned_value, garp, qgarp (with qgarp_estimates, qgarp_math), quarterly_list, rules, runs
    analytics/              indices, dashboard, screen, strategy_report (what 3.1-3.7 show about a run), risk/ (the
                            BFRE factor risk model, a portfolio's risk)
    ml/                     the machine-learning plan: study (what folder 5's notebooks share), features, models,
                            strategies, their assessment
    research/               helpers for the notebooks only
    regression.py           the regression check: strategies and the risk model measured again
  fixed_income_research/    bond indices from their constituents - it imports research_core only
    cli.py                  the `fir` command
    data/ ingest/ pipelines/ quality/ analytics/ strategies/    see its README
migrations/                 Alembic: one database, one history for every asset class
notebooks/equity/           the five folders above;  notebooks/fixed_income/  1.1 to 3.2
docs/                       ARCHITECTURE.md (the design), ML4T_PLAN.md (the machine-learning plan and its log),
                            STRATEGY_REVIEW.md (where each strategy stands today, and the review behind them)
tests/                      unit/ (pure) and integration/ (a scratch database on a local SQL Server)
```

**Dependency rules** (checked by `tests/unit/test_dependency_rules.py`, part of the unit tests):

1. `research_core` imports no asset-class package;
2. the asset-class packages (`equity_research`, `fixed_income_research`) never import one another - what two of
   them need moves to `research_core`;
3. `equity_research/research/` holds helpers for the notebooks only: nothing in `src` or `tests` imports it.

## Adding an asset class

1. **A package** `src/<asset>_research/` (`__init__.py` with `ASSET_CLASS = "<asset>"`, `py.typed`); name it in
   `pyproject.toml` (`[tool.hatch.build.targets.wheel] packages`), in `ASSET_CLASSES` of
   `tests/unit/test_dependency_rules.py` and in `PACKAGES` of `tests/unit/test_database_layout.py`.
2. **Tables** in its own `data/schema.py`, all in the database schema named after the asset class, defined on
   `research_core.data.db.schema.metadata` and reusing the shared ones (`core.issuer`, `core.listing`,
   `core.identifier`: a bond is a listing of an issuer; a crypto asset or an exchange rate a listing without one).
   Register the module in `pyproject.toml` under `[project.entry-points."research_core.asset_classes"]` - that is
   how the migrations, `copy-database` and an issuer merge find its tables - and run `uv sync`.
3. **One migration** under `migrations/versions/` creating its schema and tables and inserting its rows in
   `core.asset_class`, `core.instrument_type` (its kinds of listing), `core.id_type` (its kinds of code) and
   `core.vendor` (its vendors, also in `VENDORS`). The shared tables do not change (docs/ARCHITECTURE.md section 3).
4. **Ingestion**: vendor adapters that land every answer through `research_core.data.raw_store`, write through
   `research_core.data.db.upsert` inside `research_core.data.ops.job`, and end with their own
   `research_core.data.quality.Check`s.
5. **Reads**: a `ResearchCache` with its table list, in `cache/<asset class>` (as `equity_research/data/cache.py`),
   and an `ArtifactStore` of its asset class bound to the versions of its own methods (as
   `equity_research/data/artifacts.py`).
6. **Returns and backtests**: build a `date x instrument` total-return panel - for bonds, carry and roll-down
   belong there - and hand it to `research_core.engine.backtest.run_backtest` (`periods_per_year` when it is not
   daily); finish with `research_core.engine.finish.finish_run(..., asset_class=ASSET_CLASS)`, so every asset class's
   runs are registered and deflated alike, and filed under their asset class.
7. **Notebooks** under `notebooks/<asset>/`, numbered folder.position, each saying what it needs and produces.

## How it differs from other open-source projects

Most open-source quant tools are either **backtesting engines** (Zipline, Backtrader, vectorbt, backtesting.py, bt)
or **data access layers** (OpenBB, yfinance, vendor SDKs). An engine simulates trading on the data you give it; an
access layer fetches today's view of a dataset. Neither decides whether that data is fit to backtest on. Delisted
companies dropped from a universe, index members counted before they joined, accounts restated after the fact, a
reused ticker joined to the wrong company - those are left to the user, and each one makes a backtest look better
than it would have been. The platforms that do solve some of this do it inside their own data: QuantConnect LEAN
with the data sold through its cloud, Qlib with a point-in-time store for revised financial reports in its own format.

QuantResearch is the other half: **a data platform first, with the research on top** - and the data is yours, from
the vendors you choose.

| | Typical open-source tools | QuantResearch |
|---|---|---|
| **Who the companies were** | today's ticker list, or the vendor's own ids | a security master: a company (*issuer*) and each share line (*listing*) kept apart, every code (ticker, RIC, CUSIP, ISIN, CIK...) with the dates it was valid - a reused ticker is two companies, never one |
| **Index membership** | today's members, or a bundle you buy | every S&P 500 / 400 / 600, FTSE 100 / 250 / SmallCap and Nifty 500 member since 2000 (LSEG's S&P 400 and 600 histories begin in 2001) with the day it joined and left, rebuilt from the vendor's event history; gates fail on a share counted twice or a member dated before it traded |
| **Company accounts** | the latest restated figures, dated by period end | every figure as first reported and every later correction, each dated by the day it was filed (SEC XBRL, free), a company kept whole across re-registrations; earlier years (before XBRL, 2009-2011) from a second vendor, one vendor per company and date, never interleaved. SimFin's figures are dated by first publication only where the SEC confirms them |
| **Prices** | split-adjusted series, sometimes adjusted again by the tool | real (unadjusted) prices plus every split, spin-off and dividend; adjusted prices and total returns are computed when read, one formula for every vendor |
| **Vendors** | one per project, its field names everywhere | one adapter each behind one canonical model (LSEG/Refinitiv, Norgate, SEC, NSE, Yahoo, FinanceDatabase, Tiingo, SimFin); which vendor supplies what is a setting, and two vendors' prices for one listing are checked against each other |
| **Where a number came from** | rarely recorded | every row names the raw file it came from; each vendor answer is kept unchanged with its request, so a mapping fixed later is re-applied without downloading again |
| **Is the data complete?** | not checked | quality gates after every load: price coverage of members, benchmark coverage, unexplained price jumps, members after their last price, overlapping or premature memberships, facts about periods not yet ended, rows without provenance |
| **Is the backtest honest?** | any number of runs, no record | every run registered (configuration hash, code version, data snapshot, metrics), the number of trials counted into a deflated Sharpe ratio, and a hold-out period that must be opened on purpose |
| **For more than one person** | files on one laptop | one SQL database as the system of record (built and verified locally, then copied to Azure SQL table by table with checksums) and a Parquet / DuckDB copy on each researcher's machine |

**A first check that it works.** Rebuilding the S&P 500 from its members' prices, splits, dividends and share
counts on Norgate's data (2024-10 to 2026-10) tracks the real index closely: by market value 14.48 % a year against
14.72 % for ^GSPC (tracking error 0.86 %, daily correlation 0.9991); equally weighted 10.15 % against 10.34 % for
^SPXEW (0.69 %, 0.9989). [Notebook 2.1](notebooks/equity/2_index_replication/01_sp500.ipynb) runs the same comparison on
the full history.

### What it is not

* **Not an execution simulator.** Portfolios rebalance on daily closes with a cost per trade in basis points; there
  is no order book, no intraday data and no fill model. Where execution detail matters, feed these point-in-time
  panels into an engine such as Zipline or LEAN.
* **Not a trading system** - there is no broker connection.
* **One market, one currency at a time.** A study runs on one universe in its own currency (the S&P 1500 in dollars,
  the FTSE All-Share in pounds, the India 500 in rupees): statements in another currency are converted by the vendor
  or left out, and the research says how many.
* **Not subscription-free for the full history.** The free sources give company accounts (SEC), benchmarks (Yahoo)
  and codes (FinanceDatabase). Index membership with its history and the prices of delisted companies need a vendor
  that has them: LSEG Workspace or Norgate Data.
