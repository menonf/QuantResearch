# fixed_income_research

Bond indices from their constituents, month end by month end, on top of `research_core`. It never imports
`equity_research`: what both need is in `research_core`.

## What is here

```
data/        schema (the bond tables, in the database schema `fixed_income`), cache (the research cache's table
             list, in cache/fixed_income),
             index_data (one index as monthly panels, or as one row per month end and bond)
ingest/      ice (ICE's constituent files -> canonical rows), fred (official index levels), reference (the indices)
pipelines/   load_ice (a folder of files, new ones only), load_index_levels (FRED)
quality/     the fixed income gates
analytics/   replication (an index rebuilt from its members; what it is made of)
strategies/  factor_model (the credit desk's model, as its notebook FI_factor.ipynb has it: four factors, a composite
             and regime composites, quintile baskets with bucket 1 the best, each signal's best bucket registered),
             credit_backtest (those signals held as books, walked forward month by month through the engine:
             QGARP's buffered best fifth, leavers at the index's return, costs; the bridge from 3.1's measure),
             factors and factor_strategy (the platform's own version: calendar windows, fifth 5 the best, costs,
             leavers at the index's return)
cli.py       the `fir` command: load-ice, reload-ice, load-index-levels, checks, sync-cache
```

## The data

One Excel file per index and month end from ICE's Index Viewer, named `<index>-<MMDDYYYY>.xlsx`
(`H0A0-01312019.xlsx`), in the folder named by `EQR_ICE_DIR`. Files arrive in any order; a file loaded before is
skipped; `fir reload-ice` reads every file loaded before again from the raw zone, after the tables have gained a
column. Four facts about them shape the model (`ingest/ice.py` has the detail):

1. the file of a month end holds the index **after** that day's rebalance - next month's members and weights, with
   each bond's analytics and its return over the month just ended;
2. a bond that left at that rebalance is in no file for its last month, so about 2 % of the index's weight has no
   return each month - measured by a gate and by notebook 2.1, not hidden;
3. an issuer is ICE's ticker (a company and its financing subsidiaries); ICE classifies each bond, so its four
   industry levels are kept with the bond's analytics, and the issuer's (with its country) are those of its largest
   bond where its bonds disagree;
4. a weekend month end may come as a file dated the Friday before (October 2026: `H0A0-10302026.xlsx`, titled
   `H0A0 for 10/30/2026 ( November Universe )`): it loads as that month end's, unless the month end has a file of
   its own.

## What it reuses from research_core

The database engine and migrations, the raw zone (every file landed unchanged, every row naming its batch), job
runs and the writer lock, change-only upserts, the security master (a bond is a `core.listing` of a `core.issuer`,
with its ISIN and CUSIP in `core.identifier`), the quality-check framework, the research cache mechanism, the
performance and tracking statistics (`periods_per_year=12` for monthly returns), the backtest engine and quantile
books, the run registry (`finish_run`: runs filed under `fixed_income`, trials counted, the hold-out fenced) and the
charts.

## Notebooks

`notebooks/fixed_income/`: 1.1 loads the files, 2.1 rebuilds the US High Yield index, 3.1 runs the desk's credit
factor model on it (family `credit_factor_model`; the earlier runs of `factor_strategy` are the family
`credit_factors`), 3.2 holds 3.1's signals as books walked forward through the engine, as the equity strategies are
held (QGARP's rules: the best fifth bought, kept inside the best 30 %, 25 bp a trade; family `credit_backtest`) and
bridges 3.1's numbers to theirs.

## Not built yet

Risk beyond the provider's own durations (a bond risk model). See the top-level README, *Adding an asset class*, and
`docs/ARCHITECTURE.md`.
