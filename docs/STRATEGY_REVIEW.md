# The investment strategies: where they stand, and the review behind them

*Current as of 28 December 2026, when every strategy notebook was rerun on the local database and on Azure with the same
results (prices to 24 December 2026). Notebook numbers are today's (3.1 index tilt to 3.9). Results come from the saved notebooks 3.8 and 3.9 and the
per-market notebooks in `notebooks/equity/3_investment_strategies/`; results that no notebook produces any more are in
their own section at the end, with their date.*

1. [Where the strategies stand](#1-where-the-strategies-stand)
2. [What the review asked for, and what is in use](#2-what-the-review-asked-for-and-what-is-in-use)
3. [The items one by one](#3-the-items-one-by-one)
4. [Tests of November 2026 that no notebook repeats](#4-tests-of-november-2026-that-no-notebook-repeats)
5. [Left open](#5-left-open)

## 1. Where the strategies stand

Active return a year after costs, against each market's own index (the index tilt against the cap-weighted universe it
tilts, the US's GARP against the S&P 500). In brackets, the t-statistic of the mean monthly difference: about 2 or more
is unlikely to be chance alone, for one test; bold marks those. The settings are the same in every market
(`equity_research.strategies.markets`); they were designed on the US.

| Strategy | US 2004-2024 | UK 2004-2024 | India 2004-2024 | US 2025-26 | UK 2025-26 | India 2025-26 |
|---|---|---|---|---|---|---|
| 3.1 index tilt | +0.3 % (0.5) | +0.7 % (1.6) | **+1.5 % (2.8)** | +2.2 % | +1.9 % | +0.5 % |
| 3.2 multi-factor | +0.2 % (-0.1) | +1.1 % (1.0) | +1.8 % (0.7) | -0.5 % | +0.4 % | -1.3 % |
| 3.3 multi-factor + earnings surprise | +0.4 % (0.2) | +1.1 % (1.0) | +1.4 % (0.5) | -3.9 % | +0.4 % | -2.3 % |
| 3.4 GARP | -0.2 % (0.2) | +1.3 % (0.9) | **+3.8 % (2.0)** | -1.4 % | -5.0 % | +2.0 % |
| 3.5 QGARP | -0.1 % (0.4) | +1.6 % (1.1) | **+6.5 % (3.2)** | -2.7 % | +0.3 % | -1.7 % |
| 3.7 multi-factor + learned value | +0.4 % (0.2) | +0.8 % (0.8) | +1.8 % (0.7) | +0.7 % | -1.6 % | -4.4 % |

The long-short book (3.6) holds no market, so it is judged by its Sharpe ratio, 2004-2024: US 0.36, UK 1.14, India
1.05. India's is a spread no investor could hold, as hardly any shares are lent there.

* **The US shows no edge.** Over 2004-2024 no long-only strategy is ahead of its index by more than 0.4 % a year, and
  no t reaches 1.
* **India is where the evidence is:** QGARP, the index tilt and GARP. On NSE's own Nifty 500 instead of our India 500
  the three stand (2004-2026: t of 3.3, 2.2 and 2.1; notebook 3.9). The UK's index tilt comes close: its t is 1.6, and
  1.9 with the years to 2026.
* **The index tilt is the steadiest.** It is the only strategy ahead in all three markets in both periods, and its
  tracking error is 2.1 to 2.6 % a year where the others' is 4 to 11 %. It holds part of its index, not all of it: on
  average about 200 of 1,504 names in the US, 80 of 473 in the UK and 163 of 499 in India.
* **Costs decide the small edges.** At twice the assumed costs the index tilt's active return over 2004-2026 falls to
  -0.21 % in the US, -0.63 % in the UK (stamp duty) and +0.45 % in India; India's QGARP keeps +4.0 %.
* **The UK's 3.3 is its 3.2:** London companies report half-yearly, and the earnings surprise needs quarters, so it
  scores nobody there.

What to keep in mind when reading these numbers:

* **Nothing is unseen any more.** The years from 2025 were the hold-out. They were opened on 23 December 2026 (3.4 and
  3.5 had opened the US ones on 14 November), and the sign of the active return agreed with 2004-2024 in 12 of 21
  cases. Two years are too few for a t-statistic: read the sign and the size only. New months are the next clean test.
* **The index tilt's figures are good to about a tenth of their size, no better.** It trades a share only when it has
  drifted 25 % from its target, so a large share just inside or just outside that line sends the book another way for
  years. Moving the line by a hair, between 24 % and 26 %, moves the 2004-2026 t from 1.8 to 2.2 in the UK, from 2.4 to
  2.8 in India and from 0.8 to 1.0 in the US (28 December 2026). India's evidence survives that; the UK's sits on the
  border.
* **A small repair of the data moves the small edges too.** Giving two companies (Sysco and IG Group) their accounts
  back, on 28 December 2026, moved the UK's 3.7 from +1.1 % to +0.8 % a year and the US's from +0.2 % to +0.4 %, and
  the t of the UK's index tilt from 1.8 to 1.6. An edge of that size is not to be relied on.
* **There were 21 tests** in the 2004-2024 comparison, where chance alone gives about 0.5 with a t of 2 or more.
* **The deflated Sharpe ratios in the notebooks flatter.** They count the trials registered since 26 December 2026,
  when the registry of runs was emptied. Many more were run before: 48 of the multi-factor family, 24 of QGARP, 13
  of GARP, 13 of long-short and 10 of the index tilt.

## 2. What the review asked for, and what is in use

On 20 November 2026 the strategy notebooks of the time (all of today's but the index tilt) and the code behind them
were reviewed. The scores carry some real information, the review found, but the books lose most of it to sector, size
and beta bets, and several measurements were wrong. Its order of work: fix the measurements, change how the books are
built, prune the signals, then test one written specification once and repeat it on another market.

Errors were fixed outright, so every strategy has those fixes. Everything else became a **setting** whose default is the
earlier behaviour, so a strategy uses it only where its settings say so:

| Strategy | What it takes from the review |
|---|---|
| 3.1 index tilt | **all of it**: it is the specification the review led to (its first name was "revised long-only") |
| 3.2, 3.3 multi-factor | the fixes only |
| 3.4 GARP | the fixes only (S&P's published rules) |
| 3.5 QGARP | the fixes only, with the original's weights. Its revisions input (10 % of the score) is empty for past dates since R1.1, and an empty input counts as the middle rank |
| 3.6 long-short | the fixes only: it is the original four-factor book. The rebuilt one did not pass (section 4) |
| 3.7 learned value | the fixes, and training from 2000 (R1.2). It uses the first learned score, not the steadier one (R3.6) |

## 3. The items one by one

The review's own numbers carry an R, so that R3.6 is not mistaken for notebook 3.6.

### Measurements

| # | The review | Checked on the data | Done |
|---|---|---|---|
| R1.1 | revision counts may be a snapshot (look-ahead) | **Confirmed.** 99.97 % of month-to-month revision counts are unchanged and 99.6 % equal the listing's latest: GE 21 raised / 0 lowered, Exxon 20 / 2, JPMorgan 0 / 6 in every June from 2000 to 2026. LSEG answers `TR.NumEstRevisingUp` / `Down` with the day's counts whatever `SDate` names. | Research reads only counts loaded within 31 days of their date (`qgarp_estimates.live_revisions`, `schema.REVISION_LIVE_DAYS`); the loader asks no older month end (`load_estimates.revision_days`); the audit lists the snapshot rows (`estimates` area). |
| R1.2 | learned value compared over different dates | Confirmed by the code: a model needs eight training dates with a complete year-ahead outcome, so with training from 2006 the first score is 2007 and the book held cash 2004-2006. | `run_strategy` refuses a book empty on any rebalance date (`EmptyBookError`, naming its first holding date). Setting `train_from`: 3.7 trains from 2000, so every score exists from 2004. |
| R1.3 | the factor mix is not equal-weighted; missing factors favoured | The mechanism is in `factors.combine` (a mean of z-scores, a missing one skipped). | Setting `mix="standardised"`: each factor z-scored again, a missing factor counted as neutral. A fix for all: EBIT / EV is missing where EV <= 0 (`ratios.py`), as FCF / EV was. |
| R1.4 | benchmark against our own cap-weighted index | SPTM tracked other indices until 2020 (SSGA). | Setting `benchmark`: `cap_weighted` / `equal_weighted` (the universe rebuilt from its members) or a fund's symbol. |
| R1.5 | a one-day spike in mid-2020 | **Not a price error.** The long-short book lost 8.5 % on 5 June and 15.5 % on 8 June 2020, then gained 10.6 % and 8.3 %: distressed energy shares in its short leg squeezed in the "junk rally" (Valaris $0.35 to $2.19, Noble +161 %), all real moves. What made it hurt was the book's size: 179 % long and 94 % short that day. | No data fix; a check for one-day reversals would flag genuine moves (March 2020 has dozens). |
| R1.6 | write-ups out of step with outputs | Confirmed in five of the six notebooks. | Findings are printed from the results in every strategy notebook, so they cannot drift from them. |

### Portfolio construction

`research_core/engine/tilt.py` builds a book as **the benchmark plus active tilts on a factor risk model** (Grinold
and Kahn): each name's tilt is proportional to its score over its specific risk, subject to no active beta, no
exposure to chosen factors (sectors, size), a cap per name, never short (long-only), and scaled to a budget of
predicted active risk. It is solved exactly (a quadratic programme with a diagonal Hessian, by damped Newton steps on
its dual) and tested on a synthetic market. `equity_research/strategies/construction.py` feeds it notebook 4.2's risk
model and the universe by market value; a strategy uses it with `construction="tilted"`.

| # | The review | Done |
|---|---|---|
| R2.1 | hold beta at 1, judge on alpha | the tilted construction has no active beta by constraint; alpha is shown in every summary |
| R2.2 | remove the sector bet | sector-neutral tilts; setting `within_sectors` ranks each factor within GICS sectors (`factors.within_groups`) |
| R2.3 | remove the size bet | size-neutral tilts (the risk model's Size style) |
| R2.4 | build the books with the risk model | `construction="tilted"`, settings `risk`, `max_active`, `neutral`, `gross` |
| R2.5 | use the bottom of the ranking | a tilted book underweights the worst names down to zero; a quantile book can hold "the index less its worst fifth" (`enter=0.8`, `weighting="market_cap"`) |
| R2.6 | spend active risk in mid and small caps | not a setting: the tilts follow score over specific risk within the per-name cap. The index tilt's active share is 54 % in the US, 39 % in the UK and 36 % in India |
| R2.7 | cap single-name weights | `max_weight` for quantile books (`portfolio.capped`); `max_active` for tilted ones |

### Signals

| # | The review | Done |
|---|---|---|
| R3.1 | reweight QGARP towards quality and consensus revisions | tested once, not adopted (section 4) |
| R3.2 | narrow the growth composite to sustainable growth | not built |
| R3.3 | value on earnings and cash flow, within sectors | factor `earnings_value` (EBIT / EV, earnings / price, FCF / EV); used by the index tilt |
| R3.4 | momentum and low volatility out of the long-only mix | the index tilt leaves them out |
| R3.5 | test the 4-month consensus revision | factor `consensus_revisions` (used by the index tilt) and QGARP input `zscore_consensus_revisions_4_mth`. It replaces 28 % of its top fifth a month where the 1-month version replaces 70 % |
| R3.6 | stabilise the learned value score | factor `ml_value_rank`: a rank target, depth-3 regularised trees, five seeds averaged (`learned_value.learned_value_rank`); tested, not adopted (section 4) |

### Long-short, turnover and costs

| # | The review | Done |
|---|---|---|
| R4.1 | replace the beta-neutral leg scaling | `construction="tilted"` with `long_only=False`: dollar-, beta-, sector- and size-neutral, gross capped (`gross`). Tested, did not pass (section 4) |
| R4.2 | combine factors as separate sleeves | not built: the standardised mix on a neutral construction is the alternative tested |
| R4.3 | adopt notebook 5.5's construction | the tilted construction is that idea (the risk model's covariance) with neutrality constraints |
| R4.4 | cut the turnover | setting `drift_band`: a holding within that fraction of its target is not traded back at a rebalance (`backtest.banded`); the index tilt uses 25 %. Staggered quarterly rebalancing: not built |
| - | stress the trading costs | every strategy notebook reports its active return at twice the costs; setting `cost_multiplier` reruns a book at any multiple |

## 4. Tests of November 2026 that no notebook repeats

*Runs of 20 November 2026, 2004-2024 unless said. The notebooks that made them are in git history, commit `08f6f6a`;
their runs are no longer in the registry. The data has moved a little since (closed-end funds left the
UK universe, a tie between accounts published together was fixed, and shares that joined or left an index got their full
history back), so a rerun would not match to the last digit.*

**The index tilt's first run did not pass its own test.** Of the three conditions written before it ran, one held: on
the S&P 1500 the active return was +0.41 % a year with a t of 0.73, where the pass mark asked 1.0, and doubling the
costs turned it negative. The FTSE All-Share, with the settings unchanged, gave +0.99 % (t 2.24). India was not loaded
yet. Today's figures in section 1 say the same of the US and the UK.

**The rebuilt long-short book did not pass.** Market-neutral as built - a beta to SPY of -0.00 (the original +0.19),
volatility 3.8 % (16.4 %), worst fall -23 % (-50 %) - but a Sharpe ratio after costs and borrowing of 0.27 against the
original's 0.35. With no beta, sector or size bet it earns only what its signals earn, and they lost five years
running, 2016-2020. Part of the original's Sharpe ratio was the market's.

**QGARP reweighted: the direction the review expected, not evidence.** S&P 1500:

| QGARP weights | return a year | active return against SPTM | t |
|---|---|---|---|
| the original's | 10.1 % | -0.1 % | +0.34 |
| 4-month consensus revisions in the revisions' 10 % | 10.4 % | +0.1 % | +0.48 |
| weight moved to quality (45 %) and the 4-month consensus revisions (25 %) | 11.2 % | +0.8 % | +0.88 |

**What the revision counts' look-ahead was worth (R1.1).** Read as a history, the counts were the strongest signals in
the book: the 4-month breadth's best tenth beat the S&P 1500 by 7.5 % a year (t 6.7), with a month-to-month rank
autocorrelation of 1.00 - the mark of a snapshot. Without them QGARP on the S&P 1500 fell from 11.0 % to 10.4 % a year
(2004 to November 2026), and on the S&P 500 from 13.5 % to 12.9 % (2010 to November 2026).

**Learned value against the formula, over the same dates (R1.2, R3.6).** Alone, S&P 1500: formula value -0.3 % a year
against SPTM, learned value -1.4 %, the steadier learned value -1.2 % (turnover 1.7 instead of 2.9). The learned
score's earlier lead came from comparing different dates. Inside the five-factor book it gave 10.7 % against 10.5 %.

**Single signals.** Free-cash-flow yield's top tenth beat the S&P 1500 by 3.0 % a year (t 2.0), the strongest of the
extra signals tested, yet it added nothing to the cap-weighted book; the index tilt uses it inside `earnings_value`.
The 4-month consensus revision had a t of +2.23 on the S&P 1500 (2004-2026) and +1.18 on the S&P 500 (2010-2026).

**Ties between accounts.** QGARP on the S&P 1500 once differed by up to 0.007 points of return a year between
identical runs: LSEG back-filled some companies' early actuals with one announcement time, and the code took whichever
came first. The latest year now wins, by a stable sort, with a test in every row order. The same mistake in reading
accounts (`accounting.as_of`) was fixed on 26 December 2026.

## 5. Left open

* Not built: R3.2 (a sustainable-growth composite), R4.2 (factor sleeves), staggered quarterly rebalancing.
* The revision counts stored for past dates are still in the database. Research does not read them, and the audit's
  `estimates` area lists them; deleting them is the owner's decision.
* The regression check (`equity_research/regression.py`) needs a new baseline: the old one was of runs that are gone.
