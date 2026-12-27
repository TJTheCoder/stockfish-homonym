# Split-proxy dollar-ADV correction

**Status: the split-aware results saved before 2026-12-26 are superseded.**
Fifty-four direct result JSON files and 13 dependent position, risk, and
participation JSON files have been marked invalid; two candidate-matrix
aggregates are marked partially affected. Do not use their split-aware
Sharpes, eligibility counts, participation estimates, or action audits as
current corrected results. Fresh runs are recorded in the two
`factor_corrected_adv_*` artifacts in this directory; see the results table
below once the replay batch is complete.

## What was wrong

The Yahoo Finance panel requests auto-adjusted OHLCV. Historical OHLC prices
and share volume are already adjusted for stock splits. Their product
(`close * volume`) is therefore invariant to the change in share units, though
the auto-adjusted close can still carry dividend adjustments. It remains a
split-invariant ADV proxy rather than exact as-traded turnover. The
partial reverse-split proxy correctly multiplied historical prices by known
later split ratios to approximate the pre-event price basis, but it also
multiplied `close * volume` by those ratios. That second adjustment distorted
average dollar volume and the volume-surge feature.

The defect affected split-aware eligibility in the factor walk-forward,
execution-stress, and AMAGO action-replay paths. It did not alter ordinary
walk-forward runs that did not pass reverse-split actions. The corrected helper
now applies the split factor to price eligibility only; dollar ADV and dollar-
volume signals use Yahoo's split-adjusted `close * volume` unchanged. A
regression test checks both forward- and reverse-split share-basis examples and
rejects mismatched input shapes.

## Corrected replay results

| Screen | Delay | Fee / side | Fold test Sharpes | Combined Sharpe | Return | Max drawdown | Five-session bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| $5 price / $50M ADV, rule selected on fold-one validation and frozen | 0 | 5 bp | 0.98, 1.89 | 1.45 | 234.3% | -36.4% | [0.21, 2.96] |
| $5 price / $10M ADV, rule selected on fold-one validation and frozen | 0 | 5 bp | 1.96, 2.55 | 2.23 | 2,436.4% | -63.1% | [0.89, 4.02] |

The first corrected $50M ADV run is below 1.5 combined Sharpe and below 1.5
in its first test fold. Its selected validation rule was five-session close
momentum, short the high-scoring tail, four names, and a 50-session SPY gate.
The two test folds are fixed and have been repeatedly inspected during this
project, so this result is a corrected historical replay, not a fresh holdout.

The corrected $10M run selected 20-session range reversal, short the high
score tail, four names, and the same SPY gate. Its large 2.23 point estimate
comes with a 63.1% maximum drawdown, 93.9% annualized volatility, -1.35 return
skew, and 10.58 Pearson kurtosis. A 10,000-draw moving-block analysis gave a
five-session Sharpe interval of [0.89, 4.02] and an IID-moment PSR estimate of
0.824 for Sharpe at least 1.5; the latter assumes independent returns and is
not a probability of future success. At 25 bp per side the fixed-rule Sharpe
was 1.68, but fold one was 1.40 and maximum drawdown was 64.1%. At 100% annual
borrow and 5 bp it was 1.71, with fold one at 1.43. At 25 bp and 100% borrow it
fell to 1.15. A one-session stale signal at 25 bp and 100% borrow scored 1.57
combined, while fold one was 1.08. These stresses do not establish a stable
edge.

## Risk-cap and small-account follow-up

A causal multiplier capped to 20% annualized volatility using the previous
63 daily returns reduced the corrected $10M stream's realized annualized
volatility from 93.9% to 23.5% and maximum drawdown from 63.1% to 15.3%. The
point Sharpe was 2.36, with test-fold Sharpes 2.29 and 2.47, +185.5% total
return, HAC-20 Sharpe 2.10, and IID-moment PSR 0.877 at the 1.5 threshold. Its
10,000-replicate five-session bootstrap interval was [1.10, 3.90]. This is a
post-hoc risk-grid result on the same inspected test dates; its interval still
extends below 1.5.

Whole-share flooring was then applied after that multiplier, with 5 bp per
side and 5% borrow. At $1,000, Sharpe was 1.61, return +58.9%, max drawdown
-9.9%, and 70.6% of intended orders reached one share; the five-session
bootstrap interval was [0.25, 2.99]. At $5,000, Sharpe was 2.00, return
+99.9%, drawdown -10.5%, and the interval [0.64, 3.41]. At $10,000, Sharpe was
2.19, return +119.4%, drawdown -10.6%, and the interval [0.84, 3.58]. The
whole-share returns reconcile to the continuous risk-targeted stream within
`1.4e-17`, but none of those bootstrap lower bounds reaches 1.5. These are
conditional historical simulations; short locate, margin liquidation, live
borrow, spread, impact, taxes, and queue position are not modeled.

The cost-aligned 25 bp-per-side validation run selected the same range-reversal
rule. Its frozen-rule test Sharpe was 1.68, with fold Sharpes 1.40 and 2.00,
and maximum drawdown -64.1%. Applying the matching 63-session/20% risk cap
reduced volatility to 23.6% and drawdown to -15.6%, with 1.84 Sharpe and fold
Sharpes 1.77 and 1.95. The 10,000-draw five-session interval was [0.59, 3.34],
the IID-moment PSR estimate at 1.5 was 0.678, and HAC-20 Sharpe was 1.73.
After whole-share sizing, the $1,000 account scored 1.07 Sharpe, +35.8% return,
-10.9% drawdown, and interval [-0.26, 2.46]; the $5,000 account scored 1.36;
the $10,000 account scored 1.55, +70.8% return, -11.1% drawdown, and interval
[0.22, 2.93]. The $1,000 point estimate misses 1.5 and the $10,000 interval
remains below target at its lower end.

| Starting capital | Sharpe | Return | Max drawdown | Orders filled | Five-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|
| $1,000 | 1.07 | 35.8% | -10.9% | 70.4% | [-0.26, 2.46] |
| $5,000 | 1.36 | 55.8% | -10.8% | 82.5% | [0.01, 2.81] |
| $10,000 | 1.55 | 70.8% | -11.1% | 87.7% | [0.22, 2.93] |
| $25,000 | 1.86 | 100.1% | -11.1% | 90.2% | [0.59, 3.23] |
| $50,000 | 2.06 | 121.4% | -11.1% | 91.6% | [0.78, 3.39] |
| $100,000 | 2.00 | 121.4% | -11.1% | 93.2% | [0.72, 3.35] |
| $250,000 | 1.97 | 123.6% | -11.1% | 94.5% | [0.67, 3.28] |
| $500,000 | 1.95 | 126.8% | -13.5% | 95.9% | [0.58, 3.33] |
| $999,000 | 1.87 | 122.1% | -14.7% | 96.5% | [0.55, 3.25] |

Every account-size bootstrap lower bound remains below 1.5. Larger-account
participation is still computed against daily ADV without a calibrated impact
curve, so the increase in filled orders does not validate capacity.

## Short-sale price-test proxy and risk-target selection

The frozen 25 bp positions were replayed with a conservative OHLC proxy for
Regulation SHO Rule 201: skip a short if the prior session's low was at least
10% below the close two market sessions earlier. This proxy rejected 612
positions, but it is not an order-level price-test determination or a locate
record. The 25 bp, 5% borrow stream fell to 1.40 Sharpe, with fold Sharpes
1.02 and 1.91, -61.6% maximum drawdown, and a five-session bootstrap interval
of [-0.08, 3.30]. Dropping the five best days reduced Sharpe to 0.90.

A follow-up code audit found that the factor walk-forward used this proxy for
the causal risk warm-up but omitted it from validation scoring and the saved
test positions. The walk-forward now applies the same no-reallocation proxy
to validation returns, test returns, and the position audit. The selected
range-reversal rule did not change; its integrated test returns match the
standalone Rule 201 replay within `8.4e-17` per day, and the saved position log
contains only entries that pass the proxy.

I then selected a 63-session lagged-volatility target from 5%-40% on the saved
validation return stream and applied the 40% target (the highest validation
Sharpe, 1.60) to the Rule-201-proxy-filtered test stream. The test result was
1.34 Sharpe, with fold Sharpes 1.18 and 1.52, +169.9% return, and -38.5%
drawdown. HAC-20 Sharpe was 1.22; the 10,000-replicate five-session bootstrap
interval was [-0.15, 3.18], and the IID-moment PSR estimate for Sharpe at least
1.5 was 0.419. The risk target was chosen on validation, but the historical
test windows had already been inspected elsewhere in this project, so this is
not independent confirmation.

Whole-share replay with this validation-selected target keeps the same 25 bp
fees and 5% borrow assumption. At $1,000, Sharpe was 1.07, return +79.3%,
drawdown -31.6%, and 79.3% of orders reached one share; the five-session
bootstrap interval was [-0.34, 2.92]. At $10,000, Sharpe was 1.91 and return
+265.9%, but drawdown was -31.8% and the interval was [0.37, 3.61]. At
$999,000, Sharpe was 1.42, drawdown -36.7%, and the interval was [-0.08,
3.28]. Every tested capital level from $1,000 through $999,000 had a
five-session bootstrap lower bound below 1.5, and dropping the five best
sessions left Sharpes below 1.5 at every tested level. Daily whole-share
returns reconcile to the continuous position replay within `1.2e-16`; this
does not model market impact or locate availability.

For comparison, the 20% cap scored 1.48 on the same Rule 201 proxy stream, with
-20.5% drawdown. A 10% target scored 1.51 combined but only 1.49 on the second
test fold; that target was identified by an exploratory test-period grid and
is not a validation-selected success. The validation-selected 40% target is
the relevant walk-forward result, and it misses the requested combined 1.5
threshold while retaining a large drawdown and broad statistical uncertainty.

The corrected AMAGO seed-88 action audit also remains weak under the price and
ADV mask. The logged unmasked targets had Sharpe 3.08, but rejecting the
positions failing the corrected mask left 1.28 Sharpe (1,186 of 2,008
positions executed; bootstrap interval [-0.16, 2.90]). Rescaling the surviving
positions by side scored 0.78. With one additional stale session, the cash-mask
variant scored 0.31. This is a post-hoc replay of logged actions, not fresh
policy inference under corrected observations.

## Reallocation and portfolio-side controls

The selected short-only rule was rerun with an execution-aware Rule 201 proxy
that replaces a blocked name with the next-ranked eligible short. This
reallocation sensitivity performed worse: combined test Sharpe was 0.63,
fold Sharpes were 0.13 and 1.22, total return was +32.6%, and maximum drawdown
was -62.2%. Its five-session bootstrap interval was [-0.63, 2.25]. Applying
the validation-selected 40% volatility target reduced the test Sharpe to
0.52; the five-session HAC-adjusted Sharpe was 0.57 and the bootstrap
probability of Sharpe at least 1.5 was 0.11. Whole-share account Sharpes
ranged from -0.32 at $1,000 to 0.59 at $999,000, with bootstrap intervals
crossing zero at both endpoints. Reallocation therefore does not repair the
short strategy's fold instability.

I then added one and two stale sessions to the reallocated Rule 201 walk-forward.
At one session, validation selected an overnight-gap reversal, but the two test
folds scored -1.35 and -1.71 Sharpe; combined Sharpe was -1.52, return was
-80.1%, maximum drawdown was -82.6%, and the five-session bootstrap interval
was [-2.69, -0.02]. At two sessions, validation selected the range-reversal
rule; test folds scored 0.08 and 1.03 Sharpe, combined Sharpe was 0.52, return
was +24.0%, and drawdown was -55.0%. Its five-session bootstrap interval was
[-0.74, 2.01]. Neither latency setting reaches 1.5, and their large fold
dispersion remains visible even after allowing a second session for execution.

Two alternative portfolio-side controls were run through the same frozen
25 bp/side, 5% borrow, split-proxy and Rule 201-proxy walk-forward. The
long-only rule scored -2.52 combined Sharpe, -99.6% return and -99.7% maximum
drawdown. The long-short rule scored 0.44 Sharpe, +19.1% return and -36.9%
maximum drawdown. Neither control improves on the short-only result.

On the no-reallocation short stream, test-only 10% and 15% volatility targets
showed combined point Sharpes of 1.51 and 1.51, respectively, with -10.6% and
-15.6% maximum drawdowns. These targets were found by inspecting the held-out
test grid, while the validation-only grid selected 40%; they are exploratory
sensitivities and cannot replace the 1.34 validation-selected test result.
Even the point estimates above 1.5 have weak support: the 10% target's fold
Sharpes were 1.55 and 1.49, and the saved 40% target's five-session
bootstrap interval was [-0.15, 3.18].

A cost-aligned AMAGO short policy was trained with 25 bp per-side fees and 5%
borrow. Its saved 502-session test replay scored -3.70 Sharpe, -78.3% return,
and -80.2% maximum drawdown. Adding the Rule 201 OHLC proxy rejected 35 of
2,008 proposed positions and scored -3.82 Sharpe, -78.1% return, and -79.6%
drawdown; the five-session bootstrap interval was [-5.41, -2.44]. Side
rescaling did not help (-3.81 Sharpe). This is a post-hoc action mask, not a
policy rerun with corrected observations. With one extra stale session, the
unmasked AMAGO replay fell to -4.74 Sharpe and -86.8% return; applying the
Rule 201 proxy after that delay scored -5.51 Sharpe and -87.4% return.

The full test suite passed after the Rule 201 replay and reallocation changes:
161 tests passed, with one expected warning that FlashAttention is not
installed. This establishes code-path consistency, not strategy performance.

## Sequential risk-cap retuning

As a further check, I selected the volatility target using only the first
test year (2024-12-24 through 2025-12-24), then applied that target to the
second year (2025-12-26 through 2026-12-24). The first-year grid selected a
10% target; the second-year point estimate was 1.490 Sharpe, +16.5% return,
and -8.4% maximum drawdown. HAC-20 Sharpe was 1.318, the five-session
bootstrap interval was [-0.42, 4.01], and the bootstrap probability of
Sharpe at least 1.5 was 0.553. This is a more conservative drawdown profile,
but it misses the target and remains statistically uncertain.

Whole-share replay on that second-year stream scored 0.09 Sharpe at $1,000,
0.63 at $10,000, 1.32 at $100,000, and 1.44 at $999,000. No tested account
size reached 1.5; the $999,000 five-session bootstrap interval was
[-0.50, 3.92], and dropping the five best sessions reduced Sharpe to 0.40.
The first test year has already been examined in prior work and now serves as
the risk-cap selection window, so the second year is not an untouched external
test.

Borrow sensitivity also removes the apparent edge. Holding the selected
Rule 201 portfolio fixed at 25 bp fees per side, annual borrow rates of 5%,
25%, 100%, and 500% produced combined Sharpes of 1.40, 1.31, 0.98, and -0.77.
I also reran validation selection at 100% annual borrow; it selected the same
20-session range-reversal rule, then scored 0.61 and 1.48 Sharpe on the two
test folds (0.98 combined), with -62.3% maximum drawdown and a five-session
bootstrap interval of [-0.46, 2.71]. A fixed borrow APR is still a simplified
stress: the data has no date- and symbol-specific borrow quotes, locate
availability, recall risk, or broker fees.

With the same frozen positions and 5% annual borrow, raising fees from 25 bp
per side to 50 bp reduced Sharpe to 0.85 (folds 0.48 and 1.35); 100 bp per
side reduced it to -0.24 (folds -0.59 and 0.21). This is a repricing of the
existing positions, not a reselected strategy. The matching 10,000-draw
five-session intervals still extend widely across zero, while the 100 bp
point estimate is negative.

A prior-close SPY realized-volatility gate was also checked on validation,
using 20- and 60-session windows and fixed 15%-50% annualized thresholds.
The ungated validation Sharpe was 1.496. A 20-session threshold of 15% or
20% reduced it to 1.160 or 1.264; the 60-session 15% threshold scored 0.477.
Thresholds that never blocked a validation session only tied the baseline, so
the tie-breaker kept no gate and no volatility filter was promoted to test.

## Limits

The correction does not make the split action history complete. The snapshot
contains reverse splits only, the vendor prices also carry dividend
adjustments, and applying later actions to earlier dates is retrospective.
The roster is current membership applied backward. Daily OHLC bars do not
contain quotes, auction fills, short locates, or name-specific borrow costs.
The corrected replay fixes the specific double-adjustment bug; it does not
resolve those independent data and execution limitations.

The next data gate is a security-level historical panel with dated identifiers,
delisted names, and delisting returns. The [CRSP data description guide](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/#page=74)
documents daily delisting returns and permanent security identifiers that can
support that replay. This workspace's current Yahoo/current-roster snapshot
does not contain that history. Short legs also need date- and share-specific
locate evidence: [SEC Regulation SHO guidance](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-8)
says brokers must have reasonable grounds to borrow and complete a locate on
the short-sale date. A constant borrow APR cannot establish that an order
could have been placed. FINRA's [current frequent-intraday-trading overview](https://syndication.finra.org/content/frequent-intraday-trading-understanding-basics)
also identifies trading costs and intraday margin as account-level variables;
neither is reproduced by this end-of-day OHLC replay.

I checked the workspace for CRSP/WRDS, Daily TAQ, NBBO, and historical quote
files; none are present, and no market-data credentials are configured in the
current process. NYSE describes Daily TAQ as consolidated US equity trades,
quotes, and NBBO history from 1993 onward, available under a data license
([product page](https://www.nyse.com/data-products/catalog/daily-taq)). The
[Databento US equities catalog](https://databento.com/catalog/us-equities/)
lists multi-venue history, with L1 quote/trade history depending on plan.
CRSP's daily panel is also distributed under CRSP/WRDS subscription terms;
the public dataset card is explicit about that
([dataset details](https://huggingface.co/datasets/Hardy0102/quant-research-dataset#dataset-card)).
These are possible data sources, not data available to this run. The next
empirical gate is to load licensed, point-in-time security history and
historical quote/trade records, then rerun universe, fill, spread, and borrow
tests before treating any strategy metric as tradable evidence.

#### Public quote-data check (2026-12-27)

I checked the public alternatives before leaving the quote gate open. The SEC's
download page lists market-structure metrics, quote-life distributions, and
spread/depth series, rather than a five-year raw NBBO event feed for replay
([SEC downloads](https://www.sec.gov/data-research/market-structure-data)).
Cboe's historical equity EOD product has NBBO snapshots at 15:45 ET and at the
close; it does not supply the 09:30 entry quote required by this replay
([Cboe EOD fields](https://datashop.cboe.com/equity-eod-summary)).

NYSE Daily TAQ does provide consolidated US equity NBBO history, but it is a
licensed product. Its current v4.4 specification estimates a typical NBBO file
at 11 GB compressed and 330 million records per session, with history back to
September 2003 ([Daily TAQ product](https://www.nyse.com/data-products/catalog/daily-taq),
[v4.4 size and coverage table](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=5)).
Databento lists eight-plus years across 20,000-plus US equity symbols and
usage-based historical downloads, so it is a potential licensed path for a
restricted symbol/date query; no vendor credentials or data credits are
available in this workspace
([Databento catalog](https://databento.com/catalog/us-equities/)). I found no
public download of a complete five-year NBBO event history suitable for this
test, and did not acquire paid data or download multi-gigabyte samples.

### Normalized NBBO replay gate

`stockfish-nbbo-replay` now replays the frozen position log against a normalized
consolidated-quote update file. Its required CSV columns are `timestamp`,
`symbol`, `sequence`, `bid`, `bid_size`, `ask`, `ask_size`, `firm`, and `luld`.
The optional `short_sale_restricted` column carries Rule 201 state; a short
entry is unscored when that state is active or unknown. Existing long-only
normalized quote files remain usable without this field.
The file must be sorted by normalized `symbol`, timestamp, and sequence;
timestamps without offsets are interpreted as New York time, and sizes must be
whole shares. Each row must carry the full current NBBO snapshot after that
update, rather than only the changed side. `stockfish-nyse-taq-normalize`
handles NYSE Daily TAQ v4.x direct-NBBO and appendage records, maintains the
per-symbol BBO state, and writes the snapshots selected at each saved entry
and exit time. Other vendors still need an adapter that maps quote conditions
and LULD state into the explicit flags; prefiltering to required symbols and
dates keeps the normalized output small, though the TAQ source files still
need to be streamed.

By default, the replay takes the latest quote strictly before 09:30:05 ET for
entry and 15:59:55 ET for exit, with a two-second maximum quote age. A quote
stamped exactly at the assumed order time is excluded because the normalized
feed does not provide a comparable hypothetical-order sequence. Longs buy
at ask and sell at bid; shorts sell at bid and cover at ask. It sizes whole
shares from compounded account equity and the saved position weights, checks
displayed size at both quote snapshots, then applies the configured per-side
fee and one session of short borrow. A newer nonfirm, LULD, crossed, or
zero-size update invalidates the order; it does not fall back to an older
quote. Missing, stale, or too-small quotes make the run unscored and suppress
the Sharpe calculation. Quote rows are processed in chunks to keep memory use
bounded.

This is an NBBO-touch counterfactual, not observed broker execution. A top-size
snapshot does not model queue priority, depth, replenishment, market impact,
auction execution, buying power, margin, locate availability, recalls, or
broker rejects. The order times are explicit assumptions and need to match a
predeclared execution protocol. The adapter uses regular NBBO records and does
not merge the separate odd-lot quote or Best Odd Lot Bid/Offer (BOLO) files, so
small-account executable prices and displayed size can differ from this
counterfactual ([NYSE v4.4 odd-lot quotes](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=27),
[BOLO definitions](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=28)).

The parser was exercised against the NYSE public sample
[`EQY_US_ALL_NBBO_20260701.gz`](https://ftp.nyse.com/Historical%20Data%20Samples/DAILY%20TAQ/EQY_US_ALL_NBBO_20260701.gz).
The streamed AAPL slice contained 1,598,767 NBBO updates and used the file's
actual v4.4 abbreviated headers, including `National_BBO_Ind` and
`LULD_NBBO_Indicator`. It produced two valid order-time snapshots: the entry
snapshot was 64 ms old (bid/ask $292.51/$292.65), and the exit snapshot was
4 ms old (bid/ask $294.34/$294.37). Both selected updates were UTP indicator
`2`; the output matches the `Best_Bid_*` and `Best_Offer_*` appendage fields,
not the initiating exchange quote fields. A one-share long replay with $1,000
starting equity and 5 bp per-side fees completed with ending equity $1,001.40;
no Sharpe was emitted because this covers one position on one session. This
checks real-file parsing and quote-touch wiring only. It does not establish a
strategy edge, and the workspace still lacks the licensed multi-year TAQ files
needed for quote-level historical evaluation.

For a timing sensitivity, both assumed orders were shifted later against the
same AAPL tape:

| Added delay | Entry ask | Exit bid | One-share net contribution | Ending equity |
|---:|---:|---:|---:|---:|
| 0 s | $292.65 | $294.34 | 13.97 bp | $1,001.40 |
| 1 s | $293.00 | $294.38 | 10.86 bp | $1,001.09 |
| 2 s | $293.00 | $294.38 | 10.86 bp | $1,001.09 |

The saved Rule 201 portfolio did not select AAPL on this date, so these lag
rows validate execution plumbing only; they are not a policy latency result.

I also replayed the saved Rule 201 portfolio's CAST short for this session.
The selected entry snapshot was 1.881 seconds old (bid/ask $6.06/$6.20, sizes
900/3,800); the exit snapshot was 0.344 seconds old (bid/ask $4.95/$4.96,
sizes 800/100). Both were marked firm and outside LULD. At the strategy's
18.75% weight, $10,000 equity requires 309 shares and the replay rejects the
position because the exit offer showed only 100 shares. The size boundary is
visible in a capital sweep: $3,264.31 sizes 100 shares and completes, while
$3,264.32 sizes 101 shares and is unscored for insufficient top size. At
$1,000, $3,000, and $3,232, the position sizes 30, 92, and 100 shares and
completes, respectively. Those completed one-session counterfactuals ended at
$1,032.14, $3,098.55, and $3,339.12 with 25 bp per-side fees and 5% annual
borrow; they do not provide a Sharpe estimate. This is one of three selected
symbols on one date, and a displayed-size touch check still does not establish
that an order would fill. The $10,000 replay therefore remains incomplete and
cannot be counted as evidence for the full portfolio's returns.

The same public tape contains 23,572 CAST, 4,733 CUPR, and 3,506 PAVS updates
through the last selected symbol. Across these rows, actual UTP NBBO indicators
were `1` (9 no-NBBO resets), `2` (21,079 short appendages), and `4` (10,723
direct NBBO records), exercising all three implemented UTP state paths on the
public file. CUPR's last quote before the assumed
09:30:05 entry was 4.919 seconds old (bid/ask $6.00/$6.20, sizes 200/1,200);
its last quote before the 15:59:55 exit was 15.338 seconds old (bid/ask
$5.76/$6.00, sizes 100/300). PAVS entry was 0.338 seconds old (bid/ask
$6.33/$6.57, sizes 200/100), while its exit quote was 16.869 seconds old
(bid/ask $6.94/$7.09, sizes 3,200/600). A strict 2-second quote-age limit
therefore leaves the full three-name portfolio unscored at the tested $1,000,
$3,000, $5,000, and $10,000 capitals and every 0-, 1-, and 2-second order delay;
CUPR and PAVS exit states exceed that age limit. A 30-second as-of window
assumes the last TAQ quote remains active until another update. That is a
useful sensitivity for a stateful quote feed, but it does not confirm the
quote was still executable at a broker.

With the 30-second setting, all three positions had complete quote-touch
coverage at the tested $1,000 and $3,000 capitals. At $5,000, the no-delay
replay was incomplete because CAST required 154 shares against 100 displayed
at its cover; one- and two-second delays completed. At $10,000, all three
orders failed top-size checks with no added delay, and CUPR and PAVS still
failed at one- and two-second delays. Completed one-session ending equity was:

| Added order delay | $1,000 start | $3,000 start | $5,000 start | $10,000 start |
|---:|---:|---:|---:|---:|
| 0 s | $1,008.12 | $3,025.71 | Unscored | Unscored |
| 1 s | $1,007.52 | $3,023.87 | $5,039.39 | Unscored |
| 2 s | $1,008.12 | $3,025.71 | $5,042.48 | Unscored |

These rows use 25 bp per-side fees and 5% annual borrow. No Sharpe is
meaningful for one session, and an unscored row is not treated as a return.
They remain NBBO-touch counterfactuals, not confirmed fills; this single
public date cannot establish a strategy edge, a real-money capacity limit, or
multi-year performance.

The displayed-size checks have another bound: NYSE's v4.4 specification says
the NBBO file does not provide the total size quoted across every venue at the
best price; calculating that requires matching the consolidated quote file
and summing venue quotes. Therefore `insufficient_top_size` here means the
recorded NBBO setter's displayed size was too small, not that no routed order
could have filled across venues. Passing the check also does not prove a fill
([NYSE Daily TAQ v4.4 specification, p. 29](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=29)).

### Rule 201 status gate

The saved Rule 201 positions are shorts, so an NBBO-touch replay also needs
the short-sale restriction state at the entry quote. NYSE Daily TAQ v4.4
defines a short-sale restriction indicator in the round-lot NBBO schema: CTA
uses blank/A/C/D/E and UTP uses 0/1/2. The adapter maps these values to
restricted, unrestricted, or unknown. An active restriction makes a
short-at-the-bid replay unscored because Rule 201 bars a short execution at or
below the current national best bid; an unknown state is also unscored. The
replay does not model a nonmarketable short order above the bid or the broker's
short-exempt handling ([NYSE v4.4 specification, p. 24](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=24),
[SEC Rule 201 guidance](https://www.sec.gov/files/rules/final/2010/34-61595-secg.htm)).

The public `EQY_US_ALL_NBBO_20260701.gz` sample's abbreviated header omits the
short-sale restriction field, even though the v4.4 specification defines it.
The normalizer preserves this as unknown rather than treating it as clear.
Consequently, the short-side ending-equity rows above and the earlier CAST
short size sweep are quote-touch plumbing results only: under the added Rule
201 gate, those entries are unscored and the portfolio has no one-day return.
They must not be interpreted as executable short performance or as evidence
for a Sharpe ratio. Replaying the six selected quotes at $3,000 with the
persistent-state setting produced `short_sale_restriction_unknown` for all
three entries, zero scored positions, and no metrics. A source file carrying
the restriction field is required to score these short entries.

Multi-year quote coverage remains the major unfinished input. NYSE lists
Daily TAQ history from 1993 onward and charges commercial subscription and
back-history fees; its current pricing sheet lists a $3,800 monthly access
fee with a 12-month minimum, plus separate back-history charges. Academic
pricing is handled separately
([NYSE Daily TAQ product](https://beta.nyse.com/data-products/catalog/daily-taq),
[NYSE historical pricing](https://www.nyse.com/publicdocs/nyse/data/NYSE_Historical_Market_Data_Pricing.pdf)).
The repository has no licensed multi-year quote files, so this work uses the
free one-day sample only for parser and execution plumbing checks.

I also found a lower-cost vendor candidate: StockDataArchive advertises
historical trades and quotes for 36,000+ US stocks and ETFs, including delisted
names, and lists a 12 TB full-universe package at $599. Its site describes the
data coverage and price, but this project has not acquired or independently
validated its quote consolidation, timestamps, corporate-action history, or
execution meaning; this is a lead for a future data review, not an approved
replacement for TAQ ([vendor catalog](https://stockdataarchive.com/)). A free
HF Data Library offers one-minute IEX trade bars from March 2022 onward, but
its terms say academic research only and not for trading, and trade bars do not
provide executable bid/ask quotes
([dataset and terms](https://hfdatalibrary.com/)). It cannot satisfy the
quote-level real-money gate.

The TAQ adapter accepts regular continuous-market quotes, plus UTP `F` (fast
trading), when both BBO side conditions are otherwise accepted. It rejects CTA
`F` because that means a slow offer quote, and rejects the special opening and
closing conditions on both tapes. These tape-specific rules are covered by a
regression test against the NYSE v4.4 condition definitions
([Daily TAQ Client Specification, pp. 29–30](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=30)).
Synthetic regression tests cover this tape-specific interpretation, and the
public sample run validates the actual abbreviated v4.4 header names. Rule 201
status values are covered separately for both CTA and UTP; the public sample
does not contain that field, so its saved short-side positions fail closed as
`short_sale_restriction_unknown`.

Both layers exclude updates timestamped exactly at an assumed order time
because the hypothetical order has no matching feed sequence number. The quote
replay also offers `--allow-persistent-nbbo` for a complete normalized TAQ
stream: it carries the
last firm quote state until a later update/cancel and disables the age cutoff.
The default remains a conservative two-second cutoff. The persistent mode
assumes the normalized feed contains all state changes and cancels.
The TAQ normalizer validates symbol ordering and stops reading once the final
target order snapshot is resolved, or once the source advances beyond the last
target symbol when that symbol has no later quote update.

The latest targeted quote-replay and TAQ-normalization run passed 37 tests in
Python 3.11.13 with NumPy 2.4.6 and pandas 3.1.2. It includes CTA/UTP Rule 201
indicator mapping, missing-field behavior, and long/short replay gates. CUDA
was not used. A broader seven-module regression set covering those paths,
execution-cost stress, and statistical evidence passed 72 tests. Before these
latest changes, the full repository suite passed 182 tests in 15.62 seconds
with CPU-only PyTorch 2.5.1 and Gymnasium 0.29.1; the full suite has not yet
been rerun after adding the Rule 201 gate.

Normalize one or more official Daily TAQ NBBO files (or point `--input` at a
directory tree with position-date files), then run the quote replay:

```bash
stockfish-nyse-taq-normalize \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_test_positions.csv \
  --input /licensed/nyse-daily-taq/ \
  --output results/daytrade_sp500_nasdaq_listed_5y/rule201_taq_order_time_quotes.csv

stockfish-nbbo-replay \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_test_positions.csv \
  --quotes results/daytrade_sp500_nasdaq_listed_5y/rule201_taq_order_time_quotes.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/rule201_taq_quote_replay.json \
  --starting-capital 10000 --fee-bps-per-side 25 --borrow-apr 0.05
```

Example command after preparing the normalized, licensed quote input:

```bash
stockfish-nbbo-replay \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_test_positions.csv \
  --quotes /path/to/normalized_nbbo_updates.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/rule201_nbbo_counterfactual.json \
  --starting-capital 10000 --fee-bps-per-side 25 --borrow-apr 0.05
```

## Reproduction artifacts

- Corrected 5 bp walk-forward: `factor_corrected_adv_price5_adv10m_frozen_5bp.json` and matching test positions/daily CSVs.
- Cost-aligned 25 bp walk-forward: `factor_corrected_adv_price5_adv10m_frozen_25bp.json` and matching test positions/daily CSVs.
- Delay, fee, and borrow grid: `factor_corrected_adv_price5_adv10m_execution_stress.json`.
- Statistical diagnostics: `factor_corrected_adv_price5_adv10m_statistical_evidence.json`.
- Causal volatility cap: `factor_corrected_adv_price5_adv10m_volatility_controls.json` and its daily multiplier/return CSV.
- Whole-share risk-cap replay: `factor_corrected_adv_price5_adv10m_vol20lb63_small_account_stress.json`.
- Cost-aligned 25 bp risk-cap and whole-share replay: `factor_corrected_adv_price5_adv10m_25bp_volatility_controls.json`, `factor_corrected_adv_price5_adv10m_25bp_vol20lb63_statistical_evidence.json`, and `factor_corrected_adv_price5_adv10m_25bp_vol20lb63_small_account_stress.json`.
- 25 bp Rule 201 OHLC-proxy stress: `factor_corrected_adv_price5_adv10m_25bp_rule201_stress.json` and `factor_corrected_adv_price5_adv10m_25bp_rule201_stress_daily.csv`.
- Rule 201-aware factor walk-forward and position audit: `factor_corrected_adv_price5_adv10m_rule201_frozen_25bp.json`, its `_test_daily.csv` and `_test_positions.csv`, and `factor_corrected_adv_price5_adv10m_rule201_validation_warmup_25bp.csv`.
- Validation-selected Rule 201 risk cap: `factor_corrected_adv_price5_adv10m_25bp_rule201_validation_risk_grid.json`, the filtered test risk grid and daily stream `factor_corrected_adv_price5_adv10m_25bp_rule201_volatility_grid_zero_lag.json` / `_daily.csv`, and `factor_corrected_adv_price5_adv10m_25bp_rule201_vol40lb63_statistical_evidence.json`.
- Rule 201 risk-cap whole-share account replay: `factor_corrected_adv_price5_adv10m_rule201_25bp_vol40lb63_account_daily.csv` and `factor_corrected_adv_price5_adv10m_rule201_25bp_vol40lb63_small_account_stress.json`.
- Corrected AMAGO action audits: `amago_seed88_corrected_adv_action_audit.json` and `amago_seed88_corrected_adv_lag1_action_audit.json`.
- Rule 201 short reallocation sensitivity: `factor_corrected_adv_price5_adv10m_rule201_reallocated_frozen_25bp.json`, its test daily/position files and validation warm-up, plus the validation/test risk grids and whole-share replay.
- Long-only and long-short controls: `factor_corrected_adv_price5_adv10m_longonly_frozen_25bp.json` and `factor_corrected_adv_price5_adv10m_longshort_frozen_25bp.json`, with matching test daily, position, and warm-up files.
- Cost-aligned AMAGO seed-89 Rule 201 replay: `amago_seed89_fee25_rule201_action_audit.json` and `_daily.csv`; logged targets are in `amago_common_short_seed89_fee25/test_intraday_actions.csv.gz`.
- Reallocated Rule 201 one- and two-session latency tests: `factor_corrected_adv_price5_adv10m_rule201_reallocated_lag1_frozen_25bp.json` and `factor_corrected_adv_price5_adv10m_rule201_reallocated_lag2_frozen_25bp.json`, with their test daily/position files and validation warm-up CSVs.
- AMAGO seed-89 one-session latency replay: `amago_seed89_fee25_lag1_rule201_action_audit.json` and `_daily.csv`.
- Sequential 10% risk-cap retune on the second test year: `rule201_sequential_fold2_daily.csv`, `rule201_sequential_fold2_evidence.json`, `rule201_sequential_fold2_positions.csv`, `rule201_sequential_fold2_small_account_stress.json`, and its `_daily.csv` account ledger.
- Validation-selected Rule 201 replay at 100% annual borrow: `factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_borrow100.json`, its `_test_daily.csv` and `_test_positions.csv`, and `factor_corrected_adv_price5_adv10m_rule201_validation_warmup_borrow100_25bp.csv`; fixed-rule borrow grid: `rule201_borrow_stress_25bp.json` and `_daily.csv`.
- Fixed Rule 201 per-side fee sensitivity at 5% borrow: `rule201_fee_stress_5pct_borrow.json` and `_daily.csv`.
- Causal SPY realized-volatility gate validation grid: `rule201_spy_vol_gate_validation.json`.

The corrected factor selection and stress grid can be regenerated with:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 5 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp.json

stockfish-daytrade-factor-execution-stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --latency-sessions 0,1,2 --fee-bps-per-side 5,10,25 --borrow-apr 0.05,1.0 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_execution_stress.json

stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 5 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_5bp.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_riskbase_5bp.json

stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 25 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --validation-warmup-fee-bps 25 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp.json

python -m stockfish_homonym.train.day_trade_factor_walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 25 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_validation_warmup_25bp.csv \
  --validation-warmup-fee-bps 25 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp.json

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_test_daily_folded.csv \
  --date-column timestamp --fold-column fold \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_5bp.csv \
  --lookback-days 20,63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls.json

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_test_daily_25bp_folded.csv \
  --date-column timestamp --fold-column fold \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --lookback-days 63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --adverse-variant vol20pct_lb63 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls.json

stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --risk-multiplier-column vol20pct_lb63_multiplier \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_vol20lb63_small_account_stress.json

stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --risk-multiplier-column vol20pct_lb63_multiplier \
  --fee-bps-per-side 25 --borrow-apr 0.05 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_vol20lb63_small_account_stress.json

python -m stockfish_homonym.train.strategy_evidence \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --replicates 10000 --bootstrap-seed 20261226 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_vol20lb63_statistical_evidence.json

python -m stockfish_homonym.train.strategy_evidence \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --replicates 10000 --bootstrap-seed 20261226 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_vol20lb63_statistical_evidence.json

python -m stockfish_homonym.train.frozen_position_cost_stress \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp.json \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_stress.json \
  --daily-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_stress_daily.csv \
  --lags 0,1 --fees-bps-per-side 25 --borrow-apr 0.05 \
  --bootstrap-replicates 10000 --skip-rule201-trigger-proxy

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --date-column timestamp --fold-column fold --lookback-days 63 \
  --target-annual-volatility 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 \
  --adverse-variant vol20pct_lb63 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_validation_risk_grid.json

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_stress_daily.csv \
  --filter lag_sessions=0 --filter fee_bps_per_side=25 --filter borrow_apr=0.05 \
  --date-column date --fold-column fold \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --lookback-days 63 --target-annual-volatility 0.10,0.15,0.20,0.25,0.30,0.35,0.40 \
  --adverse-variant vol20pct_lb63 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_volatility_grid_zero_lag.json

python -m stockfish_homonym.train.strategy_evidence \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_volatility_grid_zero_lag_daily.csv \
  --daily-return-column vol40pct_lb63_return \
  --replicates 10000 --bootstrap-seed 20261226 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_vol40lb63_statistical_evidence.json

python - <<'PY'
import pandas as pd
source = pd.read_csv("results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_rule201_volatility_grid_zero_lag_daily.csv")
pd.DataFrame({
    "timestamp": source.date,
    "daily_return": source.vol40pct_lb63_return,
    "vol40pct_lb63_multiplier": source.vol40pct_lb63_multiplier,
}).to_csv("results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_25bp_vol40lb63_account_daily.csv", index=False)
PY

stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_25bp_vol40lb63_account_daily.csv \
  --daily-return-column daily_return \
  --risk-multiplier-column vol40pct_lb63_multiplier \
  --fee-bps-per-side 25 --borrow-apr 0.05 --replicates 10000 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_25bp_vol40lb63_small_account_stress.json

python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_short_seed88_top4_reversalprior005_fee5/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --lag-sessions 0 \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_seed88_corrected_adv_action_audit.json
```

Reproduce the Rule 201 next-ranked-short replacement with one stale session:

```bash
python -m stockfish_homonym.train.day_trade_factor_walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --latency-sessions 1 --fee-bps 25 --borrow-apr 0.05 \
  --gross-exposure 0.75 --freeze-first-fold-rule \
  --reallocate-rule201-blocked-shorts \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_reallocated_validation_warmup_lag1_25bp.csv \
  --validation-warmup-fee-bps 25 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_reallocated_lag1_frozen_25bp.json

python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_short_seed89_fee25/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 --adv-sessions 20 \
  --fee-bps-per-side 25 --reconciliation-fee-bps-per-side 25 \
  --borrow-apr 0.05 --lag-sessions 1 --rule201-trigger-proxy \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_seed89_fee25_lag1_rule201_action_audit.json

python -m stockfish_homonym.train.day_trade_factor_walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 25 --borrow-apr 1.0 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_validation_warmup_borrow100_25bp.csv \
  --validation-warmup-fee-bps 25 --validation-warmup-borrow-apr 1.0 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_rule201_frozen_25bp_borrow100.json
```
