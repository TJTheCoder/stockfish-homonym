# Research protocol for the stock-trading agent

> **Correction notice (2026-12-26):** Split-proxy results described below
> predate a correction to the dollar-ADV calculation and are superseded where
> the reverse-split action proxy was used. See
> [the correction record](split_proxy_adv_correction.md) for corrected runs.

## Current decision

**Update (2026-12-28): the latest RL candidates still fail the evidence gate.**
The ten split-aware short seeds 108–117 averaged -0.046 selected validation
Sharpe, -17.72% return, and -44.32% maximum drawdown; all ten lost money and
none reached Sharpe 1.5. The equal-weight ensemble also lost 17.09% with
-0.040 Sharpe and -42.45% drawdown. Two long-only momentum seeds scored
-1.070 and -0.646 validation Sharpe. Details are in the
[split-aware ten-seed report](rl_split_aware_price10_adv50_validation_report.md)
and [long-only report](rl_long_momentum_split_aware_validation_report.md).
An inference-only threshold sweep on the strict-screen seeds 106 and 107 did
not rescue either checkpoint: the zero-threshold baseline remained best by
Sharpe and return, while larger thresholds caused losses or all-cash periods.
The complete 14-run comparison is in the
[confidence-threshold report](rl_confidence_gate_price20_adv100_report.md).
An additional hourly S&P 500 RL screen trained two 50-epoch seeds on the
available two-year, 60-minute panel. At the 10 bp one-way cost, validation
Sharpes were -7.03 and -9.54; the same frozen policies at zero modeled cost
scored 0.29 and -0.80. A fixed 78-bar momentum comparator scored 0.45, and
both tested hourly reversal rules lost. The later block was not evaluated;
see the [hourly report](../daytrade_sp500_60m_2y/rl_hourly_validation_report.md)
and its archived return streams.
The no-identity hourly ablation selected -2.93 and -5.31 Sharpe at 10 bp per
side. In a frozen-checkpoint fee sweep, one seed scored 1.69 at 1 bp, then
0.78 at 2.5 bp and -0.08 at 5 bp; the other seed stayed negative at every
fee. See the [ablation report](../daytrade_sp500_60m_2y/rl_hourly_noidentity_ablation_report.md)
and its archived replays. The later block remains unevaluated.
Adding a 0.005 selection-persistence prior cut turnover in one of two seeds,
but the frozen 5 bp replays scored 0.16 and -3.32 Sharpe. The
[persistence report](../daytrade_sp500_60m_2y/rl_hourly_persistence005_report.md)
preserves both runs and statistical evidence. The next RL-guided screen adds a
causal volatility-adjusted 78-bar momentum prior, using the fixed hourly
momentum comparator as its predeclared hypothesis.

The repository does not yet contain a real-money-ready strategy. Older manager
seeds vary widely, factor results depend on reverse-split handling and timing,
and the historical panel uses today's roster with daily adjusted OHLCV. Existing
test dates have been examined across many policies, factor grids, fees, delays,
and universe screens; treat them as research data from this point forward, not
as a fresh final holdout.

The earlier long-side seed 85 run used 5,910 current listing symbols,
including funds and warrants, and returned test Sharpe -1.44 with -69.4%
maximum drawdown. Its cash-mask reverse-split proxy Sharpe was -0.70. The
common-stock-roster repeat returned Sharpe -2.28, with a five-session
block-bootstrap interval [-3.82, -0.83]; the split-proxy cash-mask Sharpe was
-2.59. Neither long-side run qualifies as a candidate. Both are documented in
the [seed 85 reports](amago_long_seed85_results.md) and
[common-stock report](amago_common_long_seed85_results.md). Short-side seed 86
returned policy Sharpe 0.54 and split-proxy Sharpe -0.13. Its fixed
60-session-momentum control returned 2.25 raw, but only 1.27 with the
split-proxy cash mask, 1.02 with one extra stale session and the mask, and
0.47 at 25 bp per side with the mask. Details are in the
[seed 86 report](amago_common_short_seed86_results.md). A short-side
momentum-prior replication (seed 87) reached validation Sharpe 1.70 but test
Sharpe 0.41 and split-proxy Sharpe -0.16. The prior therefore did not stabilize
the short policy. Its [results and audit](amago_common_short_seed87_prior005_results.md)
are saved. Seed 88 added a causal one-session reversal prior; its best
validation checkpoint scored -0.06, while raw test Sharpe was 3.08 and the
split-proxy cash-mask Sharpe was 0.67. Its
[results and audit](amago_common_short_seed88_reversalprior005_results.md)
show the raw test outlier did not survive the corporate-action sensitivity.
A frozen short-only intraday-reversal factor rule scored 1.98 across
the two test folds at 5 bp per side, but its five-session bootstrap lower bound
was 0.60, its maximum drawdown was 41.5%, and one extra stale session reduced
Sharpe to 0.66. The direct
[position-level cost and delay replay](frozen_short_factor_position_cost_stress_report.md)
also fell below 1.5 at 25 bp per-side costs or 100% annual borrow; it does not
pass the robustness gate. A wider $50M ADV screen scored 1.65 at 5 bp, but
its first fold scored 1.40 and its one-session stale-signal replay scored
0.41. A daily-OHLC Rule 201 trigger proxy reduced the $50M baseline to 1.48
and the $10M baseline to 1.70 (with second-fold Sharpe 1.44); an extra stale
session made both negative. The proxy conservatively skips all positions
whose prior daily low crossed the 10% threshold because quote-level short-sale
price tests are unavailable. Neither frozen factor variant passes the
robustness gate.

An expanded price screen (minimum historical price $1 with the same partial
split proxy and $50M ADV floor) produced a 2.135 zero-delay Sharpe at 5 bp
per-side cost and 5% borrow; both frozen test folds were positive. The result
replayed at 1.864 under 10 bp, but fell to 1.05 at 25 bp, 0.96 after one extra
stale session, and 0.45 after two. A daily-OHLC Rule 201 trigger proxy retained
1.84 at 10 bp only with no extra delay; it fell to -0.45 after one stale
session. Five-, twenty-, and sixty-three-session moving-block bootstrap
intervals for the 10 bp replay all include Sharpe below 1.5. A 25 bp
validation-selected run also scored 1.05 out of sample. This widens the
historical positive region but does not establish a robust or deployable edge;
details and artifacts are in the
[price-floor and execution-stress report](price1_adv50m_execution_stress_report.md).

A causal 25% volatility target using a trailing 20-session estimate reduced
annualized volatility from 44.3% to 24.9% and max drawdown from -31.9% to
-19.9% on the Rule 201-proxy 10 bp stream, with combined Sharpe 1.82 and fold
Sharpes 1.51 and 2.15. Its first test-day estimate uses the prior 251-session
fold-one validation return series under matching Rule 201-proxy, cost, and
borrow assumptions. Across the wider cost, borrow, and latency checks,
however, Sharpe remained below 1.5 in several cases and the dependence-aware
bootstrap still covered values below 1.5. This is a risk reduction in a
reused backtest, not a robustness pass; see the
[volatility-control study](volatility_control_research_report.md).

The `results/` tree contains hundreds of JSON and CSV/CSV.GZ files. They use
several schemas and include configs, summaries, and derived artifacts, so the
artifact count is not the number of independent strategy trials. It does show
why an exact Deflated Sharpe Ratio or backtest-overfitting estimate cannot be
honestly reported until the full candidate matrix and trial history are
normalized.

### Earlier manager seed batch

Three later manager runs used the same 251-session test period, 2025-12-26
through 2026-12-24, with a recorded 5 bp all-in turnover-cost setting. Their
selected validation Sharpe values did not carry into that test year:

| Seed | Validation Sharpe | Test Sharpe | HAC-20 Sharpe | Test return | Max drawdown | 5-session block-bootstrap Sharpe 95% interval | Bootstrap fraction at Sharpe >= 1.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 59 | 1.597 | -1.649 | -1.287 | -31.0% | -42.1% | [-3.92, 0.51] | 0.18% |
| 60 | 1.521 | -2.478 | -2.461 | -46.1% | -50.4% | [-4.37, -0.52] | 0.00% |
| 61 | 0.947 | -2.672 | -3.271 | -57.2% | -63.5% | [-4.87, -0.50] | 0.01% |

These seeds share one already-inspected market block, so they measure training
variation rather than provide independent out-of-sample evidence. Their saved
run metadata omits side and borrow settings; the replay also uses daily
open/close prices and cannot establish executable quote-level returns. The
summary statistics and hashes of each daily return stream and run config are
in [`rl_seed59_61_statistical_evidence.json`](rl_seed59_61_statistical_evidence.json).
The seed batch does not change the current decision.

## Vendor-bar integrity check

The daily-bar loader now rejects non-finite OHLCV values and removes rows whose
high/low do not bound the open and close, recording the removed counts in each
data manifest. Direct replay, risk, meta-selection, and capacity readers now
apply the same OHLC check and fail on duplicate selected symbol/date rows; a
rejected bar is unavailable to position replay, and capacity keeps that date
as a missing observation rather than compressing the ADV window. The cached
S&P 500, S&P 500 plus Nasdaq 100, and listed-universe
panels contained 18, 17, and 239 impossible bars respectively; the larger
count includes many current warrants. Replaying the frozen common-stock
price-floor/$50M-ADV candidate after quarantine preserved its selected rule,
1,400 test positions, and daily returns within 1e-12; combined test Sharpe
remained 2.135. The refreshed JSON and daily/position files record the new
validation counts. This rules out those malformed rows as the cause of that
candidate's result, but it does not repair survivorship, corporate-action, or
execution-data limitations.

I also replayed the price-floor/$50M-ADV factor stress and position-level
cost/latency grid through the shared validator. The largest per-scenario
Sharpe change was below `1.4e-15`; the frozen baseline reconciled within
`5.6e-17`, and the 36 Rule 201-proxy scenario Sharpes matched exactly. These
checks show that the selected positions did not depend on the quarantined
bars. A synthetic capacity regression confirms that an invalid bar remains a
missing session in the 20-session ADV window instead of being skipped over.

The highest-value next work is data and validation quality, not an open-ended
search for a larger Sharpe on those same dates:

1. Preserve every run, including failures, with a frozen config, source hashes,
   full return series, and policy-selection history. This supplies the trial
   count and return matrix needed to estimate selection bias.
2. Reconstruct the investable universe as of each date, including delisted
   common stocks and delisting returns; use contemporaneous corporate actions
   and point-in-time volume. Current membership applied backward is survivorship
   bias, and split-adjusted bars have already moved the results materially.
3. Use quote/trade or broker execution records to calibrate spread, opening
   auction participation, market impact, borrow availability, locate fees,
   halts, and rejected orders. A 5-bp fee assumption and daily OHLC are not a
   fill model. The capacity JSON is only an order/whole-day-ADV comparison.
4. Freeze the candidate and run a prospective paper account with timestamped
   signals and simulated/observed broker fills. Do not pick the best seed or
   revise the rule after seeing prospective returns; any revision starts a new
   trial and needs a new untouched evaluation period.
5. Before considering a real-money pilot, require a preregistered evidence
   gate: net Sharpe and a dependence-aware lower confidence bound, all frozen
   walk-forward folds, plausible cost and borrow stresses, max drawdown, and
   an auditable order-level replay must pass. A point estimate above 1.5 alone
   does not pass. This is an evidence gate, not a guarantee of future results.

## Why these controls matter

Bailey et al. show that testing more strategy configurations increases the
chance of selecting an overfit backtest; their probability-of-backtest-
overfitting framework uses the matrix of candidate return streams rather than
only the reported winner. Bailey and López de Prado's Deflated Sharpe Ratio
adjusts a selected Sharpe for multiple trials and non-normal returns. These
diagnostics are useful only when the tried configurations are recorded, and
they do not prove the market process will remain stationary:
[Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf),
[Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

Novy-Marx and Velikov find that transaction costs change which anomaly rules
remain attractive: lower-turnover strategies fare better after costs, while
many higher-turnover strategies do not. That supports making turnover and
execution feasibility part of selection rather than applying a small flat fee
after selecting a high-gross-return policy:
[A Taxonomy of Anomalies and Their Trading Costs](https://academic.oup.com/rfs/article-abstract/29/1/104/1844518).

Barber et al.'s Taiwan day-trader study reports meaningful persistence among a
small highly skilled group, but says fewer than 1% of day traders
predictably and reliably earned positive abnormal returns net of fees. This is
not a direct estimate for this U.S. strategy; it is a reason to demand
prospective net-of-cost evidence instead of treating training performance as
skill:
[The Cross-Section of Speculator Skill](https://www.sciencedirect.com/science/article/pii/S1386418113000190).

## GPU replication policy

The scheduler defaults to two managed jobs; this replication campaign runs
eight seeds concurrently, one managed job per physical GPU 0–7. The first six
run on GPUs 0–5; seeds 83 and 84 share GPUs 6 and 7 with the pre-existing
workloads there. Its per-GPU
utilization ceiling is 80%; a managed process pauses above 80% and resumes
once utilization is at or below 50%. Each training process has a 25% PyTorch
VRAM fraction, and this project's jobs request at least 8 GiB of free VRAM.
These controls allow independent seed replications on separate GPUs while
yielding to other workloads. The existing processes were left unmanaged.
Seed replications on the already inspected 2021–2026 panel estimate
training-seed variation only; they do not create new market out-of-sample
evidence and must not be used to choose a winning seed.

## Operational and regulatory items

The current simulator has no broker connection, order-state reconciliation,
live borrow/locate check, or broker-specific intraday margin calculation. SEC
approved FINRA's Rule 4210 change replacing the day-trading margin provisions
with intraday margin standards; FINRA states an effective date of June 4,
2026, with a transition period for firms through October 20, 2027. Actual
broker implementation and house requirements can therefore differ during the
transition. The SEC investor bulletin points users to verify requirements with
their broker:
[SEC approval order](https://www.sec.gov/rule-release/34-105226),
[Investor.gov margin bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/margin).

The mathematical limit is unchanged: two possible future market processes can
agree on every observed price and return, then diverge after the sample ends.
One can preserve the measured edge; another can generate negative-mean
strategy returns. Since all finite-backtest statistics are identical under
both histories, no backtest can establish 100% confidence in future Sharpe
without unverified assumptions about future markets. The goal of the protocol
is to improve and measure evidence, not to convert historical Sharpe into a
certainty claim.

## Short-squeeze failure found in the seed replication

Seed 73 selected a short on TDIC at 18.75% of simulated equity for the
2026-05-13 session. In the supplied Yahoo adjusted bars, TDIC opened at 74.625
and closed at 576.25 (+672.2% open-to-close); this single position drove the
account to the simulator's 1e-12 equity floor. The full test return was
effectively -100%, maximum drawdown was -100%, and the reported Sharpe was
still +1.32 because the old environment continued generating returns after
the account had reached the floor. That Sharpe is not a usable strategy
result. Nasdaq records a 1-for-5 TDIC reverse split effective April 20 and a
1-for-25 reverse split effective June 15, 2026; those corporate actions change
the historical dollar scale, not the extreme same-session price ratio in the
bar data ([April alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2026-248),
[June alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2026-404),
[Yahoo history](https://finance.yahoo.com/quote/TDIC/history/)).

The daily simulator now terminates an episode as soon as equity reaches its
floor, reports the ruin flag, and the capacity replay ignores orders after
ruin. The earlier seed 70–74 results were produced before this correction; seed
75 was also already running under the prior code when the issue was found.
Seed 73's selected checkpoint, and any later checkpoint whose replay reaches
ruin, need corrected evaluation before interpreting post-ruin Sharpe
statistics. This fix prevents
meaningless post-bankruptcy returns; it does not make short selling safe or
model margin calls, broker liquidation, or losses beyond account equity.

## External evidence and interpretation

The project contains hundreds of saved experiment and daily-result files, so
its 2024–2026 test block has been reused during strategy development. Seed
replications on that same block measure training-seed sensitivity; they do not
create independent out-of-sample evidence. Bailey et al. describe the
probability of backtest overfitting when researchers select among multiple
configurations on shared history, and the Deflated Sharpe Ratio adjusts for
selection, sample length, skew, and kurtosis ([PBO paper](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf),
[Deflated Sharpe paper](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)).

Day-trading research also makes execution and cost assumptions central. In
Taiwanese exchange records, Barber et al. found that fewer than 1% of day
traders reliably earned positive abnormal returns net of fees; that market and
sample are not a direct estimate for this U.S. strategy, but the finding is a
useful base-rate warning ([study](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/The%20Cross-Section%20of%20Speculator%20Skill.pdf)).
Novy-Marx and Velikov show that accounting for trading costs substantially
reduces the set of apparent anomaly returns that remain statistically and
economically attractive ([study](https://academic.oup.com/rfs/article/29/1/104/1844518)).
The strategy here turns over roughly 375 times per year and the data does not
include executable quotes, short locates, or market impact. Seed 75 drops from
Sharpe 2.36 at 25 bp per side to 1.08 at 50 bp and -2.46 at 100 bp; these are
fixed flat-fee stresses, not a fill model.

FINRA's amended intraday margin standard became effective June 4, 2026, with a
member-firm transition period through October 20, 2027; firms can apply their
own implementation during that period. A brokerage-specific margin and locate
check is therefore part of any later paper-trading protocol
([FINRA overview](https://syndication.finra.org/content/understanding-new-intraday-margin-requirements)).

The additional PSR, moving-block bootstrap, HAC Sharpe, and multiple-testing
sensitivity for seeds 70–84 are recorded in
[`statistical_evidence.md`](statistical_evidence.md), with reproducible numeric
output in [`statistical_evidence_70_84.json`](statistical_evidence_70_84.json).
Those checks show 4/15 seeds at Sharpe 1.5, 8/15 profitable, and one ruined
account; several seed outcomes have drawdowns above 68%. The IID PSR does not
account for autocorrelation or selection; the block bootstrap is conditional
on this reused sample; and the Wilson seed-hit interval assumes independent
seed outcomes even though all fifteen runs use the same market dates. The
DSR-style figures are explicitly trial-count sensitivity probes rather than a
formal DSR because the saved candidate return matrix is still incomplete.

The candidate-matrix loader now includes plain and compressed daily-return
files and rejects streams whose unique date labels are not chronological. The
canonical 502-session panel contains 60 unique streams after deduplication;
exploratory CSCV PBO is 0.000, 0.0076, and 0.0104 across 8, 12, and 16 blocks.
A wider repository search aligns 109 unique streams on the
trailing 251 sessions; its CSCV PBO is 0.0571, 0.0541, and 0.0255, and
2.3%–4.7% of selected in-sample winners have negative complementary-block
Sharpe. Both panels mix strategy families, universes, fees, and execution
settings, and reuse dates already examined during development. These are
exploratory selection diagnostics, not a full search ledger, an untouched
holdout, or future-failure probabilities. The top trailing-year result is a
factor strategy at Sharpe 6.37; details, hashes, and the reproducible
calculations are in the [candidate-matrix report](candidate_matrix_evidence.md),
the [two-year JSON](candidate_matrix_evidence.json), and the
[repository-wide trailing-year JSON](candidate_matrix_recent_251_evidence.json).

The trailing-year panel contains 36 older manager streams: 5/36 reach Sharpe 1.5, 12/36
finish positive, and the median Sharpe is -0.64. Among the common-stock fixed
seed runs 70–84, 14 have complete data for this trailing year; 3/14 reach 1.5
and 7/14 finish positive. Seed 73 is ruined after 346 sessions and is not in
the complete-window CSCV matrix. This is descriptive because the runs share
market dates and include more than one model configuration.

This apparent persistence does not address the leading factor family's data
fragility. The existing split-aware stress report shows Sharpe 0.41 after
excluding reverse-split-history names, 0.70 with the available partial
as-traded price/volume proxy, and 1.13 after validation re-selection using
that proxy. The selected 5 bp rule reaches -0.67 under 50 bp per-side costs.
The action proxy is incomplete and retrospective, and current membership and
adjusted daily bars still limit the simulation. The exploratory CSCV result
does not override these checks or justify a real-money claim.

The highest-Sharpe candidate in that matrix was also replayed under the same
partial split proxy using its exact saved 10 bp-selected rules. Its Sharpe is
1.07 at 5 bp and 0.60 at 10 bp per side; reselecting validation rules on the
proxy gives 1.13 and 0.71. With one extra stale session, the proxy-reselected
5 bp Sharpe is -0.06, with a 5-session block-bootstrap interval of [-1.33,
1.18]. At two stale sessions it is -2.02. The original rules score 1.51 at 5
bp with one extra stale session, but fall to 1.02 at 10 bp. Full details and
daily returns are in the [fixed-rule stress output](factor_long_short_10bp_splitproxy_fixed_stress.json)
and [proxy-reselected stress output](factor_long_short_10bp_splitproxy_reselected_stress.json).
The proxy itself remains partial and retrospective, so these results are
sensitivity evidence rather than a corrected investable backtest.

An action-level audit covers all archived common-stock manager seeds 70–84. Replayed
daily returns match their saved logs within `1.2e-13`. Four of 15 raw runs,
three of 15 split-proxy cash masks, one of 15 side-rescaled paths, and none of
the observed-reverse-split exclusions reach Sharpe 1.5; median cash-mask
Sharpe is -0.274. The cash-mask hits are seeds 73, 78, and 82, whose
five-session bootstrap lower bounds are -0.15, 0.23, and 0.26. Seed 73's raw
path is ruined at session 346; its masked result is a counterfactual on that
shorter period. Seed 75's raw Sharpe 3.535 falls to 1.417 under the mask.
The per-seed outputs and summary are in the [candidate-matrix
report](candidate_matrix_evidence.md). This is an action mask on saved policy
decisions, not policy inference on corrected point-in-time observations; the
corporate-action snapshot is incomplete.

The same seed-75 checkpoint was replayed at the saved 50 bp and 100 bp
per-side costs under this screen. Cash-mask Sharpe is -0.328 at 50 bp
(5-session block-bootstrap 95% interval [-1.64, 0.95]) and -3.582 at 100 bp
(interval [-4.83, -2.36]); the unmasked 100 bp replay is already -2.459.
These outputs are in the [candidate-matrix report](candidate_matrix_evidence.md).

A separate daily meta-selector over saved ridge-policy candidates has a
5-bp-per-side test Sharpe of 1.554 on 251 sessions, but its PSR for Sharpe 1.5
is 0.522, its 5-session bootstrap interval is [-0.44, 3.61], and dropping its
five largest positive days reduces Sharpe to 0.504. Adding one daily session
of latency drops that result to -1.759. The selector's validation Sharpe was
-0.239 at 5 bp; this is a ridge-policy comparator on an already inspected period,
not independent confirmation. Details and per-cost/latency diagnostics are in
the [meta-selector report](../daytrade_sp500_nasdaq_listed_5y_meta_selector_report.md).

## Work that remains before paper or live evaluation

- Replace the present-day ticker roster applied backward in time with a
  point-in-time security and index-membership history that includes delisted
  names, ticker changes, halts, and verified corporate actions.
- Replace daily Yahoo bars and fixed basis-point costs with timestamped quotes
  and prints, auction availability, spread, partial-fill, market-impact,
  latency, and route-specific fee models. The current one-session signal lag
  means the policy sees a prior close and fills at the next open; it does not
  simulate network or broker latency.
- Add historical and live borrow availability, locate fees, recalls, buy-ins,
  and broker-specific short-sale restrictions before testing the short sleeve.
- Replay every order against the intended broker's short-sale and intraday
  margin rules, including rejects and forced liquidations. FINRA's replacement
  intraday-margin standard took effect June 4, 2026, with firms allowed to
  transition through October 20, 2027; firms may apply higher house requirements
  and implementation differs during that transition ([FINRA's investor
  explanation](https://syndication.finra.org/content/understanding-new-intraday-margin-requirements),
  [SEC approval](https://www.sec.gov/rule-release/34-105226)). The current
  75%-gross daily-bar replay has no intraday margin ledger, broker buying-power
  checks, or forced-cover simulation. The SEC also notes that short losses can
  exceed the amount invested and that a broker may liquidate margin positions
  without consulting the customer ([SEC short-sale bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-51),
  [SEC margin bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/understanding-margin-accounts-investor-bulletin)).
- Freeze one strategy and its full configuration, then measure it on genuinely
  new forward paper data with a broker feed and independent execution ledger.
  Re-running seeds or costs on the already reused 2024–2026 block is not a
  substitute for that prospective evidence.

### Point-in-time data availability

The workspace contains a roster dated 2026-12-24 and a partial reverse-split
snapshot, not a point-in-time membership and security-history feed. WRDS says
its historical S&P 500 constituent tool can generate membership for any day
since 1958 and requires a CRSP subscription
([WRDS/CRSP S&P 500 tool](https://wrds-www.wharton.upenn.edu/pages/classroom/the-sp-500/)).
Nasdaq describes its Daily List as including historical additions, delistings,
symbol changes, and splits, with history dating to 1999
([Nasdaq Daily List description](https://www.nasdaqtrader.com/Trader.aspx?id=DailyListPD)).
Nasdaq announced a transition of Daily List delivery to Data Link and says
historical information will be available through a historical table
([Nasdaq transition notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=DTN2026-26));
the required full-history entitlement and current price have not been verified
in this workspace. No such feed was downloaded, so the existing returns remain
conditional on a current roster applied backward and the incomplete action
snapshot. The next point-in-time replay must validate stable security IDs,
announcement versus effective dates, delisted-name price histories, and
universe membership before any model ranking is run.

## GPU run record

Seeds 77–82 ran on GPUs 0–5, and seeds 83–84 shared GPUs 6–7 with the existing
workloads; seed-75 50/100 bp replays later used GPUs 0–1. Every job ran through
the cooperative scheduler with an 80% per-GPU utilization ceiling, a 50%
resume threshold, a 25% PyTorch VRAM fraction, and an 8 GiB free-memory floor.
The scheduler paused and resumed a managed run when one GPU crossed the 80%
threshold. All eight seed replications and both cost replays exited successfully;
the existing workloads were left unmanaged.
