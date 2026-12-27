# AMAGO short-side seed results

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Protocol

Each run trains the vendored AMAGO manager on the first 40% of the daily panel,
selects a checkpoint on the following 20%, and evaluates the final 40% once.
Runs use 30 epochs, one actor, four selected names, and 75% short exposure.
The simulator observes the signal close, shorts at the next session open, and
covers at that session close. It charges 5 bp per side and 5% annualized borrow
on short notional, with a $5–$10,000 adjusted-price screen and a $10M
20-session average-dollar-volume screen.

The source file spans 2021-12-27 through 2026-12-24 and contains 5,035,907
daily rows. Its SHA256 is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

Seeds 67–69 used the full current Nasdaq-listed directory plus current S&P 500
members (5,910 symbols in the model), which includes ETFs, warrants, units, and
other non-common securities. They are exploratory runs and do not represent a
common-stock-only universe. Seed 70 uses the saved common-stock roster: 3,757
tickers in the roster file, 3,756 matched stocks in the panel (3,943,650
filtered rows), plus SPY as the benchmark. The roster SHA256 is
`3cd816211049852f0bd481b973eae574f4c404174f9a4574cbb260fa2badaa8b`.
Both rosters are current membership applied historically and have survivorship
bias.

## Exploratory full-listed AMAGO runs

| Seed | Test sessions | Test Sharpe | First 251-session Sharpe | Second 251-session Sharpe | Return | Max drawdown | 5-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 67 | 502 | -0.80 | -2.21 | 0.30 | -45.2% | -57.0% | [-2.01, 0.54] |
| 68 | 502 | 0.03 | 0.37 | -0.80 | -27.2% | -62.6% | [-0.93, 1.58] |
| 69 | 502 | 0.22 | 0.97 | -0.80 | 3.8% | -33.3% | [-1.08, 1.56] |

Seed 67 validation Sharpe was 0.53; seed 68 selected a checkpoint at 1.06
validation Sharpe; seed 69 selected one at 0.15. None of the three reached 1.5
on the full holdout. Seed 68's 25-bp fee result was -1.51 Sharpe. Seed 69's
10-bp and 25-bp fee Sharpes were -0.36 and -2.11; only 19.1% of its rolling
63-session windows reached 1.5.

## Common-stock-only AMAGO runs

| Seed | Test sessions | Test Sharpe | First 251-session Sharpe | Second 251-session Sharpe | Return | Max drawdown | 5-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 70 | 502 | 1.70 | 1.62 | 2.00 | 463.2% | -53.9% | [0.32, 3.50] |
| 71 | 502 | -1.12 | -1.29 | -0.91 | -41.4% | -43.6% | [-2.27, 0.04] |
| 72 | 502 | 0.16 | 0.45 | -0.25 | -2.5% | -48.2% | [-1.06, 1.56] |
| 73 | 346* | 0.97* | 3.39 | -1.10* | -100.0% | -100.0% | [0.25, 4.55]* |
| 74 | 502 | -0.21 | 0.54 | -0.87 | -36.6% | -56.1% | [-1.54, 1.35] |
| 75 | 502 | 3.53 | 2.89 | 4.22 | 8,721.6% | -36.7% | [2.27, 4.98] |
| 76 | 502 | 0.49 | 1.70 | -0.58 | 25.3% | -59.3% | [-0.66, 1.87] |

Seed 70 is the first run using only the saved common-stock roster. Its
validation-selected checkpoint scored 1.09 Sharpe, with 53.7% return and
-33.9% drawdown. On the two-year test, 55.5% of the rolling 63-session windows
reached 1.5. This is a positive point estimate, but its bootstrap lower bound
is 0.32, its test drawdown is -53.9%, and its Sharpe falls to 0.91 at 10 bp and
0.38 at 25 bp per side. The fixed 60-session close-momentum comparator scored
2.25 with a -42.9% drawdown and bootstrap interval [1.00, 3.84]. Seed 71's
validation winner scored 1.35, but its test Sharpe was -1.12; both test folds
were negative, and its 10-bp and 25-bp fee Sharpes were -1.98 and -4.56. Only
0.2% of its rolling 63-session windows reached 1.5. Seed 72 selected a
checkpoint at 0.48 validation Sharpe; test Sharpe was 0.16, its folds were 0.45
and -0.25, and its 10-bp and 25-bp fee Sharpes were -0.35 and -1.33. Only
22.0% of its rolling 63-session windows reached 1.5. Seed 73's initial
pre-fix report showed +1.32 Sharpe over 502 rows because it continued after
the account had reached the equity floor. The corrected replay stops on the
346th test session (2026-05-13), records a total loss, and computes 0.97
Sharpe over the surviving rows through ruin. Its second segment is only 95
sessions and ends in the loss, not a full second half. The block bootstrap
interval for this path is not a solvency measure: resamples that omit the
single ruin event can have a positive Sharpe. Seeds 74 and 75 were replayed
with the corrected code and did not hit the ruin floor; their results match
the earlier full-length replays. Seed 75's 5-bp result is unusually strong and
remains above 2 at the modeled 25-bp-per-side cost, but it was selected and
evaluated on the same repeatedly reused test block. Seed 76 was trained and
evaluated after the ruin fix; its test Sharpe was 0.49, both higher-cost cases
were negative, and only 31.6% of its 63-session windows reached 1.5. Across
seeds 70–76 only two of seven full-horizon outcomes reached 1.5 at the 5-bp
cost, and seed 73 lost the account. These runs do not establish a consistent,
executable 1.5+ edge.

The additional IID probabilistic-Sharpe, moving-block-bootstrap, HAC Sharpe,
Wilson seed-hit interval, and multiple-testing sensitivity are in
[`statistical_evidence.md`](statistical_evidence.md). Eight more training seeds
were run with the same fixed settings and reused test block:

| Seed | Test Sharpe | Return | Max drawdown | Ruin |
|---:|---:|---:|---:|:---:|
| 77 | -0.48 | -51.1% | -66.3% | No |
| 78 | 1.67 | +452.9% | -45.6% | No |
| 79 | 0.90 | +84.9% | -42.6% | No |
| 80 | 1.39 | +384.0% | -80.0% | No |
| 81 | 0.83 | +94.9% | -68.2% | No |
| 82 | 1.70 | +615.7% | -73.9% | No |
| 83 | -0.28 | -29.5% | -52.5% | No |
| 84 | 0.12 | -39.8% | -81.9% | No |

Across seeds 70–84, four of fifteen reach 1.5, eight finish profitable, and
one loses the simulated account. All share the reused test period, so these
additional seeds measure training-seed variation rather than provide new
market out-of-sample evidence.

## High-fee stress on selected seed 75

The same seed-75 checkpoint was replayed with 50 and 100 bp per-side flat
notional cost, leaving the 5% annual borrow and fixed policy unchanged. Its
already reported 5/10/25 bp results are included for comparison:

| Fee per side | Test Sharpe | Terminal return | Max drawdown | 5-session bootstrap Sharpe 95% interval |
|---:|---:|---:|---:|---:|
| 5 bp | 3.535 | +8,721.6% | -36.7% | [2.29, 4.99] |
| 10 bp | 3.169 | +4,933.7% | -37.8% | — |
| 25 bp | 2.357 | +1,519.3% | -31.8% | — |
| 50 bp | 1.081 | +172.7% | -53.4% | [-0.11, 2.53] |
| 100 bp | -2.459 | -98.6% | -98.7% | [-3.56, -1.19] |

At 50 bp, the block-bootstrap fraction reaching Sharpe 1.5 is 32.0%; at 100
bp it is 0%. The 50/100 bp replays use the same selected checkpoint and reused
test period, so they are execution-cost stress results, not independent
validation. They still do not model quote spreads, market impact, borrow
availability, or locate fees.

## Split-proxy action audit for seeds 70–84

The saved target-weight actions for all 15 common-stock seeds were replayed
against their logged next-open fills. Reconstructed daily returns match the
saved series within `1.2e-13`. Four of 15 raw runs, three of 15 cash-mask
paths, one of 15 side-rescaled paths, and zero of 15 observed-split-name
exclusions reach Sharpe 1.5; median cash-mask Sharpe is -0.274. The three
cash-mask hits are seeds 73, 78, and 82, but their five-session bootstrap
lower bounds are -0.15, 0.23, and 0.26. Seed 73's raw run is ruined at session
346, making its masked 1.57 Sharpe a counterfactual on a shorter path. Seed
75 falls from raw Sharpe 3.535 to 1.417 under the cash mask; seed 70 falls
from 1.703 to 0.534.

At 50 bp per side, seed 75 falls from raw Sharpe 1.081 to -0.328 under the
cash mask; at 100 bp, it falls from -2.459 to -3.582. This test masks saved
decisions instead of rerunning the policy with corrected historical
observations. The split-action snapshot is incomplete, and all seeds share
the same already-inspected market block. Per-seed metrics, bootstrap
intervals, input hashes, and daily returns are saved in the matching
`amago_seed70_splitproxy_action_audit.json` through
`amago_seed84_splitproxy_action_audit.json` files and their `_daily.csv`
files. The aggregate is in `amago_seed70_84_splitproxy_summary.json` and
`.csv`; reproduction is documented in the
[candidate-matrix report](candidate_matrix_evidence.md).

The same seed-75 checkpoint's higher-cost replays were also screened. At 50
bp per side, Sharpe falls from 1.081 unmasked to -0.328 with the cash mask;
at 100 bp it falls from -2.459 to -3.582. The cash-mask 5-session bootstrap
intervals are [-1.64, 0.95] and [-4.83, -2.36], respectively. The 100 bp
interval stays below zero in this resampling diagnostic, but it is still a
single reused historical path, not a forecast. Full scenario outputs and
daily returns are in `amago_seed75_fee50_splitproxy_action_audit.json` and
`amago_seed75_fee100_splitproxy_action_audit.json` and their `_daily.csv`
files.

## Order-capacity screen

`amago_capacity.py` sizes each saved target leg as starting capital times the
strategy's prior-session equity times the absolute target weight, then divides
by that symbol's trailing 20-session mean adjusted close times volume as of the
decision-date close. This uses all 502 test sessions for each seed and 6,024
target orders total. Across seeds 70–76, it uses 3,358 strategy sessions and
13,432 target short-entry legs; seed 73 stops at its ruin event. The account is
compounded at the simulated return path, so these are not estimates for a
fixed, capped net asset value.

| Starting capital | Pooled median participation | Pooled 95th percentile | Pooled 99th percentile | Maximum | Orders above 5% ADV |
|---:|---:|---:|---:|---:|---:|
| $100,000 | 0.053% | 0.797% | 4.293% | 16.618% | 102 / 13,432 |
| $250,000 | 0.134% | 1.992% | 10.732% | 41.546% | 298 / 13,432 |
| $500,000 | 0.267% | 3.983% | 21.464% | 83.092% | 564 / 13,432 |
| $999,000 | 0.534% | 7.959% | 42.886% | 166.017% | 1,066 / 13,432 |

Seed 75 alone ends at 88.22x its starting equity; at a $999,000 starting
capital its simulated p95 order participation is 52.70% of whole-day ADV,
maximum participation is 166.02%, and 759 of 2,008 orders exceed 5% of ADV.
Even at $100,000 starting capital, its p95 is 5.28% and 102 orders exceed 5%
of ADV because the simulation compounds the unusually large return path. These
ratios compare a single entry order with a whole day's volume. They do not
model the volume available at the opening auction, spread, queue position,
impact, intraday exit orders, short locates, or whether historical shares and
dollar ADV are correct after corporate actions. They do not establish capacity
or executable returns. Reproduce the calculation with
`python -m stockfish_homonym.train.amago_capacity`.

The final 70–84 replay includes 29,495 short-entry order observations (seed 73
ends early at ruin):

| Starting capital | Pooled median participation | Pooled 95th percentile | Pooled 99th percentile | Maximum | Orders above 5% ADV |
|---:|---:|---:|---:|---:|---:|
| $100,000 | 0.057% | 0.579% | 2.024% | 16.618% | 102 / 29,495 |
| $250,000 | 0.142% | 1.447% | 5.060% | 41.546% | 299 / 29,495 |
| $500,000 | 0.285% | 2.893% | 10.121% | 83.092% | 685 / 29,495 |
| $999,000 | 0.569% | 5.781% | 20.222% | 166.017% | 1,794 / 29,495 |

The outlier remains seed 75: at $100,000, its p95 order is 5.28% of whole-day
ADV and 102 of 2,008 order legs exceed 5%. Seeds 77–84 each have p95
below 1% at $100,000, but their pooled capacity does not resolve the outlier's
execution risk or model opening-auction, spread, impact, exit, and locate costs.

## What the holdout can establish

No finite backtest can give 100% confidence about future Sharpe without
additional assumptions about the future market distribution. To see why, take
any finite observed price history and the resulting policy. Two market
processes can produce exactly that same history: one can continue with a
favorable return process, while another changes after the last observed day to
a process that makes this policy lose with positive variance and negative
mean. Every statistic computed from the shared history is identical under the
two processes, but the latter has negative future Sharpe. The data cannot
distinguish those worlds; a confidence claim requires assumptions that this
backtest does not verify. The measured seed dispersion, weak fee sensitivity,
large drawdowns, and missing execution data are concrete additional reasons
this policy is not validated for real-money deployment.

## Limits of the simulation

The daily OHLC replay has no quote-level spread or market-impact model, live
order latency, broker-specific borrow availability or locate fees, forced
buy-ins, halts, taxes, or point-in-time membership history. It uses vendor-
adjusted OHLCV without independently reconstructing point-in-time corporate
actions and volumes; reverse-split histories may affect the price and ADV
screens. The result therefore describes this historical simulation only. In
live US short selling,
the executing broker must satisfy Regulation SHO locate requirements before
effecting a short sale; the model has no borrow feed or broker integration
([SEC Regulation SHO investor guidance](https://www.sec.gov/investor/pubs/regsho.htm)).

## Artifacts

`amago_short_seed67/`, `amago_short_seed68/`, and `amago_short_seed69/` contain
the full-listed run metrics, configs, validation scores, daily returns,
selection audits, and intraday action records. Seed 67 also has its selected
policy weights. `amago_common_seed70/` contains the common-stock run's selected
policy, full metrics, daily returns, validation scores, and action audit. The
`amago_common_seed71/` and `amago_common_seed72/` contain their metrics, configs,
validation scores, daily returns, and action audits. `amago_common_seed75/`
also contains the exact selected checkpoint and run metadata used for the
higher-cost replays. The compact
`amago_common_seed_replications.json` records provenance, metrics, fee
sensitivity, bootstrap intervals, and test-half summaries for seeds 70–76.
`statistical_evidence_70_76.json` contains the added 10,000-replicate
confidence diagnostics for those seeds.
`amago_common_seed77/` through `amago_common_seed84/` contain each added
replication's metrics, config, compressed daily policy returns, compressed
order audit, and selected validation score. Model checkpoints are omitted.
`statistical_evidence_70_84.json` contains 10,000-replicate statistical
diagnostics for all fifteen seeds.
`amago_common_seed75_fee50/` and `amago_common_seed75_fee100/` contain the
fixed-checkpoint high-fee replays; `seed75_cost_stress_50_100.json` contains
their 10,000-replicate bootstrap summaries.
Directories `amago_common_seed73/` through `amago_common_seed76/` contain
compressed daily returns, compact selected-order audits, and validation-score
files. The exact seed 75 checkpoint has SHA256
`eee656b541dc6908ad417afd5d9dfae56a01e270446aeb808542cea35fe7f0a6`; weights
for seeds 73, 74, and 76 were omitted. The seven-seed capacity output is in
`amago_common_seed_capacity_70_76.json`; extended 70–82 and final 70–84 outputs
are in `amago_common_seed_capacity_70_82.json` and
`amago_common_seed_capacity_70_84.json` respectively.
