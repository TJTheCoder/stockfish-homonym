# Saved candidate matrix and CSCV diagnostic

> **Correction notice (2026-12-26):** Split-aware tables and AMAGO action
> audits below used a double-adjusted dollar-ADV proxy and are superseded.
> See [the correction record](split_proxy_adv_correction.md). Other results
> that do not use reverse-split actions are unaffected by this specific bug.

## Scope and result

The loader now reads both plain and compressed CSVs. It produces two
date-aligned candidate panels:

| Panel | Parsed candidate files | Common-date files | Unique return streams | Families |
|---|---:|---:|---:|---|
| Canonical two-year panel, 2024-12-24–2026-12-24 | 86 | 62 | 60 | 24 AMAGO, 17 factor, 19 side-only |
| Repository-wide trailing year, 2025-12-26–2026-12-24 | 162 | 118 | 109 | 36 AMAGO, 21 factor, 19 side-only, 24 ridge/MLP, 9 other |

The two-year panel collapses two exact duplicates. The trailing-year panel
truncates longer streams to their last 251 sessions, collapses nine exact
duplicates, leaves 44 files on shorter or different date panels out, and
excludes one multi-scenario execution-stress table because it repeats session
dates for different scenarios. Duplicate groups, source paths, return-stream
hashes, and per-candidate statistics are recorded
in [`candidate_matrix_evidence.json`](candidate_matrix_evidence.json) and
[`candidate_matrix_recent_251_evidence.json`](candidate_matrix_recent_251_evidence.json).

Every included return file now must have unique, strictly chronological date
labels before its stream can enter CSCV. All streams in these regenerated
panels passed that check. The CSCV implementation also averages exact
in-sample winner ties rather than choosing one candidate by filename; neither
current panel had an in-sample winner tie for the tested block counts.

The combinatorially symmetric cross-validation (CSCV) diagnostic on the
two-year panel gave PBO 0.000, 0.0076, and 0.0104 using 8, 12, and 16
contiguous blocks. On the repository-wide trailing-year panel, PBO was 0.0571,
0.0541, and 0.0255 for 70, 924, and 12,870 complementary half-sample
partitions. The median Sharpe of the trailing-year in-sample winner on
complementary blocks ranged from 4.72 to 6.08; 2.3%–4.7% of selected winners
had negative complementary-block Sharpe. These are low exploratory CSCV
overfit rates within saved candidate subsets, not a complete search ledger or
probabilities of future success.

The RL subset is weaker than the cross-family winner: among 36 AMAGO streams
on the trailing-year panel, 5 reach Sharpe 1.5 and 12 finish positive; median
Sharpe is -0.64. Within the fixed common-stock seed series 70–84, 14 have a
complete trailing-year return stream: 3 reach 1.5 and 7 finish positive.
Seed 73 is absent from that complete-window count because its account is
ruined on session 346. These runs share the same dates and include differing
model configurations, so this is a descriptive consistency check rather than
an independent-seed success probability.

On the full two-year panel, the first-half winner is now
`factor_common_stock_walkforward_5bp_audit_test_daily.csv` (Sharpe 5.03; its
second-half Sharpe is 4.00), while the second-half winner is
`factor_long_short_walkforward_10bp_test_daily.csv` (Sharpe 6.37; its
first-half Sharpe is 3.46). On the trailing-year panel this 10 bp long/short
factor stream remains best on both halves: Sharpe 7.13 on the first 125
sessions and 5.77 on the final 126. The
full two-year result is Sharpe 4.69, terminal return +4,134%, and maximum
drawdown -28.1%. These large measurements remain conditional on a repeatedly
inspected window and the strategy's data and execution assumptions. The best
stream is not AMAGO, and the matrix does not show that the AMAGO family
consistently reaches 1.5.

## Why this does not pass the evidence gate

These are exploratory CSCV diagnostics on saved, date-aligned subsets, not a
formal estimate for the entire research search. The 109 trailing-year columns
mix strategy families, universes, costs, and execution settings; 44 files on
other date panels and runs absent from the repository are not included. The
test dates and many candidate rules had already been examined. CSCV does not
repair that search history or create a new forward holdout. The method is
described in Bailey et al.'s
[Probability of Backtest Overfitting paper](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf);
the project-specific limits here are why the observed PBO values should not be
read as probabilities of future failure.

The leading factor family also depends strongly on data treatment. In the
existing [execution stress report](factor_execution_stress_report.md),
excluding names with reverse splits observed later in the sample reduced the
5 bp result to Sharpe 0.41. Applying the available partial as-traded price and
volume proxy reduced the fixed-rule result to 0.70 and the validation-reselected
result to 1.13. That proxy is incomplete and retrospective; the source uses
adjusted daily bars and today's roster applied historically. The same report
shows the selected 5 bp rule at Sharpe -0.67 under 50 bp per-side costs. The
candidate-matrix PBO does not resolve any of these universe, corporate-action,
or fill-model issues.

### Exact matrix-winner split-proxy replay

The matrix winner's original rules were then replayed with the saved partial
reverse-split price/ADV proxy. They use `range_mean_20` reversal with 4 names
per side in fold 1 and 8 in fold 2, selected at 10 bp per side with 5% annual
borrow. The proxy replay uses the same 3,756-symbol current roster and daily
Yahoo bars; it is retrospective and incomplete. Results are annualized
Sharpe:

| Rule selection | Extra stale sessions | 5 bp / side | 10 bp / side | 25 bp / side |
|---|---:|---:|---:|---:|
| Original uncorrected validation rules | 0 | 1.070 | 0.603 | -0.795 |
| Original uncorrected validation rules | 1 | 1.509 | 1.022 | -0.438 |
| Original uncorrected validation rules | 2 | 1.127 | 0.621 | -0.893 |
| Re-selected on split proxy at 10 bp | 0 | 1.127 | 0.710 | -0.542 |
| Re-selected on split proxy at 10 bp | 1 | -0.055 | -0.506 | -1.853 |
| Re-selected on split proxy at 10 bp | 2 | -2.020 | -2.502 | -3.938 |

For the proxy-reselected 5 bp row, the 5-session block-bootstrap Sharpe
interval is [-0.22, 2.49] at zero extra delay, [-1.33, 1.18] at one stale
session, and [-3.30, -0.81] at two. The one positive 1.509 result belongs to
the original rules and exactly 5 bp modeled costs; it falls to 1.022 at 10 bp.
These fixed-basis-point tests still omit quote spreads, impact, real short
locates, and broker fills.

For the proxy-reselected zero-delay 5 bp scenario, the 95th-percentile order
size is 0.115% of trailing 20-session dollar ADV at $100k starting capital
and 1.15% at $1m; maximums are 0.189% and 1.89%. This is only a daily-ADV
participation screen, not a market-impact or fill estimate.

The detailed fixed-rule and proxy-reselected outputs, with daily scenario
returns and participation summaries, are saved in
[`factor_long_short_10bp_splitproxy_fixed_stress.json`](factor_long_short_10bp_splitproxy_fixed_stress.json)
and
[`factor_long_short_10bp_splitproxy_reselected_stress.json`](factor_long_short_10bp_splitproxy_reselected_stress.json),
with corresponding daily returns in
[`fixed daily CSV`](factor_long_short_10bp_splitproxy_fixed_stress_daily.csv)
and
[`reselected daily CSV`](factor_long_short_10bp_splitproxy_reselected_stress_daily.csv).
The older 10 bp baseline JSON was missing fold dates and represented its
uncapped maximum price as an absent field; that metadata is now present, and
the stress runner treats a missing or null ceiling as uncapped. The replay
code and regression test cover this compatibility behavior.

### Saved AMAGO seeds 70–84 under the split proxy

I replayed the saved target-weight logs for all 15 common-stock seeds against
the daily bar panel and logged next-open fills. Each reconstructed daily
return series matches its saved log within `1.2e-13`. The split proxy applies
the available future-reverse-split price adjustment and 20-session dollar ADV
screen at each logged prior-close decision.

| Seed | Sessions | Raw Sharpe | Mask to cash Sharpe | Rescale by side Sharpe | Exclude observed split names Sharpe | Rejected positions under cash mask |
|---:|---:|---:|---:|---:|---:|---:|
| 70 | 502 | 1.703 | 0.534 | -0.151 | 0.166 | 693 / 2,008 |
| 71 | 502 | -1.115 | -1.115 | -1.115 | -1.115 | 0 / 2,008 |
| 72 | 502 | 0.157 | -0.253 | -0.232 | -0.807 | 71 / 2,008 |
| 73 | 346 | 0.971 | 1.573 | 1.316 | 1.315 | 218 / 1,384 |
| 74 | 502 | -0.206 | -0.933 | -1.131 | -1.085 | 476 / 2,008 |
| 75 | 502 | 3.535 | 1.417 | 1.176 | 0.410 | 993 / 2,008 |
| 76 | 502 | 0.490 | -0.356 | -0.547 | -0.205 | 238 / 2,008 |
| 77 | 502 | -0.477 | -1.271 | -1.181 | -1.729 | 277 / 2,008 |
| 78 | 502 | 1.672 | 1.547 | 1.514 | 0.173 | 749 / 2,007 |
| 79 | 502 | 0.903 | -0.274 | -0.049 | -0.610 | 320 / 2,008 |
| 80 | 502 | 1.393 | -1.018 | -0.543 | -0.715 | 1,008 / 2,008 |
| 81 | 502 | 0.832 | -0.001 | -0.180 | -0.643 | 448 / 2,008 |
| 82 | 502 | 1.698 | 1.577 | 1.137 | 0.485 | 1,013 / 2,008 |
| 83 | 502 | -0.275 | -0.750 | -0.817 | -1.353 | 30 / 2,008 |
| 84 | 502 | 0.122 | -1.540 | -1.488 | -0.800 | 722 / 2,008 |

Four of 15 raw runs and three of 15 cash-mask paths reach Sharpe 1.5; one of
15 side-rescaled paths does, and none of the reverse-split-name exclusions do.
The median cash-mask Sharpe is -0.274. The three cash-mask passes are seeds
73, 78, and 82; their five-session bootstrap lower bounds are -0.15, 0.23,
and 0.26, all below 1.5. Seed 73's raw path is ruined at session 346, so its
screened 1.573 result is a counterfactual on a shorter path. Seed 75's raw
Sharpe of 3.535 falls to 1.417 under the cash mask. These are post-hoc
position screens, not policy reruns on corrected point-in-time observations;
the split snapshot is incomplete and retrospective. The seeds share the same
market block and do not provide independent market samples.

The exact seed-75 checkpoint's preserved 50 bp and 100 bp fee replays were
also screened. At 50 bp per side, the raw Sharpe is 1.081 and the cash-mask
Sharpe is -0.328 (bootstrap interval [-1.64, 0.95]); at 100 bp, raw Sharpe is
-2.459 and the cash-mask Sharpe is -3.582 (interval [-4.83, -2.36]). The
screen rejects 899/2,008 and 961/2,008 positions respectively. This combines
the same retrospective split proxy with fixed flat costs, not observed live
fills. Full results are in the `amago_seed75_fee{50,100}_splitproxy_action_audit`
JSON and daily CSV files.

The replay outputs, input SHA-256 hashes, scenario details, bootstrap
intervals, and daily returns are saved per seed in the matching
`amago_seed{70..84}_splitproxy_action_audit.json` and `_daily.csv` files.
The cross-seed summary is in
[`amago_seed70_84_splitproxy_summary.json`](amago_seed70_84_splitproxy_summary.json)
and [`amago_seed70_84_splitproxy_summary.csv`](amago_seed70_84_splitproxy_summary.csv).
The aggregation CLI is
[`summarize_amago_action_replays.py`](../../stockfish_homonym/train/summarize_amago_action_replays.py).
The reusable accounting code and tests are in
[`amago_action_replay.py`](../../stockfish_homonym/train/amago_action_replay.py)
and [`test_amago_action_replay.py`](../../tests/test_amago_action_replay.py);
the summary checks are in
[`test_summarize_amago_action_replays.py`](../../tests/test_summarize_amago_action_replays.py).

Reproduce it from the repository root with:

```bash
python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_seed75/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_seed75_splitproxy_action_audit.json
```

Aggregate the complete 70–84 seed range with:

```bash
python -m stockfish_homonym.train.summarize_amago_action_replays \
  --results-dir results/daytrade_sp500_nasdaq_listed_5y \
  --first-seed 70 --last-seed 84 \
  --output-json results/daytrade_sp500_nasdaq_listed_5y/amago_seed70_84_splitproxy_summary.json \
  --output-csv results/daytrade_sp500_nasdaq_listed_5y/amago_seed70_84_splitproxy_summary.csv
```

The current records therefore contain evidence that a common signal appears
across many saved partitions of this historical panel, alongside evidence that
the headline edge is fragile to investable-universe and execution assumptions.
They do not establish a real-money strategy with a dependable Sharpe above
1.5. A prospective, frozen paper run with point-in-time securities,
corporate-action data, quotes, actual latency, and broker-specific borrow and
fills remains necessary. See the
[research validation protocol](research_validation_protocol.md).

## Reproduction

From the repository root:

```bash
python -m stockfish_homonym.train.candidate_matrix_evidence \
  --results-dir results/daytrade_sp500_nasdaq_listed_5y \
  --block-counts 8 12 16 \
  --output results/daytrade_sp500_nasdaq_listed_5y/candidate_matrix_evidence.json
```

The implementation is in
[`candidate_matrix_evidence.py`](../../stockfish_homonym/train/candidate_matrix_evidence.py).

To regenerate the broader trailing-year panel:

```bash
python -m stockfish_homonym.train.candidate_matrix_evidence \
  --results-dir results \
  --tail-sessions 251 \
  --block-counts 8 12 16 \
  --output results/daytrade_sp500_nasdaq_listed_5y/candidate_matrix_recent_251_evidence.json
```
