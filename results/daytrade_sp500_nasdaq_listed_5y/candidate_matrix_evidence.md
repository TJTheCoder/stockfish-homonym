# Saved candidate matrix and CSCV diagnostic

## Scope and result

The loader now reads both plain and compressed CSVs. It produces two
date-aligned candidate panels:

| Panel | Parsed candidate files | Common-date files | Unique return streams | Families |
|---|---:|---:|---:|---|
| Canonical two-year panel, 2024-12-24–2026-12-24 | 78 | 54 | 53 | 19 AMAGO, 17 factor, 17 side-only |
| Repository-wide trailing year, 2025-12-26–2026-12-24 | 154 | 110 | 102 | 31 AMAGO, 21 factor, 17 side-only, 24 ridge/MLP, 9 other |

The two-year panel collapses one exact duplicate. The trailing-year panel
truncates longer streams to their last 251 sessions, collapses eight exact
duplicates, leaves 44 files on shorter or different date panels out, and
excludes one multi-scenario execution-stress table because it repeats session
dates for different scenarios. Duplicate groups, source paths, return-stream
hashes, and per-candidate statistics are recorded
in [`candidate_matrix_evidence.json`](candidate_matrix_evidence.json) and
[`candidate_matrix_recent_251_evidence.json`](candidate_matrix_recent_251_evidence.json).

The combinatorially symmetric cross-validation (CSCV) diagnostic on the
two-year panel gave PBO 0.000, 0.0076, and 0.0108 using 8, 12, and 16
contiguous blocks. On the repository-wide trailing-year panel, PBO was 0.0571,
0.0541, and 0.0255 for 70, 924, and 12,870 complementary half-sample
partitions. The median Sharpe of the trailing-year in-sample winner on
complementary blocks ranged from 4.73 to 6.08; 2.3%–4.7% of selected winners
had negative complementary-block Sharpe. These are low exploratory CSCV
overfit rates within saved candidate subsets, not a complete search ledger or
probabilities of future success.

The RL subset is weaker than the cross-family winner: among 31 AMAGO streams
on the trailing-year panel, 4 reach Sharpe 1.5 and 9 finish positive; median
Sharpe is -0.70. Within the fixed common-stock seed series 70–84, 14 have a
complete trailing-year return stream: 3 reach 1.5 and 7 finish positive.
Seed 73 is absent from that complete-window count because its account is
ruined on session 346. These runs share the same dates and include differing
model configurations, so this is a descriptive consistency check rather than
an independent-seed success probability.

On the trailing-year panel the same factor candidate is the best on both
halves: Sharpe 7.13 on the first 125 sessions and 5.77 on the final 126. The
full two-year result is Sharpe 4.69, terminal return +4,134%, and maximum
drawdown -28.1%. These large measurements remain conditional on a repeatedly
inspected window and the strategy's data and execution assumptions. The best
stream is not AMAGO, and the matrix does not show that the AMAGO family
consistently reaches 1.5.

## Why this does not pass the evidence gate

These are exploratory CSCV diagnostics on saved, date-aligned subsets, not a
formal estimate for the entire research search. The 102 trailing-year columns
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

### Saved AMAGO seeds 73–76 under the split proxy

I replayed the compact saved target-weight logs for seeds 73–76 against the
daily bar panel and next-open fill timestamps. Each replay matches its logged
daily returns within `1.2e-13`. Applying the available future-reverse-split
price and 20-session dollar ADV proxy at each logged prior-close decision
produces:

| Seed | Sessions | Raw Sharpe | Raw result | Rejected positions | Mask to cash Sharpe | Rescale by side Sharpe | Exclude observed split names Sharpe | Mask 5-session bootstrap 95% interval |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 73 | 346 | 0.971 | Ruined at -100% | 218 / 1,384 | 1.573 | 1.316 | 1.315 | [-0.15, 3.25] |
| 74 | 502 | -0.206 | -36.6% | 476 / 2,008 | -0.933 | -1.131 | -1.085 | [-2.29, 0.39] |
| 75 | 502 | 3.535 | +8,721.6% | 993 / 2,008 | 1.417 | 1.176 | 0.410 | [0.18, 2.74] |
| 76 | 502 | 0.490 | +25.3% | 238 / 2,008 | -0.356 | -0.547 | -0.205 | [-1.45, 0.98] |

Only one of four cash-mask replays reaches Sharpe 1.5; none of the four
side-rescaled or observed-split-exclusion scenarios do. Seed 73 is a shorter
ruined run: its mask avoids the recorded ruin event and therefore creates a
counterfactual 346-session path. Seed 75's raw high-Sharpe path falls below
1.5 under the cash mask, and the other full-length seeds remain negative or
below target. These are post-hoc position screens, not policy reruns on
corrected point-in-time observations. The reverse-split action snapshot is
incomplete and retrospective, and the block-bootstrap intervals do not
account for choosing these seeds from the larger set of experiments.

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
`amago_seed{73,74,75,76}_splitproxy_action_audit.json` and
`_daily.csv` files. The reusable accounting code and tests are in
[`amago_action_replay.py`](../../stockfish_homonym/train/amago_action_replay.py)
and [`test_amago_action_replay.py`](../../tests/test_amago_action_replay.py).

Reproduce it from the repository root with:

```bash
python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_seed75/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_seed75_splitproxy_action_audit.json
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
