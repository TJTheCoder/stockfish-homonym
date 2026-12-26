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

### Saved AMAGO seed 75 action replay under the split proxy

I replayed the 2,008 target-weight decisions from common-stock AMAGO seed 75
over 502 sessions, from the saved daily bars and next-open fill timestamps.
The replay reproduces the logged daily returns to a maximum absolute
difference of `4.1e-16`; this checks the accounting implementation against
the original artifact. The raw run has Sharpe 3.535, terminal return +8,722%,
and maximum drawdown -36.7%.

Then I applied the available future-reverse-split price and 20-session dollar
ADV proxy at each logged prior-close decision. It rejects 993 of 2,008
positions (49.5%). Rejected positions left in cash produce Sharpe 1.417,
terminal return +186.5%, and drawdown -32.5%; scaling the surviving names back
to the original gross on each side produces Sharpe 1.176, +255.0%, and
drawdown -59.3%. Excluding every name with a reverse split in the supplied
snapshot, without reallocation, produces Sharpe 0.410, +14.3%, and drawdown
-29.0%.

Five-session circular block-bootstrap 95% Sharpe intervals are [2.24, 4.96]
for the raw replay, [0.18, 2.74] for the split-proxy cash mask, [-0.14, 2.54]
for side reallocation, and [-1.01, 2.06] after excluding observed reverse-
split names. These intervals describe block resampling of this one already
examined period; they do not account for choosing this seed from many runs or
for an incomplete split snapshot. The screen is a post-hoc action mask, not a
policy rerun with corrected point-in-time observations, and none of these
results validates live trading.

The replay, inputs' SHA-256 hashes, scenario counts, bootstrap intervals, and
daily returns are saved in
[`amago_seed75_splitproxy_action_audit.json`](amago_seed75_splitproxy_action_audit.json)
and
[`amago_seed75_splitproxy_action_audit_daily.csv`](amago_seed75_splitproxy_action_audit_daily.csv).
The reusable accounting code and its tests are in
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
