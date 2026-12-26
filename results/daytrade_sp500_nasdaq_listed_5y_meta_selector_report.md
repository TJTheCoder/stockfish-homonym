# Validation-selected daily meta-policy replay

## Reproducible policy

The selector chooses from four saved daily ridge-policy return streams named
`raw`, `clip1`, `clip5`, and `residual`. For each session it scores each
candidate using its trailing Sharpe over the prior 126 sessions only, chooses
the highest score, and stays in cash when that score is at or below −0.5. A
20-combination validation grid compared windows 20, 42, 63, and 126 against
thresholds −0.5, 0, 0.5, 1, and 1.5. It chose 126 / −0.5 on validation Sharpe
0.021; the selected configuration had 0.118 train Sharpe. The saved daily
returns and turnover reproduce the earlier `meta_policy_selected_daily.csv`
exactly over all 1,254 sessions.

The earlier `meta_policy_selected.json` reports validation Sharpe 0.008 over
251 rows by including the final training session in validation. This replay
uses the non-overlapping 250-session validation interval, 2024-12-25 through
2025-12-25; it selected the same 126 / −0.5 parameters.

The candidate files use 1 bp per-side source costs. Fee sensitivities reprice
the saved one-session positions from daily OHLC with the `DayTradePortfolioEnv`
entry and exit cost convention. An additional latency session uses the prior
session's saved positions against the current session's open and close. No
candidate position had missing open or close prices in the tested scenarios.

## Results

| Fee per side | Extra daily signal delay | Test Sharpe | Test return | Max drawdown | 95% five-session bootstrap interval |
|---:|---:|---:|---:|---:|---:|
| 1 bp | 0 | 1.906 | 136.72% | −29.40% | [−0.21, 3.98] |
| 5 bp | 0 | 1.554 | 107.35% | −34.28% | [−0.51, 3.57] |
| 5 bp | 1 | −1.759 | −67.18% | −67.83% | [−3.40, −0.02] |
| 5 bp | 2 | 0.373 | 3.48% | −43.89% | [−1.78, 2.28] |
| 10 bp | 0 | 1.527 | 131.08% | −42.82% | [−0.59, 3.58] |
| 25 bp | 0 | 1.463 | 128.57% | −35.22% | [−0.59, 3.41] |

At 1 bp, the selected test had 1.906 Sharpe, but train and validation Sharpes
were 0.118 and 0.021. The minimum 63-session rolling test Sharpe was −1.04;
61.4% of windows reached 1.5. Its five strongest positive sessions
contributed 61.1 percentage points of return, and removing those sessions
reduced Sharpe to 0.87. At 5 bp without extra delay, the point estimate remains
above 1.5 but the bootstrap interval includes zero; one extra daily session
of latency makes the result strongly negative.

Reselecting the 20 selector settings on validation at 5 bp chose a 126-session
window with a 1.5 threshold, which held cash for all 250 validation sessions.
Its no-delay test Sharpe was 1.418. Repeating validation selection with a
one-session delay chose the same cash setting and stayed in cash through test.
Thus the 5 bp point estimate above 1.5 depends on carrying forward the
1 bp-selected threshold; the 5 bp validation-only selector did not find a
trading rule with positive validation Sharpe.

## Supplemental statistical diagnostics

The one-year selector test slice was recomputed with 10,000 moving-block
bootstrap replicates and IID-moment PSR. These intervals and probabilities are
conditional on this already inspected test window; the PSR does not adjust for
serial dependence or strategy search.

| Scenario | Validation Sharpe | Test Sharpe | IID PSR: Sharpe ≥ 1.5 | 5-session bootstrap 95% interval | Bootstrap fraction ≥ 1.5 | Bootstrap fraction positive return | Sharpe after dropping top 5 days |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 bp, no extra delay | 0.021 | 1.906 | 0.659 | [-0.14, 3.98] | 0.648 | 0.941 | 0.873 |
| 0 bp, no extra delay | -0.141 | 1.994 | 0.691 | [-0.03, 4.09] | 0.679 | 0.952 | 0.966 |
| 5 bp, no extra delay | -0.239 | 1.554 | 0.522 | [-0.44, 3.61] | 0.520 | 0.891 | 0.504 |
| 5 bp, +1 session delay | -1.053 | -1.759 | 0.000 | [-3.43, 0.06] | 0.000 | 0.014 | -2.991 |
| 5 bp, +2 session delay | 1.826 | 0.373 | 0.127 | [-1.77, 2.21] | 0.129 | 0.531 | -1.181 |
| 10 bp, no extra delay | -1.362 | 1.527 | 0.511 | [-0.57, 3.60] | 0.505 | 0.858 | 0.291 |
| 25 bp, no extra delay | -1.018 | 1.463 | 0.485 | [-0.58, 3.44] | 0.479 | 0.853 | 0.234 |
| 5 bp, reverse-split names excluded | -1.814 | 1.536 | 0.515 | [-0.19, 3.32] | 0.540 | 0.941 | 0.407 |

All eight bootstrap intervals include zero.
The 5 bp no-extra-delay result's IID PSR is 0.522, and dropping its five best
days reduces Sharpe from 1.554 to 0.504. The extra-delay paths are unstable:
one day gives -1.759 Sharpe and two days give 0.373. The numeric output is
`results/daytrade_sp500_nasdaq_listed_5y/meta_selector_statistical_evidence.json`.

## Reverse-split-history exclusion sensitivity

The selected daily baskets were also replayed after removing all 889 symbols
in `nasdaq_common_reverse_splits_2021_2026.csv`, while keeping the 126-session
/ −0.5 meta-rule and 5 bp per-side cost fixed. Removed weights stayed in cash;
they were not redistributed to other stocks. The fixed rule scored 1.536
test Sharpe and 57.20% return, with −17.37% max drawdown and a five-session
bootstrap interval of [−0.34, 3.31]. Its validation Sharpe was −1.814 with
−30.20% return. The top five positive test sessions contributed 39.49
percentage points; dropping those sessions reduced Sharpe to 0.407.

Reselecting the full 20-setting grid on that same 5 bp validation period chose
the 126-session / 1.5 threshold, which stayed in cash throughout validation.
It scored 0.745 test Sharpe, with a [−1.12, 2.44] bootstrap interval; dropping
its top five positive sessions reduced Sharpe to −0.361. The validation
selection and concentration therefore do not support a stable 1.5 result.

This is only a post-hoc sensitivity. The exclusion file uses split history
from the full 2021–2026 interval, so applying that list to earlier dates uses
future information. It does not repair vendor-adjusted OHLC, reconstruct
point-in-time membership, or model live intraday fills. The comparison is
useful for diagnosing concentration and split sensitivity, not as an
independent estimate of strategy performance.

The one-year test interval is 2025-12-26 through 2026-12-24 and overlaps dates
already examined in the project. The candidate family was also part of prior
exploratory work. This is a reproducible, previously inspected result, not a
fresh independent holdout or evidence of stable performance. The simulated
fills use daily vendor-adjusted OHLC, not exchange-grade intraday execution.

## Reproduction

Reproduce validation selection and then evaluate its selected setting on test:

```bash
stockfish-daytrade-meta-selector \
  --candidates-json results/daytrade_sp500_nasdaq_listed_5y/meta_policy_candidates.json \
  --output results/daytrade_sp500_nasdaq_listed_5y/meta_selector_reproduction.json \
  --windows=20,42,63,126 --thresholds=-0.5,0,0.5,1,1.5 --evaluate-test
```

Reprice saved positions at 5 bp per side with one additional daily session of
signal latency, keeping the validation-selected 126 / −0.5 meta-rule fixed:

```bash
stockfish-daytrade-meta-selector \
  --candidates-json results/daytrade_sp500_nasdaq_listed_5y/meta_policy_candidates.json \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --fee-bps=5 --lag-sessions=1 --windows=126 --thresholds=-0.5 \
  --output results/daytrade_sp500_nasdaq_listed_5y/meta_selector_fee5_lag1.json \
  --evaluate-test
```

The JSON output records the validation grid, selected parameters, fee and
latency settings, missing-price count, bootstrap interval, rolling Sharpe,
and concentration diagnostics. A matching daily CSV contains the selected
candidate, return, turnover, trailing score, and positions for each session.
The full validation-reselected 5 bp grids, including delayed fills, are
`meta_selector_fee5_grid.json` and `meta_selector_fee5_lag1_grid.json` in the
same results directory.

Replay the fixed 126 / −0.5 rule with reverse-split-history symbols excluded:

```bash
stockfish-daytrade-meta-selector \
  --candidates-json results/daytrade_sp500_nasdaq_listed_5y/meta_policy_candidates.json \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --exclude-symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --fee-bps=5 --windows=126 --thresholds=-0.5 \
  --output results/daytrade_sp500_nasdaq_listed_5y/meta_selector_fee5_exclude_reverse_split.json \
  --evaluate-test
```

The full-grid exclusion replay is in
`meta_selector_fee5_exclude_reverse_split_grid.json`.
