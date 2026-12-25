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
