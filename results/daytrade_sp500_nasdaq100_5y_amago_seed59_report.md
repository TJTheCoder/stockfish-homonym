# Five-year S&P 500 and Nasdaq 100 AMAGO day-trading result

## Data and run

This experiment used the repository's daily OHLCV panel for the current S&P
500 and Nasdaq 100 roster: 518 equities plus SPY, 638,334 rows, and 1,255
sessions from 2021-12-27 through 2026-12-24. The panel is auto-adjusted Yahoo
Finance data with SHA-256
`1528202da89d5fde8d3482a076bdccb589996002a41425253d951f5e605d571c`. The
roster is current membership applied to historical data, and the feed is not
exchange-grade.

The chronological boundaries were training through 2024-12-24, validation
through 2025-12-26, and test from 2025-12-26 through 2026-12-24 (251 test
sessions). The AMAGO run used seed 59, 30 epochs, a 0.05 selection-persistence
prior, 5 bp all-in turnover cost, and a FIFO replay cap of three trajectories.
It completed 232 optimizer updates; epoch 0 was skipped while replay filled.
Validation selected checkpoint epoch 24. Daily bars simulate one session
open-to-close trade, with no overnight equity.

## Validation selection

With prior 0.05 fixed, a validation-only top-k sweep compared 1, 2, 4, 8, and
16 names. Top-4 had the highest validation Sharpe, −0.071. Holding top-4
fixed, a second validation-only sweep compared persistence priors 0, 0.005,
0.01, 0.025, and 0.05. Prior 0.025 scored −0.066 Sharpe, marginally above
0.05 at −0.071, so 0.025 was selected. Every validation candidate had
negative Sharpe and negative total return. Both grids are recorded in
[`daytrade_sp500_nasdaq100_5y_amago_seed59_validation_grids.json`](daytrade_sp500_nasdaq100_5y_amago_seed59_validation_grids.json).

## Held-out result

At 5 bp, the top-4 / 0.025-prior replay scored **−1.32 Sharpe**, **−16.95%
total return**, −17.02% CAGR, 13.44% annualized volatility, −22.61% maximum
drawdown, and 378 annualized turnover. The five-session block-bootstrap
interval was [−3.51, 0.75]. None of 189 rolling 63-session windows reached
1.5. The policy used one identical four-name basket throughout all 251 test
sessions. There were no unfilled flatten orders.

At 10 bp the test Sharpe was −2.73 and return −31.22%; at 25 bp it was −6.96
and −60.96%. The dates overlap the project's earlier five-year experiments,
so this is not a fresh independent holdout. It does not meet the 1.5 Sharpe
target, including under the selected validation settings.

## Training-seed replication

Seeds 60 and 61 used the same five-year data, 0.05 training prior, top-eight
training action, 5 bp cost, replay cap, and 30-epoch schedule as seed 59. Each
completed 232 optimizer updates. The seed-59 validation-selected top-four /
0.025-prior template was then applied unchanged to each saved checkpoint:

| Seed | Top-8 test Sharpe | Fixed top-4 test Sharpe | Total return | 95% block-bootstrap interval |
|---:|---:|---:|---:|---:|
| 59 | −1.63 | −1.32 | −16.95% | [−3.51, 0.75] |
| 60 | −1.85 | −1.57 | −15.24% | [−3.48, 0.29] |
| 61 | −0.99 | −0.58 | −8.70% | [−2.60, 1.20] |

None of these three seeds reached 1.5 Sharpe with the fixed template. Each
selected one unchanged four-name basket throughout the same test year. These
seeds measure optimizer variability on one previously examined market window,
not performance across three independent market periods. The per-seed metrics
and returns are summarized in
[`daytrade_sp500_nasdaq100_5y_amago_seed_summary.json`](daytrade_sp500_nasdaq100_5y_amago_seed_summary.json).

## Artifacts

- [`daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005/metrics.json`](daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005/metrics.json)
  — top-eight training run and test metrics.
- [`daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005/policy.pt`](daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005/policy.pt)
  — validation-selected checkpoint.
- [`daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005_top4_prior0025/metrics.json`](daytrade_sp500_nasdaq100_5y_amago_seed59_persistence005_top4_prior0025/metrics.json)
  — selected top-four / 0.025-prior test replay.
- Its daily returns, manager decisions, and intraday action log are in the same
  `..._top4_prior0025/` folder.
- Seeds 60 and 61, including their fixed-template top-four replays, are under
  `daytrade_sp500_nasdaq100_5y_amago_seed60_persistence005*` and
  `daytrade_sp500_nasdaq100_5y_amago_seed61_persistence005*`.
- [`daytrade_sp500_nasdaq100_5y_amago_seed_summary.json`](daytrade_sp500_nasdaq100_5y_amago_seed_summary.json)
  — same-window cross-seed summary.
