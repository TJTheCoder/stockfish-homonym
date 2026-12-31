# Session-level and every-bar factor stress on Alpaca SIP bars

## Protocol

The screen uses 14 current common stocks plus SPY, with Alpaca SIP one-minute
bars locally resampled to 15 minutes. It uses chronological 60/20/20 splits:
754 training, 252 validation, and 252 test sessions. Validation selected a
factor and direction separately for every-bar and session-open rebalancing at
10 bp per side; the frozen validation winners were then evaluated on the final
year with 0, 1, 2, or 4 extra stale 15-minute bars and 5, 10, 25, or 50 bp per
side. The portfolio is long-only, holds at most four names, and has a 0.75
maximum gross exposure, below the user's 1x limit.

This test interval is a useful pilot diagnostic, but it is not a globally
untouched holdout: related dates and strategy families have appeared in earlier
research. The universe is a current roster applied historically, so survivorship
and delisting bias remain. OHLCV bars do not establish quote-level executable
fills, and the cost values are stress assumptions rather than measured spreads
or impact.

## Results

Validation selected the lowest-ranked 78-bar volatility-adjusted momentum for
every-bar trading (Sharpe -5.68, return -57.38%) and highest-ranked range
reversal for session-open trading (Sharpe -2.14, return -17.61%). Neither mode
had a positive validation Sharpe.

| Mode | Extra stale bars | Cost per side | Test Sharpe | Test return | Max drawdown | Annual turnover | 5-session bootstrap Sharpe 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Every bar | 1 | 5 bp | -2.06 | -25.39% | -29.82% | 731x | [-3.90, -0.29] |
| Every bar | 1 | 10 bp | -4.66 | -48.25% | -49.44% | 731x | [-6.47, -3.01] |
| Session open | 1 | 5 bp | -1.18 | -9.63% | -12.13% | 202x | [-2.89, 0.73] |
| Session open | 1 | 10 bp | -2.39 | -18.33% | -19.51% | 202x | [-4.01, -0.68] |
| Session open | 1 | 25 bp | -5.74 | -39.72% | -40.00% | 202x | [-7.18, -4.36] |
| Session open | 1 | 50 bp | -9.95 | -63.67% | -63.70% | 202x | [-11.51, -8.64] |

Every tested combination from 5 to 50 bp and 0 to 4 extra bars was negative.
The less frequent session-open mode cut turnover substantially, but it still
lost money at every tested cost. This does not supply a candidate for paper
strategy orders.

## Artifacts

`session_level_factor_stress_fee10.json` records the full validation grid,
test scenarios, bootstrap intervals, rolling Sharpe, concentration and
participation diagnostics. `session_level_factor_stress_fee10_validation_grid.csv`
and `session_level_factor_stress_fee10_test_daily.csv` contain the compact
tables, while the per-scenario `*_fills.csv.gz` files retain each simulated
fill for audit in compressed form.

