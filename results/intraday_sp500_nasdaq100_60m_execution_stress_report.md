# Intraday execution stress replay

## Question and data

This CPU replay checks whether a validation-selected hourly cross-sectional rule survives stale signals and higher trading costs. It uses the cached Yahoo Finance/yfinance 60-minute OHLCV panel (`data/intraday_sp500_nasdaq100_60m_2y.csv`), with 518 current S&P 500/Nasdaq-100 names plus SPY. The panel hash is `349603a9f4329a96b72aa1c587fe5e41740cabe79b9d0bedbd913d0c5927d993`; its timestamps run from 2024-12-24 through 2026-12-24 in America/New_York time.

Sessions are split chronologically 60/20/20: 301 training, 100 validation, and 101 test sessions. The final test is 2026-08-04 through 2026-12-24. Channel normalization is fitted on training bars only. For each rebalance mode, validation chooses one factor and ranking direction at 5 bp per side; that choice stays fixed in every test scenario. The modes are (a) rebalance at each next hourly open and (b) select at the first available session open, hold through the session, and liquidate at the last available bar's open. Every mode is flat overnight. A delay of 0 means the most recent completed hourly bar; delays 1, 2, and 4 use signals that many additional completed bars older, while still filling at the next available open.

Cost is charged on each dollar bought or sold at 1, 5, 10, 25, or 50 bp per side. These are all-in stress assumptions for commission, half-spread, and slippage; they are not reconstructed from historical quotes. The simulation uses bar opens as fills and does not model queue position, intrabar execution, partial fills, halts, or quote-level spread. Reported participation compares each order's notional with trailing 20-hour dollar volume, a capacity diagnostic rather than a calibrated market-impact model.

## Held-out results

Validation selected `vol_adjusted_78bar` with highest-score ranking for `every_bar` (validation Sharpe 1.23), and `vol_adjusted_12bar` with highest-score ranking for `session_open` (1.68). The table gives test Sharpe, total return, maximum drawdown, 95% circular five-session block-bootstrap Sharpe interval, and percent of 39 rolling 63-session windows with Sharpe at least 1.5.

| Mode | Extra stale bars | Cost / side | Sharpe | Total return | Max drawdown | Bootstrap 95% interval | Rolling windows >= 1.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| every_bar | 0 | 1 bp | 2.420 | 11.97% | -4.26% | [-0.60, 5.09] | 94.9% |
| every_bar | 0 | 5 bp | 1.344 | 6.32% | -4.97% | [-1.80, 4.01] | 2.6% |
| every_bar | 0 | 10 bp | -0.012 | -0.34% | -5.85% | [-3.25, 2.80] | 0.0% |
| every_bar | 0 | 25 bp | -3.869 | -17.92% | -18.79% | [-7.02, -0.95] | 0.0% |
| every_bar | 0 | 50 bp | -8.553 | -40.61% | -40.61% | [-11.64, -5.75] | 0.0% |
| every_bar | 1 | 5 bp | 0.995 | 4.58% | -5.33% | [-2.36, 3.90] | 0.0% |
| every_bar | 2 | 5 bp | 0.720 | 2.94% | -5.29% | [-2.35, 3.48] | 0.0% |
| every_bar | 4 | 5 bp | -0.098 | -0.63% | -7.33% | [-3.73, 2.91] | 0.0% |
| session_open | 0 | 5 bp | -2.340 | -10.68% | -13.59% | [-5.32, 0.72] | 0.0% |
| session_open | 4 | 5 bp | 1.085 | 4.85% | -7.86% | [-2.33, 4.29] | 23.1% |

At 5 bp, the every-bar run traded about 323 portfolio-equivalents per year. Its five largest positive sessions contributed 10.71 percentage points; removing those sessions leaves -4.36% total return and -1.24 Sharpe. For the 1 bp scenario, the corresponding top-five contribution is 11.28 points and the Sharpe after dropping them is 0.09. Thus the 2.42 headline at 1 bp depends heavily on a small number of sessions and does not persist at 5 bp or with modest signal delay.

For context, the session-flat SPY open-to-last-bar-open reference returned -13.40% at 5 bp per side (Sharpe -3.46) over this particular test interval. This is a poor market window for that benchmark and does not establish the strategy's expected outperformance. Order notional in the every-bar 5 bp scenario was 0.036% of trailing 20-hour dollar volume at the 95th percentile and 0.115% at the maximum; these estimates do not account for real spreads or impact.

## Interpretation and limits

This replay does not demonstrate a robust 1.5+ Sharpe. The result exceeds 1.5 only at the most optimistic 1 bp cost with no extra stale bars; the bootstrap interval is wide, the cost sensitivity is severe, and the 5 bp result falls below target. The final interval is only 101 sessions, the panel is about two years rather than five, current constituents are applied historically (survivorship and delisting bias), Yahoo hourly OHLCV is not quote-level data, and these test dates have already been examined in the broader project. Treat all numbers as exploratory backtest evidence, not a forward performance estimate.

## Reproduction

```bash
stockfish-intraday-execution-stress \
  --bars data/intraday_sp500_nasdaq100_60m_2y.csv \
  --output results/intraday_sp500_nasdaq100_60m_execution_stress.json \
  --latency-bars 0,1,2,4 --cost-bps-per-side 1,5,10,25,50 \
  --rebalance-modes every_bar,session_open
```

Machine-readable scenario metrics, daily returns, validation grid, and per-bar fills are stored beside this report under the same `intraday_sp500_nasdaq100_60m_execution_stress` prefix.
