# Five-seed long-only RL validation result — 2026-12-31

## Decision

The predeclared five-seed validation screen failed. Do not promote this policy
configuration to paper strategy orders. No test block was opened and no
strategy order was sent.

## Frozen setup

The run used the 2021-12-27 through 2026-12-30 adjusted daily panel and the
current 3,757-name common-stock roster, long-only positions, 75% gross exposure,
top eight names, 10 bp turnover cost, one additional session of signal delay,
a $10 price floor, and $50M trailing dollar ADV floor. Dated reverse-split
ratios informed historical price eligibility. Five seeds (7, 19, 31, 43, 59)
were each trained for 20 epochs and selected only by validation. Their
validation year is 2024-12-26 through 2025-12-29.

The project gate required every seed to show positive validation return,
Sharpe at least 1.5, and maximum drawdown no worse than 25%. The 10 bp
one-way cost is a flat proxy for the related quote audit's 20 bp median long
round-trip spread. It does not replay each order against historical NBBO or
model market impact, queue position, or partial fills.

## Results

| Seed | Selected Sharpe | Return | Max drawdown | HAC Sharpe, 20 lags | IID PSR for Sharpe ≥ 1.5 | 5-session bootstrap Sharpe 95% CI | Bootstrap P(positive terminal return) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | -1.405 | -21.75% | -24.34% | -1.919 | 0.0037 | [-3.554, 0.224] | 0.0342 |
| 19 | -1.007 | -16.56% | -18.27% | -1.387 | 0.0072 | [-2.923, 0.518] | 0.0812 |
| 31 | -0.972 | -21.62% | -29.43% | -1.339 | 0.0089 | [-3.022, 0.379] | 0.0536 |
| 43 | -1.229 | -16.41% | -18.37% | -1.829 | 0.0065 | [-3.147, 0.250] | 0.0426 |
| 59 | -1.958 | -28.44% | -32.26% | -2.043 | 0.0014 | [-4.322, -0.108] | 0.0164 |

All five returns were negative and all five Sharpes were below zero. Seed 59's
5-session bootstrap interval was fully below zero. Each seed's probability of
Sharpe at least 1.5 was below 1%, and every bootstrap probability of positive
terminal return was below 9%. Bootstrap and PSR numbers are conditional on one
development history and do not remove multiple-selection or regime risk.

## Reproduction and artifacts

Run details and the resource policy are recorded in `protocol.md`. Compact
validation metrics, selected daily returns, checkpoint scores, and action
summaries are stored in each `batch1_seq64_replay8_mem40/seed*/` directory;
scheduler output is in `logs_batch1_seq64_replay8_mem40/`. After the failed
screen, the ignored policy/checkpoint directories (933 MB) and all completed
replay FIFOs were removed to release disk space. The metrics retain the
selected-checkpoint hashes and validation evidence.
