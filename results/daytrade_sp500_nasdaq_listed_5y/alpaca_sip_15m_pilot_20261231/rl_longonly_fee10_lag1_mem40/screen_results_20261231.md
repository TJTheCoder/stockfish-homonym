# Calendar-corrected 15-minute RL screen

## Decision

**Fail.** All five validation seeds lost money and had Sharpe below zero. The predeclared gate (positive return, Sharpe ≥ 1.5, and maximum drawdown no worse than 25%) failed for every seed. The validation-only process did not load or evaluate the later test block, and no strategy orders were sent.

## Protocol

Actual Alpaca SIP split-adjusted 15-minute OHLCV, cut to the official 1,258-session calendar. The sample covers 2021-12-27 through 2026-12-30 and 14 pilot names plus SPY. Long-only, 75% gross exposure, top four names, 10 bp per-side turnover cost, one additional 15-minute signal delay, 20 training epochs, five seeds. The order simulator uses next-bar-open fills; SIP bars are not NBBO or confirmed fills.

Input SHA-256: `ec1ad110b8f032f8c6ad19f062d3eb5179705ea729c4b5aabaf37246ad9970a1`.

## Results

| Seed | Validation Sharpe | Return | Max drawdown | HAC-20 Sharpe | IID PSR P(SR ≥ 1.5) | 5-day bootstrap Sharpe CI | Bootstrap P(positive terminal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | -2.242 | -33.74% | -34.86% | -2.480 | 0.000403 | [-4.565, -0.505] | 0.0022 |
| 19 | -3.832 | -53.22% | -53.22% | -4.227 | 8.35e-06 | [-6.112, -2.027] | 0 |
| 31 | -6.744 | -78.81% | -78.81% | -10.226 | 5.23e-08 | [-9.716, -4.465] | 0 |
| 43 | -6.527 | -72.99% | -72.99% | -6.404 | 1.57e-09 | [-9.342, -4.149] | 0 |
| 59 | -3.730 | -54.35% | -54.99% | -4.806 | 4.44e-06 | [-6.025, -2.023] | 0 |

Mean Sharpe: -4.615; mean return: -58.62%; positive seeds: 0/5.

The selected baskets were nearly static in most seeds; all seeds held three or four names at every manager decision and none chose cash. This is consistent with ticker memorization and weak cross-time generalization. The next validation-only experiment removes ticker identity embeddings; its configuration is `jobs_rl15m_fee10_lag1_noid.json`. The tested test period remains untouched.

Moving-block confidence intervals describe resampling of each one-year validation history; IID PSR ignores serial dependence and does not adjust for the strategy search. Neither statistic establishes future profitability.
