# No-identity RL validation screen

## Protocol

Five predeclared seeds (7, 19, 31, 43, 59) trained on the first 60% of the
calendar-corrected 15-minute Alpaca SIP pilot and selected checkpoints on the
next 20% (252 validation sessions in 2025). The final 20% test block was not
loaded. Policies were long-only, top-four, 0.75 gross exposure, 10 bp per side,
and one extra 15-minute signal-delay step; learned ticker-identity embeddings
were disabled. The pilot contained 14 stocks plus SPY, with a $10 minimum price
and no dollar-ADV filter.

## Results

| Seed | Validation Sharpe | Return | Max drawdown | Annualized turnover | Mean names selected | No-trade decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | -13.54 | -95.46% | -95.46% | 3,048 | 4.00 | 0.0% |
| 19 | -12.74 | -95.63% | -95.63% | 3,017 | 3.92 | 0.0% |
| 31 | -18.35 | -98.23% | -98.23% | 4,086 | 3.84 | 0.0% |
| 43 | -18.77 | -96.90% | -96.90% | 3,464 | 4.00 | 0.0% |
| 59 | -12.70 | -94.57% | -94.57% | 2,978 | 4.00 | 0.0% |

Mean Sharpe was **-15.22**, mean return **-96.16%**, and mean annualized
turnover **3,318.5×**. Every seed's five-session block-bootstrap 95% Sharpe
interval was below zero; none of the 5,000 bootstrap samples per seed reached
Sharpe 1.5 or positive terminal return. The policies remained fully invested
for every manager decision, so removing ticker identity did not address the
cash-gating or churn failure.

This screen fails validation and does not authorize strategy paper orders.
Per-seed configurations, daily returns, selected baskets, checkpoint scores,
and statistical evidence are saved in the seed subdirectories.
