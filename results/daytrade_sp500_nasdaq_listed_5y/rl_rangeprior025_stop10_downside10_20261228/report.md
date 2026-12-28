# Range-prior short RL retraining and latency screen

> Status: rejected. The paired validation estimates were near the target, but both frozen policies lost about 23% on the later block and one extra session of delay cut validation Sharpe below 0.45.

## Protocol

Seeds 217 and 218 used the five-year Yahoo daily OHLCV panel for the current NASDAQ-listed common-stock roster, with a $20 minimum price, $100 million trailing 20-session dollar ADV floor, and SPY as the benchmark. The policy was short-only, selected up to four names at 75% gross exposure, paid 5 bp per side and 5% annual borrow, used a 10% Rule 201 trigger and open-gap OHLC proxy, and trained with downside-risk aversion 10 and a 10% stop with 100 bp adverse stop slippage. The validation split used 40% training, 20% checkpoint selection, and a final 40% test replay; the two selected weights were epoch 12 for seed 217 and epoch 0 for seed 218. GPU training used the cooperative scheduler with an 80% per-GPU utilization ceiling and 50% resume threshold.

This panel has daily bars. Each simulated position enters at the next session open and exits at that session's close, with the stop estimated from daily high/low data; it is not a minute-bar day-trading replay. The Yahoo panel uses the current roster through history and is not a consolidated quote feed. The daily Rule 201 and stop inputs are OHLC proxies: Rule 201 is determined from eligible last-sale trades during regular market hours, and a stop order's eventual market fill can differ substantially from its trigger price in fast markets ([SEC Rule 201 FAQ](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7), [Investor.gov stop-order bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-15)).

## Validation and one-session latency

| Seed | Selected epoch | No-extra-lag Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) | One-extra-session Sharpe | One-extra-session return |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 217 | 12 | 1.355 | 42.01% | -15.84% | 1.483 | [-0.603, 3.404] | 46.5% | 0.439 | 8.08% |
| 218 | 0 | 1.314 | 40.29% | -15.84% | 1.442 | [-0.575, 3.429] | 45.5% | 0.386 | 6.70% |

The no-delay point estimates came from the same 251-session validation period ending December 2024. For the one-extra-session replay, Sharpe probabilities at or above 1.5 fell to 14.2% and 13.6%; both lagged return streams had 251 sessions and max drawdown near -17%. The uncertainty intervals and bootstrap probabilities are conditional on these selected policies and do not correct for the repository-wide strategy search.

## Later test replay

Both selected checkpoints were then run without additional latency on the 502-session block from December 2024 through December 2026. This is the fixed test output for this experiment; the dates have also appeared in earlier project experiments, so it is not a fresh project-wide holdout.

| Seed | Sharpe | Return | CAGR | Annualized volatility | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive return) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 217 | -0.211 | -22.74% | -12.15% | 34.03% | -47.05% | -0.219 | [-1.553, 1.060] | 0.50% | 29.7% |
| 218 | -0.213 | -22.70% | -12.12% | 33.88% | -44.82% | -0.223 | [-1.498, 1.065] | 0.56% | 28.6% |

The two test return streams were highly correlated (0.983). Validation returns above 40% did not carry into the later period; both test streams had roughly 49% positive sessions and repeated -4.21% stop-loss days. Moving-block bootstrap intervals are wide and span zero, while the probability of meeting the Sharpe target is below 1% for both seeds.

## Fixed-checkpoint SPY trend-gate screen

As a predeclared regime-control screen, the same two saved checkpoints were replayed with new shorts eligible only when the SPY close was below its causal 50-session simple moving average. No weights were updated and no test dates were read. The gate left the policies in cash on 222 of 251 validation sessions; Sharpe fell to -2.062 and -1.828, and returns were -18.74% and -16.97%. Five-session bootstrap probability of Sharpe at least 1.5 was 0% and 0.02%. This gate is rejected for these checkpoints, and the screen does not justify running it as a winning policy. Its exact configs, decisions, actions, return streams, and evidence are archived under [`spy50_gate_screen/`](spy50_gate_screen/).

## Artifacts

Each seed folder preserves the selected policy weights, training config, validation metrics and return/action streams, one-extra-session validation replay, later test metrics and return/action streams, and 5,000-replicate statistical evidence. `manifest.json` records per-file hashes, source paths, checkpoint selections, and the source data hash. `paired_test_comparison.json` records the return-stream correlation and maximum daily difference.

The exact stop prices are not guaranteed live fills, and this result does not establish a repeatable 1.5 Sharpe strategy. The next iteration shifts the training and validation dates forward so the policy can learn from more recent history; tuning another threshold on this already examined test block would add selection bias.
