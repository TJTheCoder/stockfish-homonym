# Split-aware RL liquidity screen: strict price/ADV replay

> Status: rejected. This paired retraining and replay did not meet the 1.5 Sharpe target, and the seed disagreement, drawdowns, cost sensitivity, and stale-signal losses make the candidate unsuitable for a real-money claim.

## Protocol

The daily panel is Yahoo Finance auto-adjusted OHLCV from 2021-12-27 through 2026-12-24, filtered to the current S&P 500 plus NASDAQ common-stock roster. It contains 3,756 names with bars plus SPY. The historical split is chronological 40% training, 20% validation, and 40% test: train through 2023-12-26, validation through 2024-12-24, and frozen test from 2024-12-24 through 2026-12-24 (502 sessions). The test interval has already been inspected by earlier project research and is not a fresh holdout.

Seeds 106 and 107 use the same RL manager, four short positions at 75% gross exposure, 5% annual borrow, a 5 bp turnover cost, and daily-OHLC Rule 201 trigger and opening-gap proxies at 10%. Eligibility requires an as-traded price proxy of at least $20 and split-invariant trailing 20-session dollar ADV of at least $100 million. The price screen applies the dated reverse-split CSV, which has 1,646 rows; it omits forward splits and dividend adjustments, so this is a partial proxy rather than exact historical tape. The policy selects checkpoints on validation only.

## Validation checkpoint selection

| Seed | Selected validation Sharpe | Validation return | Validation max drawdown |
|---:|---:|---:|---:|
| 106 | 0.397 | +6.92% | -30.05% |
| 107 | 0.272 | +1.29% | -32.71% |

Both validation scores missed the target and each had a drawdown near 30%. Selection is recorded in the per-seed validation scores and selected policy checkpoint.

## Frozen test and one-session stale-signal replay

| Seed | Replay | Sharpe | Total return | Max drawdown | HAC-20 Sharpe | 5-session bootstrap 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive terminal) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 106 | No added lag | -0.056 | -25.60% | -60.05% | -0.057 | [-1.335, 1.343] | 1.4% | 34.3% |
| 106 | One added session | -0.524 | -43.13% | -46.13% | -0.566 | [-1.823, 0.826] | 0.1% | 15.7% |
| 107 | No added lag | 0.623 | +38.99% | -47.64% | 0.604 | [-0.640, 1.943] | 10.1% | 76.4% |
| 107 | One added session | -0.593 | -35.73% | -37.02% | -0.721 | [-1.841, 0.712] | 0.1% | 12.3% |

## Transaction-cost sensitivity

| Seed | Replay | 5 bp Sharpe / return | 10 bp Sharpe / return | 25 bp Sharpe / return |
|---:|:---|---:|---:|---:|
| 106 | No added lag | -0.056 / -25.6% | -0.304 / -41.6% | -1.118 / -73.8% |
| 106 | One added session | -0.524 / -43.1% | -0.787 / -53.7% | -1.587 / -75.2% |
| 107 | No added lag | 0.623 / +39.0% | 0.384 / +15.8% | -0.315 / -32.3% |
| 107 | One added session | -0.593 / -35.7% | -0.831 / -44.2% | -1.479 / -62.2% |

At 5 bp with no added lag, seed 106 lost 25.6% (Sharpe -0.056, drawdown -60.1%) while seed 107 gained 39.0% (Sharpe 0.623, drawdown -47.6%). Both lost money at 25 bp. One stale session made both seeds lose 35.7% to 43.1%, with Sharpes from -0.524 to -0.593 at 5 bp. These results fail the target by a wide margin and show material seed and execution sensitivity.

## Artifacts

- Per-seed folders `rl_split_aware_price20_adv100_seed106/` and `rl_split_aware_price20_adv100_seed107/` contain the selected policy, training config, validation trace, zero-lag test, one-session-lag test, exact fee grids, daily returns, decisions, and dependence-aware statistical evidence.
- The records preserve the Yahoo daily-bar data hash and reverse-split action hash. The split correction affects price eligibility only; it does not make the OHLC execution path exchange-grade.
- Reproducing train and validation uses the saved `run_config.json` and the original bar, roster, and action inputs. Replays use the archived `selected_policy.pt` and the matching `frozen_test_*` run config.

No candidate in this pair is accepted for trading. The current block is reused, the action history is incomplete, daily OHLC cannot establish NBBO or auction fills, and the modeled constant borrow rate does not establish locates or recall risk.
