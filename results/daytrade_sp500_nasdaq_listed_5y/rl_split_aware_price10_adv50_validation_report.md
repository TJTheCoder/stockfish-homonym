# Split-aware RL $10 / $50M validation screen

> Status: rejected at validation. Both seeds are negative, and neither checkpoint was evaluated on the repeatedly inspected frozen test block.

## Protocol

This is a paired validation-only retraining on the same 2021-12-27 through 2026-12-24 Yahoo auto-adjusted daily OHLCV panel and current S&P 500 plus NASDAQ common-stock roster as the strict-screen experiment. The dated reverse-split factors are applied to price eligibility; dollar ADV remains close times adjusted volume. The price floor is $10 and trailing 20-session dollar ADV floor is $50 million. Both runs use the same four-position short RL manager, 75% gross exposure, 5 bp cost, 5% borrow, Rule 201 OHLC trigger/gap proxies, range prior scale 1, 20 training epochs, and 40%/20% chronological train/validation split.

## Validation results

| Seed | Selected validation Sharpe | Total return | Max drawdown | HAC-20 Sharpe | 5-session bootstrap 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive terminal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 108 | -0.253 | -27.74% | -44.87% | -0.287 | [-1.688, 2.345] | 10.2% | 40.7% |
| 109 | -0.428 | -31.98% | -49.00% | -0.435 | [-1.961, 2.169] | 8.4% | 33.2% |

Both selected validation policies are below zero Sharpe and have drawdowns near 45% to 49%. The five-session bootstrap probability of reaching Sharpe 1.5 is only 10.2% and 8.4%, conditional on the validation interval and repeated strategy search. The frozen test was not replayed, which avoids using that already reused block to rescue a validation-rejected candidate.

Each seed archive preserves the run configuration, validation checkpoint scores, selected validation return stream, decisions, and bootstrap evidence. The selected weight files were removed with the temporary replay buffers because both candidates failed before test evaluation. This screen also fails; the split correction did not recover the earlier range-prior result.
