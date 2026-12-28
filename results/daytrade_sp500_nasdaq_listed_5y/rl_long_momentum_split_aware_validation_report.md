# Split-aware long-only momentum RL validation screen

> Status: rejected at validation. Neither seed was evaluated on the repeatedly inspected frozen test block.

## Protocol

This paired validation-only run used the same Yahoo auto-adjusted daily OHLCV panel, current S&P 500 plus NASDAQ common-stock roster, dated reverse-split eligibility correction, and 40%/20% chronological train/validation split as the short-side split-aware experiments. The policy used a long-only manager, eight positions, 50% gross exposure, a $20 price floor, $100 million trailing 20-session dollar ADV floor, 5 bp turnover cost, momentum-prior scale 0.25, and no learned security identity embeddings. Checkpoints were ranked on the 251-session validation block ending 2024-12-24; the later test block was not evaluated.

## Validation results

| Seed | Selected validation Sharpe | Total return | Max drawdown | HAC-20 Sharpe | 5-session bootstrap 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive terminal) | 63-session rolling Sharpe median |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | -1.070 | -14.23% | -19.94% | -1.516 | [-2.944, 0.590] | 0.12% | 8.54% | -0.999 |
| 121 | -0.646 | -15.31% | -26.49% | -0.983 | [-2.663, 0.829] | 0.26% | 14.98% | -1.478 |

Both policies lost money on the selected validation stream. None of the 189 rolling 63-session windows in either seed reached Sharpe 1.5. The block-bootstrap results are conditional on this one reused validation interval and do not correct for the repeated strategy search, so they are descriptive uncertainty estimates rather than evidence of future profitability.

Each seed directory preserves its run configuration, checkpoint scores, selected validation return stream, decisions, and statistical evidence. Model weights and replay buffers were not retained after rejection. The matched long-only momentum variant also fails and does not warrant a frozen-test replay.
