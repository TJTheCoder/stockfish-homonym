# RL confidence-threshold validation screen

> Status: rejected at validation. No threshold improves both frozen seeds or reaches the Sharpe target; the reused test block was not evaluated.

## Protocol

This inference-only sweep replays the two selected checkpoints from the split-aware short-side price-$20 / $100M-ADV experiment (seeds 106 and 107). It changes only the per-name selection-probability threshold; each checkpoint, price and ADV eligibility screen, 75% gross exposure ceiling, 5 bp modeled cost, 5% borrow, daily-OHLC Rule 201 trigger and gap proxies, range-reversal prior, and 251-session validation interval are fixed. The threshold grid was 0.00 (the archived baseline), 0.05, 0.10, 0.15, 0.25, 0.50, 0.75, and 0.90. No model was retrained, and no test data were evaluated.

## Results

| Seed | Threshold | Sharpe | Return | Max DD | HAC-20 | 5-session Sharpe 95% CI | 5-session P(Sharpe ≥ 1.5) | No-trade sessions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 106 | 0.00 | 0.397 | 6.92% | -30.05% | 0.477 | [-1.24, 3.07] | 22.4% | 0.0% |
| 106 | 0.05 | 0.340 | 4.47% | -32.15% | 0.378 | [-1.12, 3.89] | 32.5% | 44.2% |
| 106 | 0.10 | -0.791 | -28.00% | -32.10% | -0.824 | [-1.75, 2.17] | 7.3% | 76.1% |
| 106 | 0.15 | -1.185 | -36.33% | -37.25% | -1.275 | [-2.34, 0.70] | 0.4% | 86.9% |
| 106 | 0.25 | -0.851 | -28.40% | -32.69% | -0.902 | [-1.72, 1.96] | 7.7% | 93.6% |
| 106 | 0.50 | -0.976 | -31.04% | -32.69% | -1.040 | [-1.87, 1.42] | 2.0% | 94.8% |
| 106 | 0.75 | 0.000 | 0.00% | 0.00% | 0.000 | [0.00, 0.00] | 0.0% | 100.0% |
| 106 | 0.90 | 0.000 | 0.00% | 0.00% | 0.000 | [0.00, 0.00] | 0.000 | 100.0% |
| 107 | 0.00 | 0.272 | 1.29% | -32.71% | 0.328 | [-1.27, 3.27] | 22.6% | 0.0% |
| 107 | 0.05 | -0.243 | -14.56% | -31.35% | -0.284 | [-1.33, 3.06] | 20.6% | 60.6% |
| 107 | 0.10 | -1.119 | -35.00% | -37.25% | -1.196 | [-2.16, 1.02] | 1.1% | 85.7% |
| 107 | 0.15 | -0.888 | -29.25% | -33.49% | -0.944 | [-1.75, 1.72] | 4.8% | 93.2% |
| 107 | 0.25 | -0.954 | -30.56% | -32.69% | -1.015 | [-1.79, 1.72] | 3.9% | 94.0% |
| 107 | 0.50 | 0.000 | 0.00% | 0.00% | 0.000 | [0.00, 0.00] | 0.0% | 100.0% |
| 107 | 0.75 | 0.000 | 0.00% | 0.00% | 0.000 | [0.00, 0.00] | 0.0% | 100.0% |
| 107 | 0.90 | 0.000 | 0.00% | 0.00% | 0.000 | [0.00, 0.00] | 0.0% | 100.0% |

The zero-threshold checkpoint remains the best result for each seed by Sharpe and terminal return. At 0.05, seed 106 keeps a positive return but loses Sharpe and has a larger drawdown; seed 107 loses 14.56%. Thresholds from 0.10 through 0.50 produce larger losses, while thresholds 0.75 and 0.90 leave both policies entirely in cash. No setting provides consistent improvement across seeds, and none approaches Sharpe 1.5.

The 5-session bootstrap probabilities are conditional on the same validation sample and checkpoint selection, and the threshold grid adds another layer of selection. These values are descriptive and do not establish future performance. The 14 threshold replays preserve configs, checkpoint scores, selected daily return streams, decisions, and statistical evidence in [`rl_confidence_gate_price20_adv100_validation/`](rl_confidence_gate_price20_adv100_validation/).
