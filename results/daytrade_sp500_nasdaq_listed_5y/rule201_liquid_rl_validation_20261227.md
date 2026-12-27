# Higher-liquidity RL validation batch — 2026-12-27

## Decision

I screened a short-only RL configuration with a $10 minimum price, $50 million trailing 20-session dollar-ADV floor, eight positions, and 50% gross exposure. All three validation-selected checkpoints were severely negative: Sharpe **-2.951, -2.516, and -2.601**, terminal returns **-43.9%, -40.6%, and -40.8%**, and maximum drawdowns **-48.6%, -45.4%, and -45.8%**. The mean validation Sharpe was **-2.690**. I rejected this configuration before evaluating the test interval.

| Seed | Selected checkpoint | Validation Sharpe | Validation return | Validation max drawdown |
|---:|---|---:|---:|---:|
| 93 | `policy_epoch_6.pt` | -2.951 | -43.9% | -48.6% |
| 94 | `policy.pt` | -2.516 | -40.6% | -45.4% |
| 95 | `policy.pt` | -2.601 | -40.8% | -45.8% |

## Protocol

The runs used the 10% daily-low Rule 201 trigger proxy, 25 bp per-side turnover cost, 5% annual borrow, and the same chronological 40%/20%/40% partition as the prior RL batch. The model was trained for 30 epochs; checkpoint selection used only the validation segment (2023-12-26 through 2024-12-24). Bars are the shared 3,943,628-row daily panel with SHA-256 `65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

No test metrics are reported because every seed failed the validation screen. Checkpoints and full logs remain under `/tmp/stockfish-liquid-rule201-seed93` through `95`; only compact evidence is retained in the repository. See [`rule201_liquid_rl_validation_20261227.json`](rule201_liquid_rl_validation_20261227.json) for exact configuration and values.
