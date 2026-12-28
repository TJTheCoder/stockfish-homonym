# Long-only RL validation screen

The long-only daily policy failed the matched 2024 validation screen at 25 bp per side. Seed 96's selected checkpoint scored **-4.977 Sharpe**, **-57.7% return**, and **-58.9% maximum drawdown**; seed 97 scored **-6.433 Sharpe**, **-71.9% return**, and **-72.5% drawdown**. The mean validation Sharpe was **-5.705**. The candidate was rejected without test replay.

| Seed | Selected checkpoint | Validation Sharpe | Return | Max drawdown |
|---:|---:|---:|---:|---:|
| 96 | epoch 12 | -4.977 | -57.7% | -58.9% |
| 97 | epoch 8 | -6.433 | -71.9% | -72.5% |

## Cost sensitivity

The same checkpoints, chosen at 25 bp per side, were replayed without retraining at 5 bp and 0 bp per side. Lower costs improved the result, but neither seed became positive at 5 bp; both also remained negative before any transaction costs.

| Cost per side | Mean Sharpe | Mean return | Mean max drawdown |
|---:|---:|---:|---:|
| 25 bp | -5.705 | -64.8% | -65.7% |
| 5 bp | -1.595 | -24.6% | -33.1% |
| 0 bp | -0.597 | -10.7% | -24.7% |

The run used the matched 3,756-stock universe, the same 40% train and 20% validation split, four positions, 75% gross exposure, a $5 price floor, and $10 million trailing 20-session ADV. Each seed trained for 20 epochs at 25 bp per side; checkpoint selection used realized validation Sharpe. The 5 bp and 0 bp replays kept those checkpoints fixed. These runs used the older forced-top-k inference rule and fixed exposure. A later diagnostic found that this projection disagreed with the actor's Bernoulli probabilities; the forced-top-k cost screens remain evidence about those exact runs, and the [selection-gate diagnostic](rl_selection_gate_diagnostic_20261227.md) records the mismatch and the new validation protocol. Individual checkpoint scores, cost scenarios, and data hashes are in the [machine-readable results](long_only_rl_validation_20261227.json).

This is a validation-only rejection. Daily auto-adjusted vendor bars do not provide executable quotes, spreads, or intraday order paths, and the current roster has survivorship and membership bias. The later test block was left unevaluated for this candidate and has already been inspected repeatedly in prior project work.
