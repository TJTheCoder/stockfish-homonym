# Hourly S&P 500 RL identity ablation and fee sensitivity

> Status: rejected as a repeatable net strategy. Removing ticker identity
> embeddings improved the two seeds relative to the identity-enabled hourly
> run, but one of the two seeds still lost at zero modeled cost, and both lost
> at 5 bp per side.

## Protocol

Seeds 203 and 204 repeated the hourly S&P 500 setup from the
[initial hourly report](rl_hourly_validation_report.md) with identity
embeddings disabled. They used the same 2024-12-24–2026-12-24, 504-symbol
panel; 60/20 chronological train/selection split; 100-session validation
interval; 50 epochs; eight positions; 50% gross exposure; and 10 bp per-side
training cost. Both selected epoch 30 by validation Sharpe. The later 100
sessions were left closed.

The selected checkpoint for each seed was then replayed on the exact same
validation bars at 0, 1, 2.5, 5, and 10 bp per side. The policy weights and
selected epoch were held fixed across fees. Replay jobs used the utilization
queue on GPUs 2 and 3, with an 80% utilization ceiling, a 50% resume threshold,
25% PyTorch memory fraction, and an 8 GiB free-VRAM floor. The
[archive index](rl_hourly_noidentity_ablation/archive_index.json) contains the
training outputs, selected policies, every fee replay, and the replay protocol.

## Training results at 10 bp per side

| Seed | Selected epoch | Validation Sharpe | Return | Maximum drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | 5-session bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 203 | 30 | -2.933 | -13.08% | -15.82% | -5.371 | [-5.70, -0.50] | 0.0% |
| 204 | 30 | -5.308 | -28.91% | -29.75% | -11.879 | [-8.21, -2.87] | 0.0% |

At 10 bp, the no-identity batch had a less negative mean Sharpe than the
identity-enabled batch, but each batch used different random seeds, so this is
descriptive rather than a paired causal estimate; neither no-identity run
became profitable. The zero-cost diagnostic shows the seed instability: seed
203 rose to 2.212 Sharpe and +10.90%, while seed 204 stayed negative at -0.421
Sharpe and -3.06%.

## Frozen-checkpoint fee sensitivity

Seed 203:

| Fee per side | Sharpe | Return | Maximum drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | 5-session bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 bp | 2.212 | 10.90% | -3.13% | 4.439 | [-0.40, 4.78] | 67.8% |
| 1 bp | 1.693 | 8.12% | -3.63% | 3.400 | [-0.91, 4.23] | 52.4% |
| 2.5 bp | 0.782 | 3.50% | -4.57% | 1.533 | [-1.93, 3.35] | 26.5% |
| 5 bp | -0.075 | -0.64% | -5.78% | -0.132 | [-2.74, 2.38] | 9.0% |
| 10 bp | -2.933 | -13.08% | -15.82% | -5.371 | [-5.70, -0.50] | 0.0% |

Seed 204:

| Fee per side | Sharpe | Return | Maximum drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | 5-session bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 bp | -0.421 | -3.06% | -7.14% | -0.975 | [-2.93, 1.81] | 4.6% |
| 1 bp | -1.032 | -6.70% | -9.85% | -2.333 | [-3.54, 1.24] | 1.4% |
| 2.5 bp | -1.763 | -10.87% | -13.54% | -3.975 | [-4.33, 0.52] | 0.2% |
| 5 bp | -3.046 | -17.74% | -19.69% | -6.924 | [-5.72, -0.67] | 0.0% |
| 10 bp | -5.308 | -28.91% | -29.75% | -11.879 | [-8.21, -2.87] | 0.0% |

The only point estimates above Sharpe 1.5 occur for seed 203 at 0 and 1 bp.
At 1 bp, its five-session interval still spans -0.91 to 4.23, and its
block-bootstrap probability of meeting 1.5 is 52.4%. Seed 204 is negative at
every fee, and seed 203 has already lost its point-estimate Sharpe at 2.5 bp.
This is seed-sensitive and cost-sensitive evidence, not a stable result. The
intervals condition on this single validation history and do not adjust for
the broader strategy search.

## Diagnosis and next controlled test

At 10 bp per side, seed 203 averaged 2.53x daily one-way turnover and seed 204
3.02x, with modeled fees averaging 23.3 and 25.8 bp per session. The first
identity-enabled pair averaged 2.51x and 2.74x turnover. Removing identity did
not reduce churn, so the next narrowly defined ablation adds a small
0.005 selection-persistence prior while keeping the data, 10 bp training cost,
split, exposure, basket size, and training budget fixed. Its frozen checkpoints
will be assessed at 5 bp per side. The test block will remain untouched.

Moving-block intervals, HAC Sharpe, and IID PSR are reported as complementary
descriptions, but none corrects for the repository-wide search or regime
change. Yahoo's current-roster history and hourly OHLC bars still omit
exchange-grade quotes and queue-level fills; the
[initial hourly report](rl_hourly_validation_report.md) records those limits.
