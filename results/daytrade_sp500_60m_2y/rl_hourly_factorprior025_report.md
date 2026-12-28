# Hourly S&P 500 RL factor-prior screen

> Status: rejected at 10 bp per-side cost. The two seeds selected nearly
> identical negative validation results, and this is not evidence of a
> profitable or live-ready strategy.

## Protocol

Seeds 207 and 208 used the 2024-12-24 through 2026-12-24 hourly S&P 500
panel, a chronological 60/20 split, a 100-session validation interval, eight
long positions, 50% maximum exposure, and 10 bp per-side training cost. The
actor had no learned ticker IDs and received a 0.25 logit prior from the same
causal feature used by the fixed volatility-adjusted 78-bar momentum rule:
training-normalized 78-bar log momentum minus half training-normalized 78-bar
volatility. Both runs used 50 epochs and were validation-only; the later
100-session block was not evaluated.

Runs used GPUs 2 and 3 through the repository scheduler, with an 80% utilization
limit, 50% resume threshold, 25% PyTorch memory fraction, and 8 GiB free-memory
floor. The scheduler paused and resumed jobs at utilization threshold crossings.
The [archive index](rl_hourly_factorprior025/archive_index.json) records exact
run settings and selected-policy hashes.

## Results at the training cost

| Seed | Selected epoch | Sharpe | Return | Max drawdown | HAC-20 Sharpe | Five-session bootstrap Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive return) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 207 | 10 | -1.578 | -7.37% | -12.17% | -1.527 | [-4.15, 1.83] | 4.02% | 19.88% |
| 208 | 10 | -1.548 | -7.26% | -12.27% | -1.459 | [-4.22, 1.83] | 4.12% | 20.46% |

Both selected policies chose seven names on all 700 recorded action steps.
Each had a 0.46 positive-day fraction, Sortino below -1.98, and profit factor
below 0.77. The bootstrap interval spans zero and the 1.5 target; its estimated
tail probability is low. These bootstrap estimates condition on this reused
validation history and do not correct for model or experiment selection.

## Interpretation and next check

The point estimates are less negative than the earlier no-identity runs, but
those runs used different random seeds and this factor-prior screen still lost
money. Their difference cannot be attributed to the prior. To isolate the
effect, the next controlled step trains zero-prior controls
with the same seeds 207 and 208, identical settings, and then replays both
variants at the same 5 bp per-side fee with frozen weights. No later block will
be opened to tune the model. All training artifacts, per-seed metrics, daily
returns, decisions, and SHA-256 cleanup records are retained under this
directory and the adjacent cleanup manifests.

The experiment still uses two years of vendor hourly OHLCV, a static current
constituent roster, and next-bar open fills with a proportional cost. It does
not model quote depth, queue position, market impact, broker rejection, or
five-year regime coverage. The [initial hourly screen](rl_hourly_validation_report.md)
documents those limits and the fixed-rule comparison.
