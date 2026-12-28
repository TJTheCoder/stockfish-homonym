# Hourly RL factor and persistence prior screen

> Status: rejected. The paired policies lost money at the 10 bp training cost,
> landed near flat at a frozen 5 bp, and lost about 5% after one extra hourly
> bar of signal delay.

## Protocol

Seeds 207 and 208 add a 0.005 selection-persistence prior to the 0.25
volatility-adjusted 78-bar momentum prior. They use the same two-year S&P 500
hourly OHLCV panel, chronological 60/20 split, 100-session validation block,
eight-name basket, 50% gross exposure, no ticker identity embeddings, 50-epoch
budget, and 10 bp per-side training cost as the factor-prior screen. The
checkpoint is selected on validation Sharpe at 10 bp. The later 100-session
block remains untouched.

Training ran on GPUs 2 and 3 through the cooperative scheduler: 80% utilization
ceiling, 50% resume threshold, 25% memory fraction, and an 8 GiB free-memory
floor. The scheduler did not pause either run. The [archive index](rl_hourly_factorprior025/persistence005/archive_index.json)
records exact policies, return streams, bootstrap evidence, fee replays, latency
replays, and cleanup hashes.

## Selected validation checkpoints at 10 bp

| Seed | Epoch | Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Bootstrap P(positive return) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 207 | 10 | -1.460 | -6.91% | -11.85% | -1.486 | [-3.95, 1.90] | 4.2% | 21.6% |
| 208 | 10 | -1.645 | -7.65% | -12.28% | -1.604 | [-4.28, 1.61] | 3.1% | 17.8% |

Both seeds selected epoch 10. Checkpoints at epochs 20, 30, 40, and the final
in-memory policies were worse by validation Sharpe in both runs. The factor
prior without persistence scored -1.578 and -1.548 in these seeds, so the
additional persistence bias did not produce a stable improvement at 10 bp.

## Frozen 5 bp replays

| Seed | Sharpe | Return | Max drawdown | Mean turnover/session | Modeled cost/session | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 207 | 0.110 | 0.24% | -8.91% | 1.51x | 7.77 bp | 0.115 | [-2.34, 3.55] | 24.7% |
| 208 | 0.010 | -0.22% | -9.20% | 1.54x | 7.89 bp | 0.010 | [-2.57, 3.36] | 22.2% |

This does not improve on the same-seed factor-prior-only results of 0.126 and
0.133 Sharpe. Bootstrap terminal-return intervals span losses and gains; the
point estimates do not establish a repeatable positive edge.

## One-bar latency stress at 5 bp

The same selected policies were replayed with one extra completed 60-minute
bar between signal and next-open execution, with cash during latency warm-up.

| Seed | Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|
| 207 | -1.064 | -5.10% | -10.65% | -1.223 | [-3.51, 2.25] | 6.6% |
| 208 | -1.025 | -5.03% | -11.00% | -1.140 | [-3.72, 2.37] | 7.7% |

The latency result rejects the small positive/flat 5 bp point estimates as an
execution-sensitive result. The bootstrap intervals use only this reused
validation window and do not correct the larger strategy search or estimate
future-regime risk.

## Interpretation and next work

The factor-plus-persistence policy is not a candidate for deployment. Its
validation evidence fails both the requested Sharpe and positive-return checks,
and one-bar latency produces consistent losses. The existing hourly signal
family has now failed at the current 10 bp cost, near-flat at 5 bp, and under a
one-bar delay. Further hourly prior-strength tuning on this same validation
window would reuse the same dates and add selection bias. The next useful test
needs more history and an execution feed with quote-level spread and depth; the
optional Massive provider now supports historical aggregate bars, but no
credential is available in this environment and OHLCV does not provide
executable NBBO fills.

The sample uses the current constituent roster across history and next-bar open
fills, so it has survivorship and OHLC execution limitations. There are no
multi-year NBBO files here to model spreads, depth, market impact, or queue
position. These results are not real-money readiness evidence. Full run configs,
per-bar decisions, daily returns, statistical evidence, policy hashes, and all
four cleanup manifests are listed in the [archive index](rl_hourly_factorprior025/persistence005/archive_index.json).
