# Hourly S&P 500 RL turnover-prior screen

> Status: rejected at the 5 bp per-side target check. A small persistence prior
> reduced turnover in seed205, but the two-seed policy still showed sharply
> different results and neither seed approached Sharpe 1.5.

## Protocol

Seeds 205 and 206 used the same two-year hourly panel, chronological 60/20
split, 100-session validation window, eight-name basket, 50% maximum exposure,
10 bp per-side training cost, 50-epoch budget, and no ticker identity
embeddings as the preceding no-identity run. The only intended model change was
a `0.005` score bonus for names selected on the previous bar. Each checkpoint
was selected by validation Sharpe at the 10 bp training cost and then replayed
at 5 bp with weights held fixed. No later block was evaluated.

Both trainings used GPUs 2 and 3 through the queue, capped at 80% utilization
with a 50% resume threshold, 25% PyTorch memory fraction, and an 8 GiB free-VRAM
floor. The [archive index](rl_hourly_persistence005/archive_index.json) records
the selected policies, run results, frozen 5 bp replays, and scheduler config.

## Selected validation checkpoints at 10 bp

| Seed | Epoch | Sharpe | Return | Max drawdown | Mean one-way turnover/day | Mean modeled cost/day | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 20 | -1.089 | -6.99% | -10.98% | 1.42x | 13.85 bp | -1.564 | [-3.85, 1.62] | 3.0% |
| 206 | 10 | -7.439 | -18.59% | -19.42% | 2.37x | 21.46 bp | -10.793 | [-10.97, -5.03] | 0.0% |

The prior cut seed205 turnover relative to the prior-free run, but had little
effect on seed206. Checkpoint selection did not rescue either seed at the 10 bp
training cost.

## Frozen-checkpoint 5 bp replay

| Seed | Sharpe | Return | Max drawdown | Mean one-way turnover/day | Mean modeled cost/day | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 0.159 | 0.51% | -8.17% | 1.41x | 7.18 bp | 0.240 | [-2.50, 2.82] | 16.3% |
| 206 | -3.324 | -9.52% | -11.81% | 2.39x | 11.39 bp | -4.543 | [-6.72, -0.94] | 0.0% |

The lower-cost replay leaves seed205 near flat with a wide confidence interval;
seed206 remains materially negative. The prior therefore does not provide a
consistent positive signal. These intervals condition on one validation
history and do not correct for the wider experiment search.

## Next experiment

The best fixed comparator in the same hourly validation window was
volatility-adjusted 78-bar momentum (0.454 Sharpe at 10 bp, eight positions,
and 50% exposure). The next controlled RL hybrid will add that same causal
per-stock factor as a modest actor-logit prior, with ticker embeddings disabled
and persistence prior reset to zero. It will keep the data, split, fees,
exposure, basket size, and training budget fixed, then evaluate frozen selected
checkpoints at 5 bp per side. This tests whether the learned residual can
improve on the fixed factor without tuning on the later block.

The 78-bar factor's own interval spans zero and its point Sharpe is below
target, so this is a hypothesis test rather than a successful baseline. The
[initial hourly report](rl_hourly_validation_report.md) documents the
survivorship, OHLC fill, and quote-level execution limits. The [seed cleanup
manifests](../hourly_persistence005_seed205_cleanup_20261228.json) and
[seed206 cleanup manifest](../hourly_persistence005_seed206_cleanup_20261228.json)
record the removal of temporary replay buffers and training states after
archive verification; the [fee replay cleanup manifest](../hourly_persistence005_replay_cleanup_20261228.json)
covers the temporary 5 bp replays.
