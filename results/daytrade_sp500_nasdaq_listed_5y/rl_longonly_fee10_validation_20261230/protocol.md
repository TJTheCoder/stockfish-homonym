# Stockfish RL long-only validation screen — 2026-12-30

## Predeclared screen

This screen trains five independent Stockfish RL seeds on the refreshed
2021-12-27 through 2026-12-30 Yahoo adjusted daily panel. It uses the pinned
common-stock roster, long-only positions, 75% maximum exposure, an eight-name
portfolio, a $10 adjusted-price floor, $50M trailing dollar ADV floor, 10 bp
per-side turnover cost, and one additional session of signal delay. Dated
reverse-split ratios are applied to price eligibility. The run is
validation-only; the reused 2026 test block is not evaluated in this stage.

The 10 bp one-way cost is a conservative long-only screen relative to the
related quote audit's 20 bp median long round-trip spread. It remains a flat
cost proxy and does not model exact entry/exit quotes, market impact, queue
priority, or partial fills. Maximum gross exposure is 0.75 times the portfolio
equity, below the project's strict 1x cap; no shorts are enabled.

The validation dates and roster have appeared in earlier research variants,
so this is still development evidence. Advancement requires all five seeds
to have positive validation returns and validation Sharpe at least 1.5, with
no seed's maximum drawdown worse than 25%. If that bar is met, a separate
test-only evaluation can be run for evidence, with the known limitation that
the final dates have also been examined in prior work. This threshold does
not imply future returns.

## Resource policy

The saved queue pins one job to each of GPU 6 and GPU 7, limits PyTorch
allocations to 40% of each device, requires 8 GiB free VRAM to admit or
continue a job, pauses a job if utilization stays above 80% for two seconds,
and resumes it below 50%. Jobs are serialized per GPU; the queue will stop a
managed run if another workload consumes the required memory. GPU 4 and GPU 5
were already at 100% utilization at the time this protocol was prepared and
are not assigned. Initial batch-size-2 and batch-size-1 attempts reached the
learner but ran out of memory at the 25% PyTorch cap (5.92 GiB), by 96–474
MiB. Their error logs are retained, and incomplete replay buffers were
removed. The next five-seed retry uses batch size 1, 64-step sequences, and
a 40% PyTorch memory fraction (about 9.5 GiB), with the 8 GiB free-memory
floor. Batch-size-1 runs at 30% and 40% ran out of memory; a 45% run was
interrupted by the scheduler when free device memory fell below 8 GiB. Logs
from all attempts are preserved, and incomplete replay buffers were removed.
The shorter sequence lowers activation memory without restricting the input
universe.

The first 64-step five-seed retry also failed before producing validation
metrics: its 1,000-trajectory replay FIFO wrote 5.6 GiB across seeds 7 and 19
until the shared filesystem was full. Seed 19's checkpoint save failed, and
seeds 7, 31, 43, and 59 exited during checkpoint writes after the filesystem
filled. No seed completed validation. The failed run's replay buffers and
partial checkpoints were deleted; its small error logs remain under
`logs_batch1_seq64_mem40/`. The retry in `jobs_replay8.json` limits each replay
FIFO to eight trajectories, reducing disk growth while keeping the 64-step
sequence, 40% GPU allocation, and 8 GiB VRAM floor unchanged. Confirm at least
3 GiB free disk before starting and stop the queue if free space drops below
that level.

## Reproduction

```bash
stockfish-gpu-queue \
  results/daytrade_sp500_nasdaq_listed_5y/rl_longonly_fee10_validation_20261230/jobs_replay8.json \
  --log-dir results/daytrade_sp500_nasdaq_listed_5y/rl_longonly_fee10_validation_20261230/logs_batch1_seq64_replay8_mem40 \
  --poll-seconds 1 --memory-fraction 0.40 \
  --max-gpu-utilization-pct 80 --resume-gpu-utilization-pct 50 \
  --utilization-stop-grace-seconds 2 --max-managed-jobs 2
```

The five-seed retry uses `--replay-max-trajectories 8` per worker. Per-seed
output directories, scheduler logs, run manifests, and validation metrics are
generated locally. The earlier OOM logs remain in `logs/`,
`logs_batch1/`, `logs_batch1_mem30/`, `logs_batch1_mem40/`, and
`logs_batch1_mem45/`. The large
source CSV remains ignored under
`data/`; its SHA-256 is
`b3318b23b5c950f3d059224d699969ff7677cc850e100a2efae35121f4531fcf`.

## Completed five-seed result

All five seeds completed the frozen validation-only screen. None passed the
predeclared gate. Selected-checkpoint Sharpes ranged from -0.97 to -1.96,
returns ranged from -16.4% to -28.4%, and maximum drawdowns ranged from
-18.3% to -32.3%. The full per-seed estimates, HAC Sharpe, PSR, and
block-bootstrap evidence are in `screen_results_20261231.md` and the local
`seed*/validation_only_metrics.json` files. No test interval was evaluated and
no strategy order was sent to paper trading.

The replay FIFO was removed after each seed's validation metrics were written;
the compact validation outputs and scheduler logs were retained. After the
failed screen, the five ignored policy/checkpoint directories were removed;
they occupied 933 MB and had no viable deployment use. This run rejects the
current long-only RL configuration under its own advancement rule; it is not
evidence for a profitable alternative.
