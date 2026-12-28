# Hourly S&P 500 RL factor-prior screen

> Status: rejected as a real-money candidate. The prior cut turnover and
> improved both paired seeds, but at 5 bp per one-way traded notional the
> frozen policies were nearly flat, and one extra hourly-bar delay made both
> policies lose money.

## Protocol

Seeds 207 and 208 used the 2024-12-24 through 2026-12-24 hourly S&P 500 panel,
a chronological 60/20 split, a 100-session validation interval, eight long
positions, 50% maximum exposure, and 10 bp per one-way traded notional during
training. The actor had no learned ticker IDs and received a 0.25 logit prior
from the same causal feature as the fixed volatility-adjusted 78-bar momentum
rule: training-normalized 78-bar log momentum minus half training-normalized
78-bar volatility. Each policy was selected at 10 bp and frozen for all fee
replays. The later 100-session block was not evaluated.

The zero-prior controls used the same random seeds and every other training
setting. Runs used GPUs 2 and 3 through the repository scheduler, with an 80%
utilization limit, 50% resume threshold, 25% PyTorch memory fraction, and 8 GiB
free-memory floor. The scheduler paused and resumed work at utilization
threshold crossings. The [archive index](rl_hourly_factorprior025/archive_index.json)
lists the exact configs and hashes.

## Paired training validation at 10 bp

| Seed | Prior Sharpe | Zero-prior Sharpe | Prior return | Zero-prior return | Prior max drawdown | Zero-prior max drawdown |
|---:|---:|---:|---:|---:|---:|---:|
| 207 | -1.578 | -3.694 | -7.37% | -23.20% | -12.17% | -24.92% |
| 208 | -1.548 | -7.302 | -7.26% | -27.22% | -12.27% | -27.22% |

For seed 207, the paired five-session bootstrap gave a Sharpe-difference
interval of [-1.40, 6.36] and probability 90.4% that the prior policy's Sharpe
was higher. For seed 208 the interval was [2.52, 9.94] and that probability was
99.97%. These comparisons use the same dates and seeds, but each policy's
checkpoint was selected on this validation interval; the bootstrap does not
correct for checkpoint selection or the wider experiment search.

## Frozen cost sensitivity

All rows below replay the selected policies without further learning. Costs
are charged per dollar of one-way traded notional; they are not a quote-level
spread or impact simulation.

| Cost (bp) | Prior Sharpe, seeds 207/208 | Prior return, seeds 207/208 | Zero-prior Sharpe, seeds 207/208 | Zero-prior return, seeds 207/208 |
|---:|---:|---:|---:|---:|
| 0 | 1.838 / 1.804 | 8.58% / 8.42% | 1.654 / 2.357 | 11.42% / 11.11% |
| 1 | 1.497 / 1.492 | 6.89% / 6.88% | 1.133 / 1.337 | 7.66% / 5.98% |
| 2.5 | 0.976 / 0.981 | 4.34% / 4.38% | 0.430 / -0.061 | 2.47% / -0.52% |
| 5 | 0.126 / 0.133 | 0.31% / 0.35% | -0.834 / -2.396 | -6.38% / -10.24% |
| 10 | -1.578 / -1.548 | -7.37% / -7.26% | -3.694 / -7.302 | -23.20% / -27.22% |

At 1 bp both prior seeds fall just under Sharpe 1.5; their Newey-West HAC-20
Sharpes are 1.484 and 1.490. Their five-session bootstrap probabilities of
Sharpe ≥ 1.5 are 58.4% and 59.4%, with 95% intervals spanning roughly [-1.1,
5.2]. At 5 bp the prior's corresponding probabilities are 25.9% and 26.1%, and
the policies return only about 0.3% while drawing down about 9.2% peak to
trough. At zero cost their five-session probabilities are still only 66.6%
and 66.8%; this gross diagnostic does not establish a positive net edge.

At 5 bp, the prior cut average daily turnover from 3.71x to 1.57x for seed 207
and from 4.11x to 1.58x for seed 208. Mean modeled cost was 8.1 bp per session
for the prior and 18.2–19.8 bp for controls. The paired five-session Sharpe
difference intervals at 5 bp still include zero for both seeds; the estimated
probabilities that the prior Sharpe is higher are 76.1% and 95.7%.

## One-extra-bar latency stress

The default replay already observes a completed bar and fills at the next bar's
open. An additional one-manager-step delay on hourly data makes the signal one
more 60-minute bar stale. At 5 bp, the factor-prior policies then scored
-1.118 and -1.063 Sharpe, returned -5.38% and -5.20%, and drew down 10.91% and
11.19%. The paired zero-prior controls were also negative. This sensitivity
shows that the small no-extra-delay result is not robust to a modest stale
signal.

## Interpretation, research context, and next work

The factor prior is a useful turnover intervention in this particular split,
but its apparent edge sits near zero at 5 bp and disappears with one additional
hourly-bar delay. The 1 bp point estimates are below the requested threshold
and have wide uncertainty; no tested cost level supports a consistent 1.5+
Sharpe claim. A same-seed combination with the 0.005 persistence prior also
failed: 10 bp Sharpe was -1.46 and -1.65, the frozen 5 bp replays were 0.11 and
0.01, and one-bar-delayed 5 bp replay Sharpe was -1.06 and -1.03. The
[factor-plus-persistence report](rl_hourly_factorpersist_report.md) preserves
the pair, fee sensitivity, latency stress, and cleanup manifests; the later
block remains closed.

Sharpe estimates are noisy and depend on serial correlation; [Lo's Sharpe
statistics paper](https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf)
derives corrections for dependent returns. Repeated strategy and checkpoint
selection also raises false-discovery risk; see [Harvey and Liu's backtesting
analysis](https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF)
and [Bailey et al. on backtest overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).
The bootstrap intervals here are conditional on one reused validation window
and do not correct those selection effects.

This screen uses two years of vendor hourly OHLCV, a static current constituent
roster, and next-bar open fills with a proportional cost. Massive documents
five years of aggregate bars on Starter, but historical NBBO quote access is
listed under Advanced; no market-data credential is present in this
environment ([Massive plan history](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have)).
The repository has no licensed multi-year NBBO files for checking quote
spreads, depth, impact, or queue position; its one-day TAQ sample validates
parsing only. It also does not model broker rejects or live order handling,
and therefore does not establish real-money execution readiness. Per-seed
configs, validation returns, decisions, evidence, fee replays, lag replays,
and cleanup hashes are retained under this directory and the adjacent
cleanup manifests.
