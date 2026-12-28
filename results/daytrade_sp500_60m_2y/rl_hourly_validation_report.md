# Hourly S&P 500 RL validation screen

> Status: rejected at validation. The two frozen Stockfish RL seeds lost money
> after the modeled 10 bp one-way cost and had negative gross evidence in one
> of two seeds. The later test block was not evaluated.

## Protocol

This is a matched two-seed long-only RL run on the Yahoo Finance 60-minute
S&P 500 panel. The validated source contains 1,728,370 bars for 504 symbols and
502 sessions, from 2024-12-24 through 2026-12-24; the loader rejected no bars.
The current S&P 500 roster is applied across the full history. Chronological
splits use 60% for training and 20% for checkpoint selection; validation spans
2026-03-11 through 2026-08-03 (100 sessions), with 100 later sessions left
untouched by these runs. That later calendar period overlaps dates examined in
the older daily studies, so it would not be a fresh independent market sample
even if replayed.

Both seeds used 50 training epochs, eight target positions, a 50% maximum gross
exposure, 10 bp modeled cost per one-way traded notional, the default learned
trade gate, and ticker identity embeddings. Each action is chosen after a
completed bar, fills at the next hourly open, and is marked through the next
hourly close; positions are flattened at the session boundary. The scheduler
ran seeds 201 and 202 on GPUs 2 and 3 with an 80% per-GPU utilization ceiling,
50% resume threshold, 25% PyTorch memory fraction, and an 8 GiB minimum free
VRAM requirement. Both jobs exited successfully.

## RL results

| Seed | Cost per side | Validation Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) | Mean names per bar |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 201 | 10 bp | -7.027 | -21.54% | -22.52% | -8.021 | [-9.96, -4.06] | 0.0% | 7 |
| 202 | 10 bp | -9.540 | -25.18% | -25.89% | -9.514 | [-13.10, -6.41] | 0.0% | 8 |
| 201 | 0 bp diagnostic | 0.288 | 0.84% | -4.70% | 0.327 | [-2.45, 3.63] | 24.3% | 7 |
| 202 | 0 bp diagnostic | -0.800 | -2.55% | -5.74% | -0.854 | [-3.56, 2.57] | 9.5% | 8 |

Each selected policy chose the same basket size on every validation bar. The
zero-cost replay removes the modeled transaction charge from the exact frozen
checkpoint; it is a diagnostic and not an executable return. It remains weak
and inconsistent across seeds, so the 10 bp losses cannot be attributed only
to that fee assumption. These bootstrap intervals describe one validation
history conditional on checkpoint selection and do not correct for the larger
repository-wide experiment search.

Both policies also churn heavily: mean daily one-way turnover was 2.51x and
2.74x equity, producing an average modeled charge of about 21.7 bp and 23.7 bp
per validation session at 10 bp per side. Seed 201's zero-cost terminal return
was only 0.84%, and seed 202 was already negative before costs; a lower fee
assumption alone does not address the weak gross signal or turnover.

## Fixed hourly factor comparisons

Three rules were replayed with the same validation dates, 10 bp one-way cost,
eight positions, 50% exposure, and a 78-bar SPY trend gate. The momentum rule
was slightly positive but below the requested target; both reversal rules lost
substantially.

| Fixed rule | Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session Sharpe 95% CI | Bootstrap P(Sharpe ≥ 1.5) |
|---|---:|---:|---:|---:|---:|---:|
| Volatility-adjusted 78-bar momentum | 0.454 | 1.62% | -6.22% | 0.487 | [-2.03, 2.92] | 21.0% |
| One/three-bar reversal | -4.797 | -23.60% | -26.91% | -4.470 | [-8.47, -2.36] | 0.0% |
| Range reversal | -15.983 | -29.48% | -29.48% | -8.748 | [-21.84, -12.14] | 0.0% |

These are validation diagnostics, not a factor-selection contest, and none
reached Sharpe 1.5.

## Confidence threshold diagnostic

Fixed-checkpoint inference replays tested thresholds 0.001, 0.002, 0.005,
0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.10, and 0.25 for both seeds. Thresholds
through 0.015 leave each seed's baseline return stream unchanged. At 0.02,
seed 201 trades on 18.6% of bars and scores -1.755 Sharpe, -0.41% return, and
-0.59% max drawdown; seed 202 stays entirely in cash. All tested thresholds
from 0.03 through 0.25 leave both policies in cash. No tested threshold yields positive
net returns or Sharpe 1.5.

The saved replay directory contains every threshold's run config, selected
checkpoint scores, daily returns, decisions, and bootstrap evidence. The
selected seed checkpoints and both zero-cost diagnostics are preserved beside
them for exact replay.

## Limits and next experiment

The Yahoo bars do not provide NBBO quotes, exchange queue position, partial
fills, borrow or locate data, auction participation, or a calibrated market
impact model. A flat cost cannot establish executable fills, and the current
S&P 500 roster creates survivorship bias. Two years and 100 validation sessions
are also too short to establish a persistent edge; the historical evidence
here does not support real-money use.

This caution also follows the external evidence: Harvey and Liu develop a
multiple-testing adjustment for backtest Sharpe ratios, and Bailey et al.
demonstrate that choosing among many historical variants can overfit even with
a holdout. A published dynamic-universe RL example discusses frequent-trading
costs but evaluates cryptocurrency and assumes small orders fill immediately,
so its results do not validate this equity execution model ([Harvey and Liu](https://www.cmegroup.com/content/dam/cmegroup/education/files/backtesting.pdf),
[Bailey et al.](https://sdm.lbl.gov/oapapers/ssrn-id2507040-bailey.pdf),
[dynamic-universe RL study](https://www.sciencedirect.com/science/article/abs/pii/S0957417420307776)).

The matched no-identity ablation completed on the same validation interval.
Although its mean Sharpe was less negative at 10 bp, one seed stayed negative
at zero fee, and the only seed above 1.5 at 1 bp fell below target at 2.5 bp
and turned negative at 5 bp. The [ablation and fee-sensitivity report](rl_hourly_noidentity_ablation_report.md)
contains both seeds, block-bootstrap results, exact checkpoints, and all 10
frozen replays. The next controlled test adds a small selection-persistence
prior to reduce hourly churn; the later block remains closed.

All compact artifacts and the mapping from temporary outputs are in
[`rl_hourly_validation/`](rl_hourly_validation/), with SHA-256 values in
[`archive_index.json`](rl_hourly_validation/archive_index.json).
