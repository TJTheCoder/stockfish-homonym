# Corrected-mask RL persistence-prior screen

## Protocol

This is a validation-only five-seed screen on Alpaca SIP 15-minute bars for 14
current common stocks plus SPY. The validation interval contains 251 sessions
in 2025. The final 20% test interval was not evaluated. The policy is long-only,
selects at most four stocks, caps gross exposure at 0.75 (and therefore at 1x
account equity), charges 10 bp per side, and uses one additional stale 15-minute
bar before next-bar-open execution. The forced-flat observation mask fix was
present for every run in this screen.

Each seed trains for 20 epochs and selects its checkpoint using this same
validation Sharpe, so the reported scores are optimistic with respect to model
selection. The five-session bootstrap intervals are conditional on the same
251-session history and do not correct for checkpoint selection or regime
change.

## Completed seeds

| Seed | Validation Sharpe | Total return | Max drawdown | Annual turnover | Mean selected names | Positive sessions | Profit factor | 5-session bootstrap Sharpe 95% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | -27.19 | -99.04% | -99.04% | 4,625x | 2.77 | 2.79% | 0.016 | [-32.23, -22.90] |
| 19 | -13.98 | -90.22% | -90.22% | 2,343x | 1.85 | 16.33% | 0.093 | [-18.15, -10.55] |
| 31 | -25.24 | -97.23% | -97.23% | 3,557x | 1.85 | 1.59% | 0.022 | [-31.60, -20.52] |
| 43 | -23.58 | -95.04% | -95.04% | 3,098x | 1.90 | 5.98% | 0.025 | [-29.45, -18.52] |
| 59 | -22.94 | -96.38% | -96.38% | 3,414x | 1.85 | 4.38% | 0.031 | [-31.08, -17.09] |

Mean Sharpe across the five seeds is -22.59, mean return is -95.58%, and mean
annual turnover is 3,407x. All five bootstrap intervals are entirely below
zero. The policy selected no names on 3.87% of its actual decisions; another
3.87% of recorded transitions
were forced-flat environment transitions, so those counts are not attributed
to the policy. This persistence setting sharply fails the validation screen
and is not a candidate for paper strategy orders.

All five predeclared seeds completed. Per-seed configurations, checkpoint
score tables, selected daily returns, decision logs, statistical evidence,
and training logs are retained beside this report. Completed model checkpoint
trees and redundant compressed per-bar action archives are removed after each
seed is recorded.

