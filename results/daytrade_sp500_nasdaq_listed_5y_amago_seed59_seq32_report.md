# Full NASDAQ-listed and S&P 500 AMAGO day-trading run

## Data and protocol

The run used `data/intraday_sp500_nasdaq_listed_daytrade_5y.csv`, a Yahoo
Finance/yfinance auto-adjusted daily OHLCV panel fetched on 2026-12-25. It
contains 5,911 returned symbols and 5,035,907 rows from 2021-12-27 through
2026-12-24; the manager used 5,910 assets after data preparation. Its SHA-256
is `65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.
The roster is current membership applied retrospectively, so delisted names
and point-in-time membership are absent.

The split was chronological: training through 2024-12-24, validation through
2025-12-26, and test from 2025-12-26 through 2026-12-24 (251 sessions). The
simulation uses the prior daily close signal, enters at the next session open,
exits at that session close, and has no overnight equity. The panel does not
provide exchange-grade intraday fills, auction behavior, or a latency model.

AMAGO trained seed 59 for 30 epochs with one actor, top-8 actions, 75% exposure,
5 bp all-in turnover cost, persistence prior 0.05, replay FIFO cap 3, replay
batch size 1, and max replay sequence length 32. It completed 232 optimizer
updates; epoch 0 was skipped while replay filled. The utilization-aware queue
allowed one managed process with a 25% per-process GPU memory cap, paused above
70% utilization, and resumed at or below 50%. It paused and resumed on several
shared-device utilization spikes, then exited successfully. Batch sizes 2 and
1 at sequence length 128 exceeded the process VRAM cap on this panel; batch 1
with sequence length 32 completed.

## Validation and test results

Validation selected checkpoint epoch 18 at 1.597 Sharpe (validation return
85.0%, max drawdown −21.2%). Epoch 24 scored 1.540 and the final checkpoint
scored 1.432. The selected epoch-18 policy then scored **−1.649 Sharpe** on
test, with **−31.0% total return**, −31.1% CAGR, 21.2% annualized volatility,
−42.1% maximum drawdown, and 377.8 annualized turnover. The 95% five-session
block-bootstrap Sharpe interval was [−4.04, 0.60]. Only 22.8% of rolling
63-session windows reached 1.5 Sharpe.

The same eight symbols were selected every test session: ALAB, AUDC, BANX,
CRMN, CTKB, NCMI, PRPL, and VC. There were no unfilled forced exits. At 10 bp
cost Sharpe was −2.54; at 25 bp it was −5.22. The random top-8 reference scored
−1.54 and equal-weight scored −2.91, so this trained policy did not show a
positive edge over the random selection reference on test.

The test year overlaps prior project research and is not a fresh independent
holdout. This experiment does not meet the 1.5 Sharpe target. It also uses
current-roster, vendor-adjusted daily bars, so it does not establish
point-in-time constituent coverage or realistic intraday execution.

## Artifacts

- `daytrade_sp500_nasdaq_listed_5y_amago_seed59_persistence005_batch1_seq32/metrics.json`
  — selected-checkpoint test metrics, fee sensitivity, bootstrap interval,
  and data manifest.
- `daytrade_sp500_nasdaq_listed_5y_amago_seed59_persistence005_batch1_seq32/validation_checkpoint_scores.csv`
  — checkpoint selection scores.
- The same run directory contains the policy checkpoint, daily returns,
  selected symbols, and compressed action trace. The raw daily panel is under
  `data/` and is not duplicated in this report.
