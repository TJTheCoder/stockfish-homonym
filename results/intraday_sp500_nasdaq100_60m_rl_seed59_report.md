# Intraday AMAGO seed 59 result

## Setup

This run trained the vendored AMAGO intraday manager on the cached 60-minute
OHLCV panel for the current S&P 500 and Nasdaq 100 roster. The panel contains
518 equities plus SPY, spans 2024-12-24 through 2026-12-24, and has SHA-256
`349603a9f4329a96b72aa1c587fe5e41740cabe79b9d0bedbd913d0c5927d993`. It is
Yahoo Finance auto-adjusted data, regular hours only; the roster is current
membership applied historically. The data is not an exchange-grade feed and
does not provide point-in-time membership.

The chronological split has 60% training, 20% validation, and 20% test dates.
The held-out block is 101 sessions from 2026-08-04 through 2026-12-24. The
manager selected its checkpoint on validation, ranked eight names, held 75%
exposure, and used the configured 5 bp all-in turnover cost. Signals use
completed bars, orders are modeled at the next open, and positions are marked
to the next close and flattened each session. Eight forced flatten orders
were unfilled in the replay.

Training ran for 30 epochs and 200 optimizer updates. AMAGO skipped epochs
0–4 because the replay dataset was not yet ready for training. The cooperative
GPU queue managed one job on GPU 6 with a 25% PyTorch memory cap, pausing over
70% utilization and resuming at or below 50%; it completed successfully with
exit code zero.

## Result

The validation-selected checkpoint had validation Sharpe **−5.88**. On the
held-out test block, its Sharpe was **−4.97**, total return **−23.45%**,
annualized volatility 13.21%, maximum drawdown **−26.20%**, and annualized
turnover 1,057.3. A five-session block bootstrap with 2,000 replicates gave a
95% Sharpe interval of **[−8.61, −2.97]**. None of the 39 rolling 63-session
windows reached 1.5. The momentum top-eight control scored −0.18 Sharpe and
the 75%-exposure equal-weight control scored −2.87 on these dates.

| All-in turnover cost | Test Sharpe | Total return | Maximum drawdown |
|---:|---:|---:|---:|
| 0 bp | −1.13 | −6.21% | −11.78% |
| 1 bp | −2.01 | −10.47% | −15.42% |
| 2.5 bp | −3.12 | −15.49% | −19.58% |
| 5 bp | −4.97 | −23.45% | −26.20% |
| 10 bp | −9.03 | −38.73% | −40.20% |
| 25 bp | −20.48 | −66.65% | −67.04% |

The 0, 1, and 2.5 bp rows came from separate checkpoint replays. Because the
recurrent policy receives prior reward, changing costs also changes some
subsequent selections: the 0, 1, and 2.5 bp replays matched 469, 499, and 574
of the 700 5 bp manager decisions, respectively. These are policy-plus-cost
scenarios rather than a fee subtraction from a frozen action tape. Even with
zero transaction fees, the replay scored −1.13 Sharpe; its five-session
bootstrap interval was [−4.65, 1.13].

## Validation-only persistence check

The manager CLI now accepts `--selection-persistence-prior` and
`--validation-only`. The latter returns after the validation replay and does
not evaluate or write test results. I used it to check priors
`0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1, 2` against this saved checkpoint at
5 bp. Prior zero scored −5.88 validation Sharpe. Every nonzero candidate scored
−1.29 with −7.39% validation return and −8.45% validation drawdown. The scores
were tied, so the smallest prior, 0.05, was selected before the test replay.
The full grid is in
[`intraday_sp500_nasdaq100_60m_amago_seed59_validation_prior_grid.json`](intraday_sp500_nasdaq100_60m_amago_seed59_validation_prior_grid.json).

The selected 0.05 prior scored **−2.31 test Sharpe**, −12.76% return, and
−16.94% maximum drawdown at 5 bp. Annualized turnover fell from 1,057 to 396,
but none of the 39 rolling 63-session windows reached 1.5; its five-session
bootstrap interval was [−5.71, 0.04]. The replay used only eight distinct
manager baskets across 700 hourly decisions, compared with 647 for the
zero-prior policy. The prior reduced churn but did not deliver positive
risk-adjusted returns. This test interval had already been examined by the
earlier runs, so this is an exploratory comparison rather than an independent
holdout result.

## Persistence-aware retraining and basket-size check

I trained a second AMAGO policy with the 0.05 persistence prior, 5 bp cost,
30 epochs, and a three-trajectory FIFO replay cap. It completed 200 optimizer
updates after epochs 0–4 were skipped while replay filled. Validation selected
epoch 24 at top-eight, with −1.14 validation Sharpe. Its top-eight test replay
scored −2.06 Sharpe, −11.56% return, −16.80% maximum drawdown, and 397 annual
turnover; the five-session bootstrap interval was [−5.22, 0.32].

With that checkpoint and prior fixed, a validation-only grid compared basket
sizes 1, 2, 4, 8, and 16:

| Names | Validation Sharpe | Validation return | Validation drawdown |
|---:|---:|---:|---:|
| 1 | 0.06 | −1.67% | −23.42% |
| 2 | 0.79 | 9.10% | −21.06% |
| 4 | −0.07 | −1.06% | −9.70% |
| 8 | −1.14 | −6.73% | −8.28% |
| 16 | −1.67 | −8.38% | −10.51% |

Top-two was selected from validation. Its repeated holdout replay scored
**−0.06 Sharpe**, −2.16% return, 27.92% annualized volatility, −24.50% maximum
drawdown, and 383 annual turnover. The five-session bootstrap interval was
[−3.60, 2.63], and none of the rolling 63-session windows reached 1.5. This
top-two holdout result is also exploratory because the dates were inspected
earlier; validation selection did not make those dates fresh.

The model checkpoint was loaded in a separate evaluation process against the
same data and split. The repeated test Sharpe, return, and drawdown match the
training-run metrics exactly; the 101 daily policy rows match within
1e-12. This verifies checkpoint loading and replay reproducibility on this
sample. It is a replay of the same holdout, not a second independent test.

This experiment does not meet the 1.5 Sharpe target. Its two-year hourly
history is shorter than the five-year daily history used in separate project
experiments, and the vendor feed, current-roster bias, unfilled flatten orders,
and simplified execution model limit what the result establishes.

## Artifacts

- [`metrics.json`](intraday_sp500_nasdaq100_60m_amago_seed59/metrics.json) —
  metrics, data manifest, split dates, and bootstrap summary.
- The serialized validation-selected checkpoint was removed during the
  2026-12-27 cleanup; the metrics and policy return trace remain.
- [`test_daily_policy.csv`](intraday_sp500_nasdaq100_60m_amago_seed59/test_daily_policy.csv)
  — held-out daily policy returns and turnover.
- [`run_config.json`](intraday_sp500_nasdaq100_60m_amago_seed59/run_config.json)
  — training configuration.
- The separate replay is under
  `intraday_sp500_nasdaq100_60m_amago_seed59_eval/`; its `metrics.json`,
  `run_config.json`, and daily return series are included for comparison.
- The 0, 1, and 2.5 bp checkpoint replays are under the correspondingly named
  `intraday_sp500_nasdaq100_60m_amago_seed59_fee*` folders. Their metrics,
  configs, daily policy returns, and manager decisions are retained.
- The validation-only prior grid is in
  [`intraday_sp500_nasdaq100_60m_amago_seed59_validation_prior_grid.json`](intraday_sp500_nasdaq100_60m_amago_seed59_validation_prior_grid.json).
- The 0.05-prior replay is under
  `intraday_sp500_nasdaq100_60m_amago_seed59_persistence005/`.
- The persistence-aware trained policy and top-two replay are under
  `intraday_sp500_nasdaq100_60m_amago_seed59_persistence005_trained/` and
  `intraday_sp500_nasdaq100_60m_amago_seed59_persistence005_trained_top2/`.
- The validation-only basket-size grid is in
  [`intraday_sp500_nasdaq100_60m_amago_seed59_persistence005_topk_validation_grid.json`](intraday_sp500_nasdaq100_60m_amago_seed59_persistence005_topk_validation_grid.json).
