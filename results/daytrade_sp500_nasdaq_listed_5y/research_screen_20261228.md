# Recent 2025–2026 strategy screen

**Status: no candidate passed the current validation and robustness screens.**
The four-seed RL configuration did not reach Sharpe 0.5 on its 2025 validation
year. The factor walk-forward produced profitable validation selections in a
few variants, but those rules lost money in the following test fold. None of
these results supports a real-money Sharpe claim.

## Stockfish RL validation-only screen

Four independent seeds trained on the first 60% of the daily panel and selected
checkpoints on the next 20%. The final 20% (2025-12-26 through 2026-12-24) was
not evaluated for these policies because every validation result failed the
predeclared 1.5 Sharpe gate. All selected checkpoints were replayed on the same
251-session validation block, 2024-12-24 through 2025-12-24.

| Seed | Selected checkpoint | Validation Sharpe | Return | Max drawdown | IID PSR at Sharpe ≥ 1.5 | 5-session block-bootstrap 95% Sharpe interval | Bootstrap fraction ≥ 1.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 219 | 16 | -0.043 | -6.52% | -21.58% | 0.062 | [-1.60, 1.94] | 0.067 |
| 220 | 8 | 0.102 | -1.91% | -22.28% | 0.082 | [-1.47, 2.10] | 0.091 |
| 221 | 8 | 0.458 | +10.06% | -22.28% | 0.149 | [-1.18, 2.40] | 0.162 |
| 222 | 4 | -0.022 | -5.75% | -24.15% | 0.065 | [-1.69, 1.88] | 0.064 |

The mean selected Sharpe was 0.124 and the median was 0.040. Each policy held
two names on all 251 validation sessions; none learned a cash gate. The
bootstrap and PSR calculations are post-selection diagnostics on the same
validation stream used to pick the checkpoint, so they are optimistic and do
not measure future success. The archived selected weights, daily returns,
action tapes, checkpoint scores, configs, and hashes are in
[`rl_recent60_range025_stop10_downside10_20261228/`](rl_recent60_range025_stop10_downside10_20261228/).

The run used four shorts, 75% gross exposure, 5 bp per-side cost, 5% annual
borrow, a $20 price floor, $100 million 20-session dollar-ADV floor, a 10%
daily-OHLC Rule 201 trigger and open-gap proxy, and a 10% OHLC stop with 100 bp
stop slippage. Seed 221 hit the PyTorch per-process VRAM cap while another
workload was using its GPU. It resumed from its saved epoch-12 optimizer
checkpoint on an available device under a 35% memory budget and completed;
the final seed results remain directly comparable to the other three.

## Causal factor walk-forward

The deterministic control screened 10 daily factors, both ranking directions,
four basket sizes, and three SPY trend gates (240 candidates per validation
fold). Each fold chose a rule on its own prior validation year and then replayed
the following test year. Test dates have been examined in earlier repository
work, so these folds are useful historical stress evidence, not an untouched
external holdout. Rule 201 is an OHLC proxy that leaves blocked shorts in cash;
it is not a quote-level determination.

| Universe / side | Cost per side | 2024–2025 test Sharpe | 2025–2026 test Sharpe | Combined Sharpe | Combined return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| $20 price / $100M ADV, short | 5 bp | -0.81 | -0.56 | -0.68 | -41.7% | -48.7% | [-1.78, 0.66] |
| $20 price / $100M ADV, short | 25 bp | -1.11 | -0.81 | -0.94 | -73.4% | -77.7% | [-2.16, 0.45] |
| $20 price / $100M ADV, long-short | 5 bp | -1.42 | -1.81 | -1.59 | -59.2% | -70.9% | [-3.01, -0.26] |
| $5 price / $10M ADV, short | 5 bp | 0.90 | -0.83 | -0.07 | -17.7% | -59.7% | [-1.46, 1.51] |
| $5 price / $10M ADV, short | 25 bp | 1.02 | -0.85 | 0.09 | -38.2% | -87.8% | [-1.32, 1.83] |
| $5 price / $10M ADV, long-only inverse-volatility | 5 bp | -2.90 | -0.68 | -1.68 | -93.7% | -95.4% | [-3.32, -0.37] |
| $5 price / $10M ADV, long-only equal weight | 5 bp | -1.85 | -1.51 | -1.69 | -93.8% | -94.8% | [-3.45, -0.28] |

The low-cost $10M-ADV runs show sharp validation reversals. At 5 bp the
validation rules scored 2.41 and 3.95 Sharpe, then their test folds scored
0.90 and -0.83. At 25 bp the second validation score was 3.08, followed by
-0.85 test Sharpe. This validation-to-test deterioration is the main failure
mode; cheaper modeled costs and a larger candidate universe did not make the
factor procedure stable. Per-fold grids, positions, daily streams, metrics,
commands, and input hashes are archived in
[`factor_price20_adv100m_20261228/`](factor_price20_adv100m_20261228/) and
[`factor_price5_adv10m_20261228/`](factor_price5_adv10m_20261228/), including
the equal-weight long-only run that lost 93.8% across its two test folds.

## Data and execution limits

The 2021-12-27 through 2026-12-24 panel contains daily, auto-adjusted Yahoo
OHLCV for a current 3,757-symbol common-stock roster plus SPY. It does not
contain one-minute bars, NBBO, auction quotes, or order-book data; therefore
these are daily-bar open-to-close simulations, not real intraday fills. The
current roster applied backward creates survivorship bias, the dated reverse-
split file is partial, and adjusted prices retain dividend adjustments. Flat
fees do not model spread, impact, locate availability, broker-specific borrow,
recalls, margin liquidation, or whole-share constraints. Factor runs use zero
extra stale sessions; their results do not establish latency tolerance.

The environment has no Massive, Polygon, Alpaca, or other market-data API
credential configured. Massive's current documentation exposes custom
historical stock aggregates down to minute intervals, and its plan page lists
two years of history on the free tier and five years on the $29/month Starter
tier ([aggregate API](https://massive.com/docs/rest/stocks/overview),
[plans](https://massive.com/pricing)). NYSE Daily TAQ provides consolidated
trades, quotes, and NBBO history for U.S. equities, with the current
specification estimating an 11 GB compressed NBBO file per trading day
([product](https://www.nyse.com/data-products/catalog/daily-taq),
[file sizes and history](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=5)).
No paid dataset or account was acquired for these runs. Getting licensed or
credentialed minute and quote data is the next empirical gate; daily OHLC
results cannot validate intraday entry timing or execution.

The 260-test repository suite passed after the GPU scheduler change (five
existing warnings, including the missing optional FlashAttention package and
four pandas concatenation future warnings). The scheduler now requires two
continuous seconds above the utilization cap before pausing a running process,
which filters brief bursts; its targeted tests passed. That change is committed
and pushed as `53bb82e`.

## Next research gate

Both long-only controls failed badly: inverse-volatility returned -93.7% with
-1.68 combined Sharpe, and equal-weight returned -93.8% with -1.69 combined
Sharpe. The separate nested ridge/stops study remains a robustness check, not a
new strategy-selection opportunity. These results leave no current candidate
to advance to latency tuning. A later candidate still needs a predeclared lag
and cost stress, a truly point-in-time security history, quote-level execution
evidence, and a future paper-trading period before it can be treated as
deployable.
