# $1 minimum-price, $50M ADV short-factor stress

> **Correction notice (2026-12-26):** The split-aware baseline and dependent
> stress results in this report used a double-adjusted dollar-ADV proxy and
> are superseded. See
> [the correction record](split_proxy_adv_correction.md). Results that do not
> use reverse-split actions are unaffected by this correction.

## Decision

This is a positive historical result in the baseline next-open simulation, but
it does not meet the robustness gate for real-money use. The frozen short-only
rule reached 2.135 Sharpe at 5 bp per side and 5% annual borrow, and both
non-overlapping test years were positive. A 25 bp per-side cost reduced Sharpe
to 1.05; one extra stale session reduced it to 0.96 at 5 bp; and dependence-aware
bootstrap intervals do not establish a Sharpe of at least 1.5. A daily-OHLC
Rule 201 trigger proxy also turns the one-extra-session replay negative.

## Protocol

The rule was selected on the 2023-12-26 through 2024-12-23 validation window
and held fixed over two later 251-session test folds: 2024-12-24 through
2025-12-24, then 2025-12-26 through 2026-12-24. The baseline is short only,
75% gross exposure, equal weights across four names, and a 50-session SPY
moving-average gate. It ranks the largest completed one-day intraday returns
for a reversal short, enters at the next session open, and exits at that
session's close. It screens at a $1 minimum historical price and $50M trailing
20-session dollar ADV.

Historical eligibility prices and dollar volume use the available reverse-
split action snapshot. This applies later-known actions to earlier dates, so
it is a retrospective sensitivity rather than a causal point-in-time screen.
The bars are Yahoo Finance adjusted daily OHLCV, the current common-stock
roster is applied backward, and fills are not quote or auction replays. The
5, 10, and 25 bp per-side values are effective-cost assumptions, not measured
broker fills; there is no separate calibrated spread or market-impact model.

## Frozen-rule results

The side-aware execution replay reproduces the saved 5 bp baseline to the
reported precision: maximum absolute per-session return difference is
`1.11e-16` across all 502 dates.

| Extra stale sessions beyond next open | Cost per side | Borrow APR | Test fold Sharpes | Combined Sharpe | Return | Max drawdown |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 5% | 1.873, 2.390 | 2.135 | +517.2% | -31.6% |
| 0 | 10 bp | 5% | 1.580, 2.141 | 1.864 | +375.7% | -33.1% |
| 0 | 25 bp | 5% | 0.703, 1.391 | 1.050 | +117.5% | -42.8% |
| 0 | 5 bp | 100% | 0.768, 1.446 | 1.110 | +130.1% | -41.6% |
| 1 | 5 bp | 5% | 0.529, 1.407 | 0.957 | +114.6% | -30.8% |
| 1 | 25 bp | 5% | -0.419, 0.533 | 0.045 | -25.1% | -55.4% |
| 2 | 5 bp | 5% | -0.062, 1.048 | 0.448 | +20.8% | -49.5% |

Selecting on the first validation year with 25 bp costs did not find a robust
alternative. It selected the same intraday-return reversal rule with only
0.145 validation Sharpe; its test-fold Sharpes were 0.703 and 1.391, combined
Sharpe 1.050 and max drawdown -42.8%.

## Rule 201 OHLC proxy

Rule 201 restricts short executions at or below the national best bid after a
trigger decline, subject to exceptions. Without quote and order records, the
project uses a conservative proxy that skips a candidate if its prior daily
low crossed 10% below the preceding close. It is a screening sensitivity, not
a broker-grade short-sale price-test replay. The official [SEC Rule 201
FAQs](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7)
describe the price-test restriction.

The replay uses the full available market-session calendar, including the two
sessions before the first test day. An earlier replay omitted one trigger on
that first test session; the corrected screen rejects 104 positions instead
of 103.

| Extra stale sessions | Cost per side | Borrow APR | Test fold Sharpes | Combined Sharpe | Return | Max drawdown | Skipped positions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 5% | 2.307, 1.916 | 2.113 | +429.9% | -30.7% | 104 |
| 0 | 10 bp | 5% | 2.015, 1.662 | 1.840 | +316.3% | -31.9% | 104 |
| 0 | 25 bp | 5% | 1.138, 0.897 | 1.018 | +101.7% | -35.6% | 104 |
| 0 | 5 bp | 100% | 1.202, 0.953 | 1.079 | +112.6% | -35.3% | 104 |
| 1 | 5 bp | 5% | -1.098, 0.348 | -0.447 | -43.3% | -61.3% | 297 |
| 2 | 5 bp | 5% | 0.165, 2.326 | 1.198 | +103.8% | -34.2% | 284 |

The proxy preserves a 1.5+ point estimate at 5–10 bp with 5% borrow and no
extra stale session, but the result fails under 25 bp costs, higher borrow,
and an extra stale session. Rule 201 does not explain away the delay failure.

## Statistical and capacity evidence

For the 10 bp, 5% borrow, no-extra-delay series, 10,000 moving-block bootstrap
replicates gave these results:

| Block length | 95% Sharpe interval | Bootstrap share with Sharpe ≥ 1.5 | Share with positive terminal return |
|---:|---:|---:|---:|
| 5 sessions | [0.514, 3.228] | 69.7% | 99.1% |
| 20 sessions | [0.644, 3.029] | 72.8% | 99.5% |
| 63 sessions | [0.787, 3.021] | 73.0% | 99.95% |

The HAC-20 annualized Sharpe estimate was 2.197; the IID-moment PSR probability
against a 1.5 threshold was 68.2%. These are conditional summaries of the same
reused 502-session history, after a broad strategy search. The intervals
include Sharpes below 1.5 and do not account for the undocumented full trial
matrix, so they are not evidence of future profitability.

At $1M starting capital, the no-extra-delay baseline's 1,400 modeled orders
were a median 0.365% of trailing dollar ADV, with a 95th percentile of 1.137%
and maximum 2.198%. At $5M, the 95th percentile was 5.684% and maximum 10.988%.
These compare order notional with whole-day ADV; they do not estimate the
open-auction share, spread, market impact, or available borrow. Smaller
capital has lower modeled participation, but that does not resolve signal or
fill uncertainty.

## Artifacts and reproduction

- Frozen 5 bp baseline: [`side_short_only_split_proxy_price1_adv50m_frozen_fold1_5bp.json`](side_short_only_split_proxy_price1_adv50m_frozen_fold1_5bp.json), its fold grid, daily return series, and position audit.
- 25 bp validation-selected comparison: [`side_short_only_split_proxy_price1_adv50m_frozen_fold1_25bp.json`](side_short_only_split_proxy_price1_adv50m_frozen_fold1_25bp.json), its fold grid, daily return series, and position audit.
- Side-aware cost and latency replay: [`factor_price1_adv50m_execution_stress.json`](factor_price1_adv50m_execution_stress.json) and matching `_daily.csv`.
- Non-Rule-201 side-aware replay statistics: [`factor_price1_adv50m_statistical_evidence.json`](factor_price1_adv50m_statistical_evidence.json).
- Rule 201-proxy 10 bp bootstrap, HAC, and PSR statistics: [`rule201_vol_target_10bp_statistical_evidence.json`](rule201_vol_target_10bp_statistical_evidence.json).
- Position-level Rule 201 and direct cost replays: [`frozen_short_factor_price1_adv50m_rule201_proxy_stress.json`](frozen_short_factor_price1_adv50m_rule201_proxy_stress.json), matching daily returns, and [`frozen_short_factor_price1_adv50m_position_cost_stress.json`](frozen_short_factor_price1_adv50m_position_cost_stress.json).

Regenerate the 25 bp validation-selected comparison with:

```sh
python -m stockfish_homonym.train.day_trade_factor_walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price1_adv50m_frozen_fold1_25bp.json \
  --min-price 1 --max-price 10000 --min-dollar-adv 50000000 --adv-sessions 20 \
  --gross-exposure .75 --fee-bps 25 --borrow-apr .05 --side short_only \
  --freeze-first-fold-rule
```

The side-aware replay uses the 5 bp frozen baseline:

```sh
python -m stockfish_homonym.train.day_trade_factor_execution_stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price1_adv50m_frozen_fold1_5bp.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_price1_adv50m_execution_stress.json \
  --latency-sessions 0,1,2 --fee-bps-per-side 5,10,25 --borrow-apr 0.05,1
```

The side-aware execution replay is implemented in
`stockfish_homonym/train/day_trade_factor_execution_stress.py`. Its focused
tests cover short-only and long-only returns, existing long/short arithmetic,
borrow, delay alignment, and one-sided participation. This evidence remains
research-only; it does not establish a real-money-ready strategy or a
guaranteed positive return. The causal volatility-sizing follow-up is in the
[volatility-control study](volatility_control_research_report.md).
