# Causal volatility control for the frozen short factor

## Result

A lagged volatility target reduced portfolio volatility and drawdown while
keeping the point estimate above 1.5 in both reused test folds under the
10 bp-per-side, 5% borrow, zero-extra-delay Rule 201 OHLC-proxy case. The
illustrative 25% target with a 20-session lookback moved annualized volatility
from 44.4% to 26.1%, maximum drawdown from -31.9% to -19.9%, and Sharpe from
1.822 to 1.846; fold Sharpes were 1.594 and 2.152. This improves the risk
profile in that scenario, but does not pass the full robustness or real-money
readiness gate: 25 bp costs, 100% borrow, and an additional stale session all
put Sharpe below 1.5, and the bootstrap intervals remain broad.

## Data and sizing rule

The input is the frozen short-only intraday-reversal factor's daily PnL after
the daily-OHLC Rule 201 trigger proxy, at 10 bp per-side cost and 5% annual
borrow. The base rule shorts the prior session's four largest intraday-return
names when the SPY 50-session gate passes, uses 75% gross exposure, enters at
the next open, and exits at the same session's close. The current roster is
applied historically to Yahoo adjusted daily bars; reverse-split actions are
an incomplete retrospective proxy.

At session `t`, the sizing multiplier is
`min(1, 25% / (sqrt(252) * sample_std(base returns[t-20:t])))`. It uses only
the previous 20 completed returns; the first 20 sessions use the base size.
The multiplier never increases exposure above the base position. It scales
position PnL, transaction costs, and modeled borrow linearly. That is a causal
daily sizing rule, but the effective cost is not a measured fill and the model
does not include size-dependent spread or market impact.

The target and lookback grid below was evaluated after the same 502-session
market history had already been used for broad strategy research. These are
exploratory risk diagnostics, not a clean holdout. Literature is mixed:
[Moreira and Muir (2017)](https://doi.org/10.1111/jofi.12513) report improved
risk-adjusted results for volatility-managed factor portfolios, while
[Cederburg et al. (2020)](https://www.sciencedirect.com/science/article/pii/S0304405X2030132X)
find no systematic Sharpe improvement across a broader set of strategies.

## Full risk-target grid

All rows use the same Rule 201-proxy, 10 bp, 5% borrow, zero-extra-delay return
stream. Each target scales the frozen 75%-gross portfolio down when prior
realized volatility exceeds the target.

| Target / lookback | Mean size multiplier | Annualized volatility | Sharpe | Fold Sharpes | Max drawdown | Return |
|---|---:|---:|---:|---:|---:|---:|
| 20% / 20 sessions | 0.568 | 22.05% | 1.823 | 1.544, 2.186 | -17.36% | +112.1% |
| 25% / 20 sessions | 0.658 | 26.08% | 1.846 | 1.594, 2.152 | -19.91% | +143.7% |
| 30% / 20 sessions | 0.741 | 29.87% | 1.887 | 1.696, 2.111 | -21.82% | +181.0% |
| 35% / 20 sessions | 0.808 | 33.38% | 1.919 | 1.801, 2.057 | -23.67% | +220.3% |
| 20% / 63 sessions | 0.555 | 22.84% | 1.899 | 2.151, 1.609 | -16.08% | +125.1% |
| 25% / 63 sessions | 0.655 | 26.84% | 1.922 | 2.191, 1.609 | -19.79% | +160.0% |
| 30% / 63 sessions | 0.736 | 30.59% | 1.906 | 2.166, 1.609 | -23.37% | +190.8% |
| 35% / 63 sessions | 0.809 | 34.29% | 1.872 | 2.115, 1.603 | -26.84% | +219.1% |

This demonstrates that the target can lower return volatility in this sample
without mechanically dividing the Sharpe by the multiplier. It does not show
that the edge is independent of the factor search or will continue live.

## Cost, borrow, and latency checks

The 25% / 20-session overlay was then applied to other frozen Rule 201-proxy
return streams. The risk multiplier was recomputed causally from each stream's
own preceding base returns.

| Per-side cost | Borrow APR | Extra stale sessions | Base Sharpe | Risk-targeted Sharpe | Risk-targeted fold Sharpes | Targeted volatility | Targeted max drawdown |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 bp | 5% | 0 | 1.822 | 1.846 | 1.594, 2.152 | 26.08% | -19.91% |
| 25 bp | 5% | 0 | 1.001 | 1.048 | 0.769, 1.384 | 26.04% | -21.31% |
| 5 bp | 100% | 0 | 1.062 | 1.107 | 0.830, 1.441 | 26.00% | -21.20% |
| 5 bp | 5% | 1 | -0.447 | -0.772 | -1.330, -0.026 | 31.30% | -56.20% |
| 5 bp | 5% | 2 | 1.198 | 1.071 | 0.183, 2.059 | 24.90% | -25.40% |

Volatility targeting reduces the losses' dollar size but does not repair a
weaker or stale signal. In particular, it does not make the candidate
insensitive to borrow, cost, or latency assumptions.

## Dependence-aware uncertainty

For the 25% / 20-session overlay, 10,000 moving-block bootstrap draws produced
these intervals from the same 502 sessions:

| Block length | 95% Sharpe interval | Bootstrap share with Sharpe ≥ 1.5 | Share with positive terminal return |
|---:|---:|---:|---:|
| 5 sessions | [0.534, 3.305] | 72.4% | 99.3% |
| 20 sessions | [0.574, 3.140] | 72.0% | 99.6% |
| 63 sessions | [0.711, 3.111] | 70.4% | 99.9% |

HAC-20 Sharpe was 2.072 and IID-moment PSR against Sharpe 1.5 was 68.5%. These
summaries are conditional on the reused history and do not correct for the
many strategy and risk-parameter choices already examined. They do not
establish 100% confidence or future positive returns.

## Intraday short-loss tail

Daily volatility targeting is not an intraday stop. To show the remaining tail,
each accepted short's `high / open - 1` was multiplied by its saved portfolio
weight, then summed by day. This treats each stock's individual high as if all
those highs occurred simultaneously, so it is a conservative stress proxy,
not a realized portfolio path. After the Rule 201 OHLC proxy rejected 103 of
1,400 saved positions, the per-day aggregate adverse-excursion distribution
changed as follows:

| Measure | Base position size | 25% / 20-session sizing |
|---|---:|---:|
| Median | 2.33% | 1.19% |
| 95th percentile | 9.53% | 5.49% |
| 99th percentile | 15.50% | 9.43% |
| Maximum | 29.88% | 13.99% |

The overlay cuts this adverse-excursion proxy, but the maximum still represents
a large one-day account risk. Daily OHLC bars cannot say whether the separate
highs overlapped in time or whether a stop would have filled at its trigger.
The [SEC Rule 201 FAQs](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7)
also show why a daily low is not enough to determine whether a short could
execute: the price test is tied to the current national best bid and has
exceptions.

## Readiness decision and artifacts

This is a lower-volatility backtest variant, not a real-money-ready strategy.
The principal unresolved gates are a point-in-time survivor-free universe,
complete corporate actions, NBBO/auction-level fills, measured borrow and
locate availability, short recalls, intraday margin and stop execution, and a
prospective paper period that starts after this rule is frozen. Current
historical test dates are not a fresh holdout.

- Risk sizing implementation: `stockfish_homonym/train/frozen_portfolio_risk_sizing.py`.
- Focused tests: `tests/test_frozen_portfolio_risk_sizing.py`.
- Full 10 bp risk-target grid: [`rule201_vol_target_10bp.json`](rule201_vol_target_10bp.json) and daily multipliers and returns.
- 25 bp cost stress: [`rule201_vol_target_25bp.json`](rule201_vol_target_25bp.json).
- 100% borrow stress: [`rule201_vol_target_borrow100.json`](rule201_vol_target_borrow100.json).
- One- and two-session staleness: [`rule201_vol_target_lag1.json`](rule201_vol_target_lag1.json) and [`rule201_vol_target_lag2.json`](rule201_vol_target_lag2.json).
- Block bootstrap, HAC, PSR, and fold metrics: [`rule201_vol_target_10bp_statistical_evidence.json`](rule201_vol_target_10bp_statistical_evidence.json).

Recreate the Rule 201-proxy 10 bp grid and the intraday adverse-excursion
stress with:

```sh
python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/frozen_short_factor_price1_adv50m_rule201_proxy_stress_daily.csv \
  --filter lag_sessions=0 --filter fee_bps_per_side=10 --filter borrow_apr=0.05 \
  --lookback-days 20,63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price1_adv50m_frozen_fold1_5bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/rule201_vol_target_10bp.json
```
