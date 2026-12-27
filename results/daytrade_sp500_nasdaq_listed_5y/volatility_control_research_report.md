# Causal volatility control for the frozen short factor

> **Correction notice (2026-12-26):** The split-aware strategy replays in this
> report used a double-adjusted dollar-ADV proxy and are superseded. See
> [the correction record](split_proxy_adv_correction.md).

## Result

A lagged volatility target reduced portfolio volatility and drawdown while
keeping the point estimate above 1.5 in both reused test folds under the
10 bp-per-side, 5% borrow, zero-extra-delay Rule 201 OHLC-proxy case. The
illustrative 25% target with a 20-session lookback moved annualized volatility
from 44.3% to 24.9%, maximum drawdown from -31.9% to -19.9%, and Sharpe from
1.840 to 1.817; fold Sharpes were 1.509 and 2.152. This improves the risk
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
the previous 20 completed returns. The first test session is initialized with
the 251-session fold-one validation return series under the same frozen rule,
Rule 201 OHLC proxy, 10 bp fee, and 5% borrow assumptions; later multipliers
use completed test-session returns. The rule itself was selected on that
validation window, so this is a causal estimator warm-up but not an independent
validation sample.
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
| 20% / 20 sessions | 0.541 | 20.60% | 1.797 | 1.444, 2.186 | -17.36% | +100.3% |
| 25% / 20 sessions | 0.635 | 24.94% | 1.817 | 1.509, 2.152 | -19.91% | +131.8% |
| 30% / 20 sessions | 0.721 | 28.96% | 1.861 | 1.630, 2.111 | -21.82% | +169.0% |
| 35% / 20 sessions | 0.791 | 32.65% | 1.898 | 1.750, 2.057 | -23.67% | +208.7% |
| 20% / 63 sessions | 0.478 | 20.14% | 1.897 | 2.151, 1.609 | -16.08% | +105.5% |
| 25% / 63 sessions | 0.591 | 24.77% | 1.907 | 2.174, 1.609 | -19.79% | +141.0% |
| 30% / 63 sessions | 0.685 | 28.99% | 1.890 | 2.148, 1.609 | -23.37% | +173.7% |
| 35% / 63 sessions | 0.769 | 33.07% | 1.859 | 2.101, 1.603 | -26.84% | +204.9% |

This demonstrates that the target can lower return volatility in this sample
without mechanically dividing the Sharpe by the multiplier. It does not show
that the edge is independent of the factor search or will continue live.

## Cost, borrow, and latency checks

The 25% / 20-session overlay was then applied to other frozen Rule 201-proxy
return streams. The risk multiplier was recomputed causally from each stream's
own preceding base returns.

| Per-side cost | Borrow APR | Extra stale sessions | Base Sharpe | Risk-targeted Sharpe | Risk-targeted fold Sharpes | Targeted volatility | Targeted max drawdown |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 bp | 5% | 0 | 1.840 | 1.817 | 1.509, 2.152 | 24.94% | -19.91% |
| 25 bp | 5% | 0 | 1.018 | 1.007 | 0.662, 1.384 | 24.92% | -21.31% |
| 5 bp | 100% | 0 | 1.079 | 1.067 | 0.726, 1.441 | 24.91% | -21.19% |
| 5 bp | 5% | 1 | -0.447 | -0.717 | -1.332, -0.026 | 27.72% | -52.41% |
| 5 bp | 5% | 2 | 1.198 | 1.000 | 0.012, 2.059 | 24.40% | -25.40% |

Volatility targeting reduces the losses' dollar size but does not repair a
weaker or stale signal. In particular, it does not make the candidate
insensitive to borrow, cost, or latency assumptions.

## Dependence-aware uncertainty

For the 25% / 20-session overlay, 10,000 moving-block bootstrap draws produced
these intervals from the same 502 sessions:

| Block length | 95% Sharpe interval | Bootstrap share with Sharpe ≥ 1.5 | Share with positive terminal return |
|---:|---:|---:|---:|
| 5 sessions | [0.463, 3.238] | 68.9% | 99.3% |
| 20 sessions | [0.528, 3.115] | 69.9% | 99.5% |
| 63 sessions | [0.694, 3.101] | 69.5% | 99.9% |

HAC-20 Sharpe was 1.994 and IID-moment PSR against Sharpe 1.5 was 67.1%. These
summaries are conditional on the reused history and do not correct for the
many strategy and risk-parameter choices already examined. They do not
establish 100% confidence or future positive returns.

## Intraday short-loss tail

Daily volatility targeting is not an intraday stop. To show the remaining tail,
each accepted short's `high / open - 1` was multiplied by its saved portfolio
weight, then summed by day. This treats each stock's individual high as if all
those highs occurred simultaneously, so it is a conservative stress proxy,
not a realized portfolio path. After the Rule 201 OHLC proxy rejected 104 of
1,400 saved positions, the per-day aggregate adverse-excursion distribution
changed as follows:

| Measure | Base position size | 25% / 20-session sizing |
|---|---:|---:|
| Median | 2.33% | 1.17% |
| 95th percentile | 9.36% | 5.07% |
| 99th percentile | 15.50% | 9.31% |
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
- Exact fold-one validation warm-ups for 10 bp, 25 bp, 100% borrow, and one- and two-session stale signals: the `rule201_validation_warmup_*.csv` files.

Recreate the Rule 201-proxy 10 bp grid and the intraday adverse-excursion
stress with:

```sh
python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/frozen_short_factor_price1_adv50m_rule201_proxy_stress_daily.csv \
  --filter lag_sessions=0 --filter fee_bps_per_side=10 --filter borrow_apr=0.05 \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/rule201_validation_warmup_10bp_borrow5_lag0.csv \
  --lookback-days 20,63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price1_adv50m_frozen_fold1_5bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/rule201_vol_target_10bp.json
```

Warm-up returns are generated by rerunning the same frozen fold-one selection
with `day_trade_factor_walkforward.py` and adding
`--validation-warmup-output <path> --validation-warmup-fee-bps 10`. Use matching
fee, borrow, and latency overrides for the other stress files. The risk-sizing
tool records SHA-256 hashes for the return, warm-up, position, and bar inputs;
when bars are supplied, it verifies that warm-up dates are a contiguous run of
market sessions immediately before the first test date.
