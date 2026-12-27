# Adaptive risk sizing screen — 2026-12-27

## Decision

Rejected. A 15-setting adaptive risk grid was screened on the 2023-12-26 to
2024-12-23 validation segment. The best setting used a 42-session trailing
Sharpe gate: use a 50% annual-volatility target when the prior 42-session
Sharpe is positive, and a 10% target otherwise. It scored 1.868 validation
Sharpe. Applied once to the saved 502-session test stream, it scored **1.010
Sharpe**, +106.5% terminal return, and -41.4% maximum drawdown. The unsized
base stream scored 1.398 Sharpe, +295.2% return, and -61.6% drawdown.

The adaptive rule lowered drawdown but missed the requested 1.5 Sharpe target
by a wide margin. It also weakened in the second chronological 251-session
half: Sharpe was 1.343 in the first half and 0.659 in the second. The result
does not repair the deterioration in execution-aware performance.

## Statistical evidence

| Measure | Adaptive test result |
|---|---:|
| Sessions | 502 |
| Annualized Sharpe | 1.010 |
| HAC-20 Sharpe | 0.880 |
| Annualized volatility | 49.6% |
| Maximum drawdown | -41.4% |
| Five-session moving-block Sharpe interval | [-0.453, 2.954] |
| Bootstrap fraction with Sharpe at least 1.5 | 31.2% |
| IID-moment PSR for Sharpe at least 1.5 | 27.3% |
| Worst session | -34.1% |

These uncertainty summaries condition on this saved history. They do not
correct for trying 15 validation rules, prior reuse of the test interval,
future regime changes, or inaccurate cost and fill assumptions.

## Protocol and inputs

The base was the existing frozen 20-session range-reversal short-only factor
with four positions, a $5 price floor, $10 million 20-session ADV floor, no
reallocation, 25 bp per-side turnover cost, 5% annual borrow, and the daily
OHLC Rule 201 trigger proxy. Validation selected the adaptive parameters;
the saved test stream covered 2024-12-24 through 2026-12-24. Sizing decisions
use the prior 42 unscaled base-strategy daily returns, with validation returns
as causal warm-up.

Input hashes and all 15 validation candidates are recorded in
[`rule201_adaptive_risk_screen_20261227.json`](rule201_adaptive_risk_screen_20261227.json).
The per-session multipliers and risk-sized daily returns are in
[`rule201_adaptive_risk_screen_20261227_test_daily.csv`](rule201_adaptive_risk_screen_20261227_test_daily.csv).

The interval is a reused historical test set, not an untouched prospective
holdout. The underlying data also lacks historical index membership and
delisted names, NBBO fills, borrow/locate records, and calibrated impact.
This result is a rejected sizing diagnostic, not a trading recommendation.
