# SPY first-half-hour to final-half-hour hypothesis

## Hypothesis and protocol

Gao, Han, Li, and Zhou (2018) report that the market return through the first
half-hour predicts the final half-hour return for S&P 500 ETFs in their
1993–2013 sample ([paper and abstract](https://doi.org/10.1016/j.jfineco.2018.05.009)).
This is a direct current-data check of that hypothesis, not evidence transferred
from the older sample.

The signal is SPY's 09:30-to-10:00 return, measured from the previous regular
session close. At zero execution delay, the strategy enters at the 15:30 bar
open and exits at the 16:00 regular-session close; on early closes it uses the
last calendar-aligned 30-minute window. A one-bar delay enters at the final
15-minute bar open. Two bars of delay leave no time for the intended trade and
therefore stay flat. The close is an OHLC market-on-close proxy, not a confirmed
auction fill.

The data is Alpaca SIP one-minute bars resampled to 15 minutes from
2021-12-27 through 2026-12-30 (1,258 sessions). The split is chronological:
754 training sessions, 252 validation sessions, and a 252-session test from
2025-12-30 through 2026-12-30. This test year has appeared in other research in
the repository, so it is not a globally fresh holdout. Signals and strategy
settings were fixed before the test replay.

Both variants deploy 75% of the lower of current equity or $100,000. The
long-only variant holds cash on negative signals. The directional variant
shorts negative signals, keeps gross entry notional at or below 0.75x equity,
and charges one full session of 5% annualized borrow on short notional. Short
availability, broker margin rules, and forced-liquidation paths are not
modeled, so that directional variant is research-only.

## Test results

| Variant | Extra entry delay | Cost per side | Sharpe | Total return | Max drawdown | Annual turnover | 5-session bootstrap Sharpe 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long-or-cash | 0 bars | 1 bp | -1.87 | -3.22% | -3.73% | 205x | [-4.23, 0.18] |
| Long-or-cash | 0 bars | 5 bp | -6.19 | -10.86% | -10.86% | 205x | [-8.86, -3.88] |
| Long-or-cash | 0 bars | 10 bp | -10.17 | -19.58% | -19.58% | 205x | [-12.72, -7.64] |
| Long-or-cash | 1 bar | 1 bp | -2.88 | -3.83% | -4.22% | 205x | [-4.79, -1.04] |
| Directional | 0 bars | 1 bp | -3.63 | -7.72% | -7.72% | 377x | [-6.11, -1.45] |
| Directional | 0 bars | 5 bp | -10.46 | -20.63% | -20.63% | 377x | [-13.88, -7.67] |
| Directional | 0 bars | 10 bp | -18.97 | -34.26% | -34.26% | 377x | [-23.93, -14.85] |
| Directional | 1 bar | 1 bp | -5.20 | -8.86% | -9.04% | 377x | [-7.65, -2.99] |

All tested cost and delay combinations failed. Even the long-only rule at 1 bp
per side had a 3.8% bootstrap probability of a positive terminal return and
0.02% probability of Sharpe at least 1.5. The directional 1 bp result had a
0.06% bootstrap probability of positive terminal return and zero probability
of Sharpe at least 1.5. Costs from 10 to 50 bp made both variants worse.

This literature-based hypothesis is rejected for the tested current SPY
period. No strategy paper orders were sent.

## Reproduction and artifacts

```bash
stockfish-literature-intraday-momentum \
  --bars data/alpaca_sip_15m_pilot_2021-12-27_2026-12-30.csv.gz \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --output results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/literature_spy_first_halfhour_final_halfhour_directional_20261231.json \
  --capital 100000 --daily-entry-cap 100000 --exposure 0.75 --allow-short \
  --borrow-apr 0.05 --latency-bars 0,1,2 \
  --cost-bps-per-side 1,5,10,25,50
```

The long-only and directional JSON files contain metrics for train, validation,
and test, plus daily test returns. The Python implementation is
`stockfish_homonym/train/literature_intraday_momentum.py`.
