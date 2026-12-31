# Same-time-of-day intraday momentum pilot

## Hypothesis and setup

Heston, Korajczyk, and Sadka (2010) report cross-sectional continuation at
half-hour intervals recurring at the same time of day, with a pattern lasting
at least 40 trading days. They also attribute very short-horizon reversal to
temporary liquidity imbalance and bid-ask bounce. This pilot tests a related
rule using the mean return in the same 30-minute slot over the previous 20 or
40 sessions; the paper's older-sample results are not treated as evidence for
this current test ([paper](https://doi.org/10.1111/j.1540-6261.2010.01573.x)).

The source is the five-year 15-minute Alpaca SIP pilot panel, locally
aggregated from one-minute bars and filtered by the official market calendar.
It contains 14 current common-stock names over 1,258 sessions from 2021-12-27
through 2026-12-30. The current roster is applied historically. Incomplete
30-minute slots are excluded.

The predeclared validation grid contains 208 rules: 13 time-of-day slots,
20- or 40-session signal histories, momentum or reversal ranking, top four or
eight names, and zero or one 15-minute entry delay. It uses a $100,000 starting
account and daily entry cap, 75% exposure, whole shares, long-only positions,
a $5 price floor, $10 million 20-session ADV floor, and 5 bp per-side costs.
The 503 earlier sessions warm up the signals. The validation window is
2023-12-27 through 2024-12-24 (251 sessions); the later 504-session block is
2024-12-26 through 2026-12-30.

## Validation result

The best validation rule was 09:30 ET slot momentum over 20 prior sessions,
top four names, with no added delay. It lost 12.07%, with Sharpe -1.84 and
maximum drawdown -12.46%; annual turnover was 375.9x. Its moving five-session
bootstrap Sharpe interval was [-3.53, -0.25], and the bootstrap probability
that terminal return was positive was 1.05%.

The joint five-session bootstrap across all 208 candidates gave an adjusted
p-value of 1.00; its 95th-percentile zero-mean null maximum Sharpe was 3.62.
The rule failed the required validation Sharpe of 1.5, nonnegative bootstrap
lower bound, and adjusted p-value of at most 0.05. The final test window was
not replayed. No paper orders were sent.

## Reproduction

```bash
stockfish-intraday-slot-momentum \
  --bars data/alpaca_sip_15m_pilot_2021-12-27_2026-12-30.csv.gz \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --output results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/intraday_slot_momentum_sip_pilot_20261231.json \
  --capital 100000 --daily-entry-cap 100000 --exposure 0.75 \
  --min-price 5 --min-dollar-adv 10000000 --adv-sessions 20 \
  --selection-fee-bps 5 --min-validation-sharpe 1.5 \
  --min-validation-bootstrap-lower 0 --max-validation-adjusted-p 0.05 \
  --validation-bootstrap-replicates 2000
```

The JSON records source and calendar hashes, the selected rule, bootstrap
evidence, and the gate decision. The validation grid is saved alongside it.
SIP bars do not contain executable NBBO prices; fixed fees do not measure
spread or market impact. These pilot results do not establish broad-universe
performance.
