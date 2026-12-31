# Daily factor replication on Alpaca SIP pilot bars

## Data and protocol

The source is the five-year, 15-minute Alpaca SIP pilot panel from
2021-12-27 through 2026-12-30. Official calendar session bars were aggregated
from the first in-session open, session high and low, final in-session close,
and summed volume. The panel has 1,258 sessions and 15 symbols: the 14-name
pilot roster plus SPY for the market gate. The roster is current and applied
historically.

The strategy uses prior-session daily factors, enters at the next session
open, and exits at that session's final bar close. It is long-only, uses 75%
gross exposure, and charges 5 basis points per side. Liquidity eligibility
requires a $5 adjusted-price floor and $10 million 20-session average dollar
volume. No additional stale-session delay is applied.

One 240-rule grid was selected on the 2023-12-27 through 2024-12-24 validation
year, then frozen across both subsequent test years. The selected rule was
reversal of 20-session volume surge, top four names, with a 100-session SPY
moving-average gate. Its validation Sharpe was already negative at -0.256;
its five-session bootstrap Sharpe interval was [-2.36, 1.64]. The joint-block
bootstrap maximum-Sharpe p-value across all 240 candidates was 0.962, with a
95th-percentile zero-mean null maximum Sharpe of 2.69. It failed the
predeclared 1.5 validation Sharpe, nonnegative bootstrap lower bound, and 5%
selection-adjusted p-value gates. The repository's original walk-forward
runner still evaluated the frozen test rule before these gates were added, so
the test statistics below are exploratory and do not represent a candidate
that passed validation.

## Results

| Test window | Sessions | Return | Sharpe | Maximum drawdown | Annual turnover | Five-session bootstrap Sharpe 95% |
|---|---:|---:|---:|---:|---:|---:|
| 2024-12-26–2025-12-29 | 252 | -21.19% | -1.74 | -23.06% | 299.9x | [-3.69, 0.35] |
| 2025-12-30–2026-12-30 | 252 | -13.28% | -0.92 | -14.94% | 279.0x | [-2.72, 1.19] |
| Combined | 504 | -31.65% | -1.31 | -32.09% | 289.5x | [-2.71, 0.22] |

The combined bootstrap interval includes zero and is far below the 1.5 Sharpe
target. This 14-name pilot result rejects the selected rule. It does not
establish performance for the broad NASDAQ/S&P 500 universe.

The position audit decomposes the combined result: before transaction costs,
compounded return was -8.69% with Sharpe -0.26. The un-compounded sum of the
entry and exit fee contributions was 28.95 percentage points of starting
capital. Turnover therefore made the already weak signal materially worse.

## Reproduction

Aggregate the pilot bars to official-session bars:

```bash
stockfish-intraday-daily-aggregate \
  --bars data/alpaca_sip_15m_pilot_2021-12-27_2026-12-30.csv.gz \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --output data/alpaca_sip_daily_pilot_2021-12-27_2026-12-30.csv.gz
```

Then run the frozen validation selection and 5 bp replay:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/alpaca_sip_daily_pilot_2021-12-27_2026-12-30.csv.gz \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/alpaca_minute_pilot_symbols_20261231.txt \
  --output results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/daily_factor_sip_pilot_5bp_longonly_frozen.json \
  --min-price 5 --min-dollar-adv 10000000 --adv-sessions 20 \
  --gross-exposure 0.75 --fee-bps 5 --borrow-apr 0.05 \
  --side long_only --latency-sessions 0 --freeze-first-fold-rule
```

The JSON, validation grid, daily returns, and position audit are saved beside
this report. SIP bars and their OHLC prices do not provide quote-level fills;
5 bp per-side fees are assumptions, not measured spreads or market impact.
The selection-adjusted validation-only result is saved as
`daily_factor_sip_pilot_validation_gate.json`; its gated run wrote no test
returns, although the earlier exploratory run above already evaluated those
same dates.

The validation gate can be reproduced without evaluating a test window:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/alpaca_sip_daily_pilot_2021-12-27_2026-12-30.csv.gz \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/alpaca_minute_pilot_symbols_20261231.txt \
  --output results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/daily_factor_sip_pilot_validation_gate.json \
  --min-price 5 --min-dollar-adv 10000000 --adv-sessions 20 \
  --gross-exposure 0.75 --fee-bps 5 --side long_only \
  --freeze-first-fold-rule --min-validation-sharpe 1.5 \
  --min-validation-bootstrap-lower 0 --max-validation-adjusted-p 0.05 \
  --validation-bootstrap-replicates 2000
```
