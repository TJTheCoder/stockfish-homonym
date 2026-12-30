# $100,000 daily deployment cap replay

## Scope

This replay limits total gross entry notional across all positions to $100,000
per session. It is a portfolio deployment limit, independent of account equity.
The historical $10M/$50M/$100M figures used elsewhere in the research are
minimum average-dollar-volume screens for stock selection; they are not
recommended capital amounts.

The saved candidate is a fixed cross-sectional range-reversal rule, not a
trained RL policy. This replay measures its account sizing and cost sensitivity
as a baseline for a discretionary workflow; it does not claim that the
discretionary alert and review workflow is complete.

The replay freezes the 502-session position log from
`range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/` (2024-12-24
through 2026-12-24). Each signal comes from information available before the
fill session; the saved strategy enters at the next session open and exits at
the close. There is no retraining, rule reselection, or intraday quote-based
fill simulation here. Whole shares are rounded down, odd lots are permitted,
and the account return compounds between sessions. The saved position roster
and adjusted-price basis are inherited unchanged.

The 5 bp run reconciles to the saved continuous-share daily series within
`8.7e-18` maximum absolute daily-return difference. The 10 bp and 25 bp runs
are fee-only repricings of those same frozen positions, each reconciled to a
separately rebuilt reference stream with zero difference. Those cost cases do
not reselect a strategy at each fee level. Each bootstrap uses 10,000 circular
five-session resamples of this same 502-session path; it does not represent
independent market periods or account for the strategy search that preceded
this replay.

## Results with a $100,000 entry cap

| Starting account | Fee per side | Sharpe | Total return | Max drawdown | 95% five-session bootstrap Sharpe interval | Orders filled | Max realized session entry |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $1,000 | 5 bp | 1.85 | +24.5% | -4.9% | [0.30, 3.58] | 23.1% | $288 |
| $5,000 | 5 bp | 2.35 | +57.8% | -7.1% | [0.87, 3.93] | 65.8% | $4,372 |
| $10,000 | 5 bp | 2.27 | +61.5% | -7.7% | [0.79, 3.82] | 83.5% | $10,605 |
| $25,000 | 5 bp | 2.38 | +72.5% | -8.5% | [0.91, 3.90] | 94.3% | $31,517 |
| $50,000 | 5 bp | 2.69 | +88.9% | -8.6% | [1.25, 4.21] | 97.2% | $71,830 |
| $100,000 | 5 bp | 2.89 | +94.0% | -7.5% | [1.44, 4.39] | 97.8% | $98,760 |
| $250,000 | 5 bp | 2.58 | +42.2% | -5.0% | [1.13, 4.11] | 98.0% | $99,188 |
| $999,000 | 5 bp | 2.52 | +10.6% | -1.4% | [1.07, 4.05] | 98.0% | $99,188 |

The hard cap bound on 150 of 502 sessions for a $100,000 account and all 502
sessions for accounts of $250,000 and above. The maximum planned entry
notional is $99,999.9999999 to preserve the configured ceiling against
floating-point rounding; whole-share realized notional stays below it.

## Fee sensitivity

These rows use the same frozen signals, position roster, fills, 5% annualized
short borrow assumption, and $100,000 cap. Only per-side fees change.

| Starting account | Fee per side | Sharpe | Total return | Max drawdown | 95% five-session bootstrap Sharpe interval | Max realized session entry |
|---:|---:|---:|---:|---:|---:|---:|
| $10,000 | 10 bp | 1.29 | +30.3% | -8.6% | [-0.22, 2.86] | $8,284 |
| $50,000 | 10 bp | 1.55 | +43.1% | -9.7% | [0.11, 3.06] | $53,896 |
| $100,000 | 10 bp | 1.66 | +47.6% | -9.3% | [0.22, 3.15] | $98,700 |
| $250,000 | 10 bp | 1.44 | +23.1% | -6.0% | [0.01, 2.98] | $99,188 |
| $999,000 | 10 bp | 1.39 | +5.8% | -1.7% | [-0.06, 2.87] | $99,188 |
| $10,000 | 25 bp | -1.50 | -27.8% | -27.8% | [-3.01, -0.05] | $5,170 |
| $50,000 | 25 bp | -1.90 | -37.3% | -37.5% | [-3.38, -0.46] | $31,539 |
| $100,000 | 25 bp | -1.82 | -36.9% | -37.1% | [-3.27, -0.37] | $64,445 |
| $250,000 | 25 bp | -2.03 | -34.0% | -34.2% | [-3.45, -0.63] | $99,188 |
| $999,000 | 25 bp | -2.03 | -8.6% | -8.6% | [-3.44, -0.63] | $99,188 |

## Interpretation and open work

The 5 bp replay clears a 1.5 point Sharpe for several account sizes, but its
bootstrap lower bounds remain below 1.5. At 10 bp per side the $10,000 account
falls below 1.5, and at 25 bp per side every tested account loses money. These
are daily OHLC proxy results, not executed trades or proof of a repeatable
edge. The 25 bp case is a useful warning about transaction-cost sensitivity;
it does not establish that live costs will equal exactly 25 bp.

Still absent are observed bid/ask spreads and fills, market impact, historical
short locate availability and borrow fees by symbol, rejects and partial
fills, intraday halts and price bands, and a genuinely untouched market
period. The universe is based on current listings and thus has survivorship
bias. The signal and execution cadence are daily open-to-close; this is not a
validated intraday discretionary alert system yet. A practical next version
should show a human an entry/exit slate with a hard combined $100,000 gross
notional check, then compare paper fills against contemporaneous quotes before
any live routing is considered.

Alpaca quote replay is the next available free-data validation path in this
repository. It requires the user's own `APCA_API_KEY_ID` and
`APCA_API_SECRET_KEY` environment variables; keys are not embedded in the
repository. Without them this report does not claim quote-level validation.

## Artifacts and reproduction

- `share_stress.json` and `share_stress_daily.csv`: 5 bp capped replay.
- `fee10bp_share_stress.json` and `_daily.csv`: 10 bp capped replay.
- `fee25bp_share_stress.json` and `_daily.csv`: 25 bp capped replay.
- `fee10bp_daily.csv` and `fee25bp_daily.csv`: fee-specific reference return streams.

The 5 bp run can be reproduced with:

```bash
stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_daily.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/capital_cap_100k_20261230/share_stress.json \
  --capital-levels 1000,5000,10000,25000,50000,100000,250000,500000,999000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --replicates 10000 --seed 20261230 \
  --max-gross-entry-notional-usd 100000
```

Input SHA-256 hashes and continuous-return reconciliation are recorded in each
JSON output. The Python implementation is
`stockfish_homonym/train/small_account_share_stress.py`.
