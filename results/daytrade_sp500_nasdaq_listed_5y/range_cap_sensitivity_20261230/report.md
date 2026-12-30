# Trailing-range risk-cap sensitivity — 2026-12-30

## Protocol

This screen tested whether excluding securities with unusually wide trailing
20-session ranges makes the existing daily cross-sectional selector more
robust. It did not search for a threshold after inspecting test returns: the
two fixed ceilings were 2.5% and 5.0% mean daily range, both paired with 10
and 25 bp per-side costs. The selector searched its existing 10 factors,
ranking direction, basket size, and SPY trend gate on fold-one validation;
that selected rule was frozen across both subsequent 251-session test folds.

All runs used the five-year Yahoo adjusted OHLCV panel through 2026-12-24,
the current 3,757-symbol common-stock roster, a $5 price floor, $100 million
20-session ADV floor, 5% annual short-borrow assumption, 75% gross exposure,
one additional stale session, and the daily Rule 201 OHLC proxy. The 75%
gross target is below the enforced 1x equity limit. These dates have appeared
in other research variants, so this is a development screen, not a fresh
independent holdout.

## Results

| Max 20-session mean range | Cost / side | Fold 1 Sharpe | Fold 2 Sharpe | Combined Sharpe | Combined return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5% | 10 bp | -5.20 | -3.16 | -4.09 | -39.5% | -40.0% | [-5.50, -2.72] |
| 2.5% | 25 bp | -11.67 | -8.23 | -9.80 | -72.5% | -72.5% | [-11.35, -8.33] |
| 5.0% | 10 bp | -2.94 | -3.43 | -3.19 | -46.9% | -48.4% | [-4.62, -1.79] |
| 5.0% | 25 bp | -6.71 | -4.03 | -5.21 | -70.4% | -70.4% | [-6.75, -3.71] |

Every frozen test fold lost money. The selected fold-one validation Sharpes
were also negative for all four scenarios. The bootstrap intervals are below
zero, so these range caps are rejected as strategy improvements and do not
support a paper strategy run.

## Reproduction

Example for the 5% ceiling at 10 bp per side:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --min-dollar-adv 100000000 --max-range-mean20 0.05 \
  --fee-bps 10 --borrow-apr 0.05 --gross-exposure 0.75 \
  --side long_short --latency-sessions 1 --freeze-first-fold-rule \
  --output results/daytrade_sp500_nasdaq_listed_5y/range_cap_sensitivity_20261230/range005_fee10bp.json
```

Each scenario's JSON, validation grid, daily returns, and position log are in
this directory. The matching code filter is
`stockfish_homonym/train/day_trade_factor_walkforward.py`.
