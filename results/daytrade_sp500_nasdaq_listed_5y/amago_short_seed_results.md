# AMAGO short-side seed results

## Protocol

Each run trains the vendored AMAGO manager on the first 40% of the daily panel,
selects a checkpoint on the following 20%, and evaluates the final 40% once.
Runs use 30 epochs, one actor, four selected names, and 75% short exposure.
The simulator observes the signal close, shorts at the next session open, and
covers at that session close. It charges 5 bp per side and 5% annualized borrow
on short notional, with a $5–$10,000 adjusted-price screen and a $10M
20-session average-dollar-volume screen.

The source file spans 2021-12-27 through 2026-12-24 and contains 5,035,907
daily rows. Its SHA256 is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

Seeds 67–69 used the full current Nasdaq-listed directory plus current S&P 500
members (5,910 symbols in the model), which includes ETFs, warrants, units, and
other non-common securities. They are exploratory runs and do not represent a
common-stock-only universe. Seed 70 uses the saved common-stock roster: 3,757
tickers in the roster file, 3,756 matched stocks in the panel (3,943,650
filtered rows), plus SPY as the benchmark. The roster SHA256 is
`3cd816211049852f0bd481b973eae574f4c404174f9a4574cbb260fa2badaa8b`.
Both rosters are current membership applied historically and have survivorship
bias.

## Exploratory full-listed AMAGO runs

| Seed | Test sessions | Test Sharpe | Fold 1 Sharpe | Fold 2 Sharpe | Return | Max drawdown | 5-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 67 | 502 | -0.80 | -2.21 | 0.30 | -45.2% | -57.0% | [-2.01, 0.54] |
| 68 | 502 | 0.03 | 0.37 | -0.80 | -27.2% | -62.6% | [-0.93, 1.58] |
| 69 | 502 | 0.22 | 0.97 | -0.80 | 3.8% | -33.3% | [-1.08, 1.56] |

Seed 67 validation Sharpe was 0.53; seed 68 selected a checkpoint at 1.06
validation Sharpe; seed 69 selected one at 0.15. None of the three reached 1.5
on the full holdout. Seed 68's 25-bp fee result was -1.51 Sharpe. Seed 69's
10-bp and 25-bp fee Sharpes were -0.36 and -2.11; only 19.1% of its rolling
63-session windows reached 1.5.

## Common-stock-only AMAGO runs

| Seed | Test sessions | Test Sharpe | Fold 1 Sharpe | Fold 2 Sharpe | Return | Max drawdown | 5-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 70 | 502 | 1.70 | 1.62 | 2.00 | 463.2% | -53.9% | [0.32, 3.50] |
| 71 | 502 | -1.12 | -1.29 | -0.91 | -41.4% | -43.6% | [-2.27, 0.04] |
| 72 | 502 | 0.16 | 0.45 | -0.25 | -2.5% | -48.2% | [-1.06, 1.56] |

Seed 70 is the first run using only the saved common-stock roster. Its
validation-selected checkpoint scored 1.09 Sharpe, with 53.7% return and
-33.9% drawdown. On the two-year test, 55.5% of the rolling 63-session windows
reached 1.5. This is a positive point estimate, but its bootstrap lower bound
is 0.32, its test drawdown is -53.9%, and its Sharpe falls to 0.91 at 10 bp and
0.38 at 25 bp per side. The fixed 60-session close-momentum comparator scored
2.25 with a -42.9% drawdown and bootstrap interval [1.00, 3.84]. Seed 71's
validation winner scored 1.35, but its test Sharpe was -1.12; both test folds
were negative, and its 10-bp and 25-bp fee Sharpes were -1.98 and -4.56. Only
0.2% of its rolling 63-session windows reached 1.5. Seed 72 selected a
checkpoint at 0.48 validation Sharpe; test Sharpe was 0.16, its folds were 0.45
and -0.25, and its 10-bp and 25-bp fee Sharpes were -0.35 and -1.33. Only
22.0% of its rolling 63-session windows reached 1.5. Across the three
common-stock seeds, the test Sharpes were 1.70, -1.12, and 0.16 (mean 0.25);
one of three cleared 1.5 at the base 5-bp cost. The results do not show a
consistent, cost-robust 1.5+ edge.

## Limits of the simulation

The daily OHLC replay has no quote-level spread or market-impact model, live
order latency, broker-specific borrow availability or locate fees, forced
buy-ins, halts, taxes, or point-in-time membership history. It uses vendor-
adjusted OHLCV without independently reconstructing point-in-time corporate
actions and volumes; reverse-split histories may affect the price and ADV
screens. The result therefore describes this historical simulation only. In
live US short selling,
the executing broker must satisfy Regulation SHO locate requirements before
effecting a short sale; the model has no borrow feed or broker integration
([SEC Regulation SHO investor guidance](https://www.sec.gov/investor/pubs/regsho.htm)).

## Artifacts

`amago_short_seed67/`, `amago_short_seed68/`, and `amago_short_seed69/` contain
the full-listed run metrics, configs, validation scores, daily returns,
selection audits, and intraday action records. Seed 67 also has its selected
policy weights. `amago_common_seed70/` contains the common-stock run's selected
policy, full metrics, daily returns, validation scores, and action audit. The
`amago_common_seed71/` and `amago_common_seed72/` contain their metrics, configs,
validation scores, daily returns, and action audits. Each `metrics.json` records
the source-data hash, filter manifest, fee sensitivity, and bootstrap summary.
