# AMAGO short-side seed results

## Protocol

This run trains the vendored AMAGO manager on the first 40% of the daily panel,
selects a checkpoint on the following 20%, and evaluates the final 40% once.
Seed 67 used 30 epochs and 232 optimizer updates. The 5,910-symbol model
received causal daily features and selected four names for a 75% short sleeve.
The simulator observes the signal close, shorts at the next session open, and
covers at that session close. It charges 5 bp per side and 5% annualized borrow
on the short notional, with a $5–$10,000 adjusted-price screen and a $10M
20-session average-dollar-volume screen.

The source file spans 2021-12-27 through 2026-12-24 and contains 5,035,907
daily rows. Its SHA256 is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`. The
historical universe used for seed 67 was the full current Nasdaq-listed
directory plus current S&P 500 members, so it included ETFs, warrants, units,
and other non-common securities as well as stocks. It also has survivorship
bias. Seed 67 is exploratory and does not qualify as the requested
common-stock-only universe; subsequent runs will use the saved 3,757-name
common-stock roster.

## Held-out results

| Seed | Test sessions | Test Sharpe | Fold 1 Sharpe | Fold 2 Sharpe | Return | Max drawdown | 5-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 67 | 502 | -0.80 | -2.21 | 0.30 | -45.2% | -57.0% | [-2.01, 0.54] |
| 68 | 502 | 0.03 | 0.37 | -0.80 | -27.2% | -62.6% | [-0.93, 1.58] |
| 69 | 502 | 0.22 | 0.97 | -0.80 | 3.8% | -33.3% | [-1.08, 1.56] |

Validation selected the latest checkpoint at Sharpe 0.53, with a -21.0% maximum
drawdown and 10.4% return. Its held-out result is materially worse. The fixed
60-session close-momentum comparator on the same test dates scored 2.45 Sharpe,
with fold Sharpes 1.86 and 3.19, a 5-session bootstrap interval of [1.18, 4.04], a
-43.3% max drawdown, and 375.7 annualized turnover. Its uncertainty interval
crosses 1.5. That comparator is a useful reference, not independent
confirmation of an edge: it shares the same current-roster and vendor-data
limitations.

| Per-side fee | Test Sharpe | Return | Max drawdown |
|---:|---:|---:|---:|
| 5 bp | -0.80 | -45.2% | -57.0% |
| 10 bp | -1.39 | -62.4% | -65.8% |
| 25 bp | -3.18 | -87.9% | -88.0% |

Only 6.1% of the 440 rolling 63-session windows reached Sharpe 1.5. These
results do not meet the requested target for seed 67. Seed 68's validation
winner scored 1.06, but its test Sharpe was 0.03 and the two test folds had
Sharpes 0.37 and -0.80; its 25-bp fee result was -1.51. Neither exploratory
broad-list AMAGO seed clears the 1.5 target. Seed 69's best validation
checkpoint scored 0.15; test Sharpe was 0.22, with a -33.3% drawdown and only
19.1% of rolling 63-session windows at or above 1.5. At 10 and 25 bp per-side
fees its Sharpes were -0.36 and -2.11. This report will be updated with
held-out results from the common-stock-only AMAGO runs.

## Limits of the simulation

The daily OHLC replay has no quote-level spread or market-impact model, live
order latency, broker-specific borrow availability or locate fees, forced
buy-ins, halts, taxes, or point-in-time membership history. The reverse-split
handling is not a complete point-in-time corporate-action model. The result
therefore describes this historical simulation only. In live US short selling,
the executing broker must satisfy the Regulation SHO locate requirements before
effecting a short sale; the model has no borrow feed or broker integration
([SEC Regulation SHO investor guidance](https://www.sec.gov/investor/pubs/regsho.htm)).

## Artifacts

The `amago_short_seed67/` directory contains the selected policy, run
configuration, validation checkpoint scores, daily policy and baseline returns,
selection audits, and intraday action records. The `amago_short_seed68/`
and `amago_short_seed69/` directories contain their run configurations,
validation scores, daily returns, selection audits, and intraday action records.
Each `metrics.json` contains the full test metrics, bootstrap summary, fee
sensitivity, and data manifest.
