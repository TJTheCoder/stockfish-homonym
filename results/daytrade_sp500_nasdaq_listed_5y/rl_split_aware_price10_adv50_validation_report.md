# Split-aware RL $10 / $50M validation screen

> Status: rejected at validation. None of the ten seeds reaches Sharpe 1.5, and the later, repeatedly inspected test block was not evaluated for this batch.

## Protocol

This ten-seed batch used the 2021-12-27 through 2026-12-24 Yahoo auto-adjusted daily OHLCV panel and the current S&P 500 plus NASDAQ common-stock roster. Dated reverse-split factors correct the price eligibility screen; the $50 million trailing 20-session dollar ADV screen uses split-invariant close times adjusted volume. Each run used the same four-position short RL manager, 75% gross exposure, 5 bp modeled turnover cost, 5% annual borrow, daily-OHLC Rule 201 trigger/open-gap proxies, range prior scale 1, 20 epochs, and chronological 40%/20% train/validation fractions. Seeds 108–117 differ only by training seed.

Checkpoint selection and every metric below use the same 251-session validation block ending 2024-12-24. `signal_lag_sessions=0` means signals are formed from the completed prior session and evaluated at the next session open-to-close; no additional stale-session lag was applied. This is a daily-bar open-to-close simulation, not quote-level intraday execution. Validation checkpoint selection and repeated strategy search make the results selection-conditioned.

## Validation results

| Seed | Sharpe | Total return | Max drawdown | HAC-20 Sharpe | 5-session bootstrap 95% CI | P(Sharpe ≥ 1.5) | P(positive terminal) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 108 | -0.253 | -27.74% | -44.87% | -0.287 | [-1.688, 2.345] | 10.2% | 40.7% |
| 109 | -0.428 | -31.98% | -49.00% | -0.435 | [-1.961, 2.169] | 8.4% | 33.2% |
| 110 | -0.145 | -22.10% | -42.12% | -0.177 | [-1.498, 2.256] | 10.9% | 42.5% |
| 111 | -0.178 | -25.51% | -37.36% | -0.248 | [-1.591, 1.992] | 7.1% | 38.4% |
| 112 | -0.023 | -16.67% | -45.15% | -0.023 | [-1.452, 2.713] | 16.4% | 50.5% |
| 113 | 0.167 | -9.80% | -45.52% | 0.208 | [-1.435, 2.537] | 15.8% | 51.6% |
| 114 | 0.280 | -3.05% | -47.33% | 0.317 | [-1.421, 2.795] | 19.0% | 56.8% |
| 115 | 0.323 | -0.12% | -43.62% | 0.407 | [-1.236, 2.833] | 20.8% | 59.0% |
| 116 | -0.012 | -15.41% | -45.14% | -0.013 | [-1.574, 2.541] | 15.3% | 49.3% |
| 117 | -0.189 | -24.81% | -43.10% | -0.207 | [-1.697, 2.382] | 11.0% | 41.8% |

The mean selected Sharpe was -0.046 and the median was -0.084; three seeds had positive Sharpe, but all ten had negative terminal return. Mean terminal return was -17.72% and mean maximum drawdown was -44.32%. The 5-session moving-block bootstrap probability of Sharpe reaching 1.5 ranged from 7.1% to 20.8%, and all intervals were wide. These bootstrap figures are conditional on each validation-selected checkpoint and do not correct for the broader strategy search, so they are not estimates that future performance will match.

## Equal-weight seed ensemble

As a separate validation-only candidate, the ten selected policy return streams were combined with 10% of starting NAV allocated to each seed sleeve. The ensemble scored -0.040 Sharpe, -17.09% terminal return, -42.45% maximum drawdown, and -0.047 HAC-20 Sharpe; its worst day was -36.10%. Its five-session bootstrap 95% Sharpe interval was [-1.534, 2.512], with 14.1% probability of Sharpe reaching 1.5 and 46.8% probability of positive terminal return. Since every member checkpoint was selected on this same validation block, the ensemble is also selection-conditioned and provides no independent confirmation. Its daily series and statistical evidence are in the [ensemble archive](rl_split_aware_price10_adv50_validation_ensemble/).

All ten individual candidates and the ensemble were rejected before test replay. The individual configs, checkpoint scores, selected daily returns, decisions, data hashes, and statistical evidence are archived in the corresponding `rl_split_aware_price10_adv50_validation_seed108` through `...seed117` directories. Rejected model weights, optimizer states, and replay buffers were removed after the compact artifacts were archived.
