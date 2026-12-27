# Rule 201 proxy RL retraining — 2026-12-27

## Result

The three execution-masked RL seeds fail the 25 bp-per-side test decisively. On the shared 502-session test window (2024-12-24 through 2026-12-24), Sharpe was **-0.618, -0.307, and -0.978**, with terminal returns **-49.0%, -40.1%, and -60.8%** and maximum drawdowns **-62.0%, -57.4%, and -65.2%**. Mean test Sharpe was **-0.635**; no seed was profitable at the modeled base cost. At 5 bp per side, mean Sharpe rose to 1.121, still below 1.5, and all three seeds remain below target. The observed deterioration is unacceptable against the stated objective.

| Seed | Validation Sharpe | Test Sharpe, 25 bp | Test return | Max drawdown | Test Sharpe, 10 bp | Test Sharpe, 5 bp | 5-session bootstrap 95% Sharpe interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 90 | 0.504 | -0.618 | -49.0% | -62.0% | 0.713 | 1.147 | [-1.837, 0.714] |
| 91 | -0.070 | -0.307 | -40.1% | -57.4% | 1.009 | 1.373 | [-1.579, 1.028] |
| 92 | 0.460 | -0.978 | -60.8% | -65.2% | 0.243 | 0.842 | [-2.115, 0.347] |

The test Sharpe intervals come from 2,000 moving-block bootstrap replicates with five-session blocks. All three intervals include zero. The fraction of 63-session rolling windows at or above Sharpe 1.5 was 2.3%, 10.7%, and 1.8%, respectively. The checkpoint selected on validation did not generalize to the final block.

## Why removing the mask looked better

For seed 90, I replayed the *same validation-selected checkpoint* on the same test dates after explicitly passing `--disable-rule201-trigger-proxy` to disable the default Rule 201 OHLC proxy. That replay printed Sharpe 2.522 and a 4,927% terminal return, but **1,993 of 2,008 selected position slots (99.3%)** matched names that the aligned trigger proxy marks ineligible. Treat this as a counterfactual sensitivity diagnostic, not a valid result: almost all positions rely on the exact candidates removed by the execution proxy. The result does not establish that the SEC price test would bar every such order; the proxy is intentionally conservative because daily OHLC cannot reconstruct NBB or order prices.

## Protocol

Signals are computed at the daily close; shorts enter next session’s open and are flattened at that close. The runs used a 10% Rule 201 daily-low trigger proxy, 25 bp turnover cost per side, 5% annual borrow, 75% gross exposure, four short positions, a $5 price floor, and a $10 million trailing 20-session dollar-ADV floor. Training used a chronological 40%/20%/40% split, 30 epochs, and seeds 90–92. Bars: 3,943,628 rows and 3,757 symbols, SHA-256 `65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`; universe-file SHA-256 `3cd816211049852f0bd481b973eae574f4c404174f9a4574cbb260fa2badaa8b`.

The proxy rejects all new short candidates on the session after a 10% trigger. Rule 201 itself restricts short-sale execution prices relative to the current national best bid; it is not a blanket ban on all short orders. Quote-level replay is needed to resolve actual order eligibility ([SEC Rule 201 FAQ](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7)). The Yahoo daily bars and current-symbol roster also omit historical delisted names, point-in-time membership, quote spreads, borrow availability, and locate costs. The shared test interval has already been reused across earlier experiments and these seeds, so it cannot be presented as independent confirmation.

The machine-readable per-seed results and run configuration are in [`rule201_masked_rl_retraining_20261227.json`](rule201_masked_rl_retraining_20261227.json). The full trainer outputs and models remain in `/tmp/stockfish-rule201-seed90` through `92` and are not part of the repository.
