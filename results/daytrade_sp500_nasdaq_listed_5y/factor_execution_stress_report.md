# Five-year daily factor execution stress

> **Correction notice (2026-12-26):** The reverse-split-aware sections and
> results in this report used a split-adjusted dollar-ADV calculation that
> applied the split ratio twice. Those metrics are superseded. Non-split-aware
> baseline results in this report are unaffected by that specific bug. See
> [the correction record](split_proxy_adv_correction.md) for corrected runs.

## Scope

This replay starts from the two fold-specific rules already selected in `factor_common_stock_max10k_5bp.json` and evaluates them without test-period re-selection. The source is the cached Yahoo Finance/yfinance daily OHLCV file `data/intraday_sp500_nasdaq_listed_daytrade_5y.csv` (5,911 fetched symbols); the principal roster filters to 3,756 current common stocks from Nasdaq plus the S&P 500 and SPY. The bars span 2021-12-27 through 2026-12-24. Daily prices are auto-adjusted and are not exchange-grade quotes.

At the prior session close, the strategy ranks eligible names; it enters at the next session open and exits at that session's close. Delays 1, 2, and 4 use signals that many additional completed sessions older. The 5 bp baseline selects `range_mean_20` reversal in both folds: fold 1 uses four names on each side and a 50-session SPY gate; fold 2 uses 32 names on each side and a 100-session gate. The no-reverse-split sensitivity uses the rules selected on that reduced roster: one-session intraday-return reversal in fold 1 and five-session intraday-return reversal in fold 2, with four names per side and a 50-session SPY gate in both.

Fees are charged on each dollar bought and sold. Borrow is a constant annual rate divided by 252 and applied to the short notional each session. Latency and fee scenarios keep each fold's original selected rule fixed. The principal stress grid uses 5%, 10%, 25%, and 50% per-side costs plus 5% and 500% annual borrow; the reverse-split exclusion grid uses 5%, 10%, and 25% per-side costs at 5% borrow.

## Results: saved current-roster rules

| Extra stale sessions | Cost / side | Borrow APR | Sharpe | Total return | 95% five-session block-bootstrap interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 5% | 3.611 | 678.22% | [2.07, 5.28] |
| 1 | 5 bp | 5% | 3.412 | 508.83% | [1.85, 5.07] |
| 2 | 5 bp | 5% | 3.418 | 482.80% | [2.00, 5.02] |
| 4 | 5 bp | 5% | 3.798 | 476.79% | [2.19, 5.56] |
| 0 | 10 bp | 5% | 3.141 | 487.59% | [1.62, 4.78] |
| 0 | 25 bp | 5% | 1.718 | 152.60% | [0.23, 3.29] |
| 0 | 50 bp | 5% | -0.668 | -38.40% | [-2.12, 0.87] |
| 0 | 5 bp | 500% | -1.085 | -51.73% | [-2.53, 0.45] |
| 0 | 25 bp | 500% | -2.980 | -84.46% | [-4.42, -1.42] |

The 5 bp result reproduces the saved 3.61 baseline. The five largest positive sessions contribute 35.71 percentage points; removing them still leaves 3.25 Sharpe. This concentration check is more favorable than the hourly result, but it does not address the universe issue below. The no-delay 25 bp row applies 25 bp to the rules selected at 5 bp. A separate validation run selected rules at 25 bp and reported 3.18 test Sharpe; those are different frozen fold selections.

## Reverse-split sensitivity

The project separately found 889 of the 3,757 current-roster symbols had a reverse split during the sample. Removing all of them and reselecting only on the reduced roster produces these results:

| Extra stale sessions | Cost / side | Sharpe | Total return | 95% five-session block-bootstrap interval |
|---:|---:|---:|---:|---:|
| 0 | 5 bp | 0.410 | 16.52% | [-1.11, 1.93] |
| 1 | 5 bp | -0.917 | -44.29% | [-2.41, 0.48] |
| 2 | 5 bp | -0.791 | -35.65% | [-2.28, 0.56] |
| 4 | 5 bp | 0.230 | 5.34% | [-1.17, 1.54] |
| 0 | 10 bp | -0.044 | -10.37% | [-1.56, 1.48] |
| 0 | 25 bp | -1.406 | -59.25% | [-2.89, 0.11] |

The exclusion is retrospective: it uses corporate actions observed later in the same five-year sample and is not an investable point-in-time universe rule. It is a sensitivity test showing how dependent the headline result is on reverse-split-history names. The source OHLCV is auto-adjusted, and the strategy's historical $5 price floor is applied to those adjusted prices; it can therefore differ from a $5 floor using the as-traded historical price before later splits. A proper point-in-time price filter needs raw prices or a complete split-factor history. Historical locate availability and name-specific borrow costs remain unknown.

## Reverse-split-aware historical price screen

As a second check, the saved reverse-split dates and ratios were used to scale historical adjusted OHLC and dollar volume by the product of later reverse-split ratios. This reconstructs a partial as-traded price/volume proxy before known reverse splits. The original fold rule choices were held fixed, but eligibility was recomputed with the $5/$10,000 price limits and $10M ADV filter using this proxy. This is still not a full point-in-time correction: the action snapshot omits forward splits and the source's dividend adjustment factors.

| Extra stale sessions | Cost / side | Sharpe | Total return | Max drawdown | 95% five-session block-bootstrap interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 0.698 | 41.69% | -26.82% | [-0.50, 1.98] |
| 1 | 5 bp | 0.912 | 61.82% | -24.61% | [-0.27, 2.16] |
| 2 | 5 bp | 0.449 | 19.77% | -36.12% | [-0.81, 1.69] |
| 4 | 5 bp | 0.715 | 39.60% | -33.99% | [-0.57, 2.18] |
| 0 | 10 bp | 0.267 | 6.75% | -31.47% | [-0.92, 1.52] |
| 0 | 25 bp | -1.022 | -54.41% | -55.92% | [-2.19, 0.15] |

This adjustment sensitivity also stays below 1.5 in every tested 5 bp delay case. It is not a substitute for rebuilding the backtest from raw prices and a complete corporate-action history.

The validation grid was then rerun under this partial price/volume proxy, using the same 240 candidates per fold as the original study and keeping both final test blocks untouched. As a control, running this selector without the split correction exactly reproduced the original two selected rules and their validation Sharpes. With the correction, validation selected one-session intraday-return reversal with four names per side and no SPY gate in fold 1, and 20-session close-momentum reversal with eight names per side and a 50-session SPY gate in fold 2.

| Extra stale sessions | Cost / side | Sharpe | Total return | 95% five-session block-bootstrap interval |
|---:|---:|---:|---:|---:|
| 0 | 5 bp | 1.127 | 101.32% | [-0.22, 2.49] |
| 1 | 5 bp | -0.055 | -14.54% | [-1.33, 1.18] |
| 2 | 5 bp | -2.020 | -75.46% | [-3.30, -0.81] |
| 4 | 5 bp | -0.256 | -24.83% | [-1.54, 1.00] |
| 0 | 10 bp | 0.710 | 47.74% | [-0.66, 2.08] |
| 0 | 25 bp | -0.542 | -41.70% | [-2.01, 0.88] |

Rerunning validation selection improves the zero-delay 5 bp result relative to the frozen-rule proxy, but the held-out result remains below 1.5 and signal delays remove the remaining positive Sharpe. This is the strongest current check of the reverse-split price-screen issue, subject to the incomplete action history described above.

Validation was also rerun with 25 bp per-side cost. It selected intraday-return reversal with four names per side and no SPY gate in fold 1, and 20-session close-momentum reversal with four names per side and a 50-session SPY gate in fold 2. Fold validation Sharpes were -0.71 and 0.40. Test Sharpe was -0.725 at 25 bp with no extra delay and -2.458 at 50 bp; 1/2/4 stale sessions at 25 bp scored -1.901/-3.125/-1.852. This cost-aligned search also did not produce a positive 1.5+ test result.

## Capital and participation diagnostic

The replay estimates orders on the compounded return path using the selected equal-weight position sizes and trailing 20-session dollar volume. At 5 bp cost, 5% borrow, and zero extra delay, per-order participation has these percentiles:

| Starting capital | Median of trailing ADV | 95th percentile | Maximum | Orders above 1% ADV |
|---:|---:|---:|---:|---:|
| $100,000 | 0.011% | 0.066% | 0.326% | 0.0% |
| $1,000,000 | 0.112% | 0.663% | 3.261% | 1.9% |
| $5,000,000 | 0.561% | 3.316% | 16.304% | 36.1% |

These are capacity screens, not impact estimates. The return replay does not add market impact based on these percentages; it uses fixed bps costs. A larger account therefore needs a separately calibrated impact model before these returns can be interpreted at that scale.

## Interpretation and limits

On the full current roster, this saved rule survives the tested signal delays at 5 bp and 5% borrow. It does not show a broad-universe stable edge: the retrospective exclusion of reverse-split names reduces the same five-year result below target, 25 bp fixed-rule cost reduces Sharpe to 1.72 with a lower bootstrap bound of 0.23, and 500% annual borrow makes the replay negative. Current membership is applied historically, so survivorship and delisting bias remain. Auto-adjusted prices can make the historical price floor differ from an as-traded price screen. The sample has two walk-forward test blocks, and the project's test dates and candidate family have already been inspected. These are backtest measurements, not forward performance evidence.

## Reproduction

```bash
stockfish-daytrade-factor-execution-stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_execution_stress.json \
  --latency-sessions 0,1,2,4 --fee-bps-per-side 5,10,25,50 \
  --borrow-apr 0.05,5.0
```

The no-reverse-split results use the same command with `factor_no_reverse_split_5bp.json`, `nasdaq_common_no_reverse_split_2021_2026.txt`, and output `factor_execution_stress_no_reverse_split.json`. JSON and daily return CSVs are beside this report.

To reproduce the reverse-split-aware price sensitivity, add
`--reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv`
and use output `factor_execution_stress_reverse_split_price_adjusted.json`. Add
`--reselect-validation` and use output
`factor_execution_stress_reverse_split_price_reselected.json` to rerun the
240-rule validation grid under that eligibility proxy. Add
`--selection-cost-bps 25 --fee-bps-per-side 25,50` to select and evaluate at
the higher cost budget.
