# Five-year daily factor execution stress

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
