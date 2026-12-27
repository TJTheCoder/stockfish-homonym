# Whole-share sizing stress for small accounts

## Protocol

This replay freezes the saved positions from
`factor_common_stock_max10k_5bp_test_positions.csv`; it does not retrain or
reselect the strategy. At each session open, each target dollar allocation is
converted to whole shares and rounded down. Entry and exit fees are charged on
the resulting notional at 5 bp per side, and short borrow is charged at 5%
annualized. The resulting account return compounds before the following
session's target share counts are calculated. Odd lots are allowed.

The continuous-share reconstruction matches the saved 502-session baseline
return series within `2.78e-17` maximum absolute daily difference. The
10,000-replicate circular five-session bootstrap is conditional on this same
historical test path and does not account for the much larger strategy search
that preceded it.

## Results

| Starting capital | Sharpe | Total return | Max drawdown | Mean realized gross exposure | Target orders filled | 95% five-session bootstrap Sharpe interval |
|---:|---:|---:|---:|---:|---:|---:|
| $1,000 | 1.38 | +59.3% | -26.1% | 23.0% | 33.8% | [-0.19, 3.05] |
| $5,000 | 2.65 | +221.0% | -23.5% | 44.4% | 83.4% | [1.10, 4.29] |
| $10,000 | 3.02 | +330.3% | -19.3% | 50.3% | 94.1% | [1.45, 4.62] |
| $25,000 | 3.15 | +427.2% | -24.7% | 53.8% | 98.2% | [1.60, 4.78] |
| $50,000 | 3.29 | +508.1% | -27.1% | 55.1% | 99.0% | [1.67, 5.00] |
| $100,000 | 3.54 | +616.4% | -26.0% | 55.8% | 99.5% | [1.95, 5.19] |
| $250,000 | 3.55 | +641.0% | -27.3% | 56.2% | 100.0% | [1.90, 5.26] |
| $500,000 | 3.59 | +660.5% | -27.2% | 56.3% | 100.0% | [1.98, 5.27] |
| $999,000 | 3.60 | +670.6% | -27.3% | 56.4% | 100.0% | [1.99, 5.32] |

At $1,000, whole-share rounding leaves the strategy below the 1.5 point
Sharpe target, with roughly two thirds of intended position orders rounded to
zero shares. The $5,000 and $10,000 point estimates exceed 1.5, but their
bootstrap intervals include Sharpes below 1.5. The higher-capital results are
still from a heavily reused and searched historical window; this resampling
does not create a fresh holdout.

## Limits

This test isolates share granularity. It inherits the saved strategy's
current-universe historical roster and adjusted prices, 5 bp cost assumption,
and fixed daily positions. It does not model quote spreads, market impact,
broker order rejects, short locates, buy-ins, intraday margin, or broker
liquidation. Other documented stresses materially weaken the same factor
result, including removal of reverse-split-history names, stale signals, and
higher borrow or transaction costs. See the
[factor execution stress report](factor_execution_stress_report.md) and
[research validation protocol](research_validation_protocol.md).

## Reproduction

```bash
stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp_test_daily.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/small_account_whole_share_stress.json \
  --capital-levels 1000,5000,10000,25000,50000,100000,250000,500000,999000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --replicates 10000 --seed 20261226
```

The command writes JSON metrics and a daily return CSV beside the requested
output. The inputs, hashes, reconciliation error, fee and borrow assumptions,
whole-share convention, and bootstrap settings are recorded in the JSON file.
