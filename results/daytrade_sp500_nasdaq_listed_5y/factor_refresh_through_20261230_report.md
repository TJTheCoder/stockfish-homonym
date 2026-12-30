# Refreshed five-year factor replay — 2026-12-30

## Data and protocol

Yahoo auto-adjusted daily OHLCV was refreshed for the pinned 2026-12-24
common-stock roster from 2021-12-27 through 2026-12-30. The local ignored CSV
contains 3,944,053 validated rows for 3,756 symbols and has SHA-256
`b3318b23b5c950f3d059224d699969ff7677cc850e100a2efae35121f4531fcf`. The
current roster is applied to history, so survivorship and delisting bias
remain. The dated reverse-split file applies known split ratios to historical
price eligibility only; it is partial and does not reconstruct all as-traded
prices or dividend cash flows.

The 240-candidate first-fold validation sweep selected reversal of the
trailing 20-session mean `(high-low)/close`, eight names on each side, a
50-session SPY trend gate, 75% gross exposure, one extra stale signal session,
5 bp per-side cost, 5% annual borrow, a $5–$10,000 price screen, and $10M
20-session dollar ADV. The selected rule was frozen over two consecutive
252-session test folds. The daily-OHLC short-entry Rule 201 proxy was enabled.
The $75,000 gross target is below the hard 1x equity limit; this historical
simulation is still not a brokerage execution model.

The refresh changed the selected portfolio size and materially reduced the
5 bp point estimate compared with the older local panel. The two newly added
sessions do not make the reused five-year dates an independent holdout.

## Cost and fold results

| Flat cost per side | Fold 1 Sharpe | Fold 2 Sharpe | Combined Sharpe | Combined return | Max drawdown | 5-session bootstrap 95% Sharpe interval | 63-session windows at Sharpe ≥ 1.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 bp | 1.23 | 1.83 | 1.52 | 64.3% | -15.3% | [0.20, 3.08] | 55.0% |
| 10 bp | 1.55 | 2.27 | 1.90 | 180.6% | -18.7% | [0.76, 3.53] | 70.6% |
| 25 bp | 0.18 | 0.98 | 0.56 | 27.5% | -25.8% | [-0.59, 2.10] | 32.4% |
| 50 bp | -2.10 | -1.18 | -1.66 | -65.9% | -68.7% | [-2.80, -0.22] | 0.7% |

At the 5 bp baseline, Newey–West/Bartlett Sharpe with 20 daily lags was 1.60.
The IID-moment probabilistic Sharpe estimate was 50.8% for Sharpe at least
1.5 and 98.0% for Sharpe above zero; that calculation assumes independent
returns and does not adjust for the many strategy variants already tested.
For the intervals in the table and the terminal-return probability, the
moving-block bootstrap used 10,000 five-session replicates with fixed
scenario-specific seeds. The estimated probability of a positive terminal
return at 5 bp was 98.4%. These statistics describe this one historical
stream and do not establish future reliability. At 25 bp, the IID probability
of Sharpe at least 1.5 fell to 9.6%; at 50 bp it was about 0.00013%.

## Execution evidence and decision

The related Alpaca SIP audit on the earlier, broader version of this same
range-reversal family found a 95.24 bp median short round-trip spread and a
20.04 bp median long round-trip spread among positions with fresh two-sided
quotes. Only 75.45% of required quote windows had a quote no older than two
seconds, no session had every required execution status known, and displayed
top size fell short of target on 4,430 of 12,215 measurable position rows.
Those quote observations are not an exact reprice of this refreshed eight-per-
side slate, but they show that 5–10 bp per-side costs are too optimistic for
the short-heavy candidate. At the 50 bp per-side stress the refreshed replay
loses heavily. Alpaca historical quotes also omit the per-update LULD and
Rule 201 state needed for an executable historical short replay.

The prospective Dec 31 signal audit separately found that JEM and USAR were
not shortable or easy to borrow in Alpaca's current asset metadata. This is
not a locate reservation, and it blocks those orders at signal time. The
candidate therefore remains rejected for strategy paper orders. The prior
one-share AAPL paper smoke is only an order-route check, not an algorithm
paper run.

## Reproduction

The refreshed data remains in ignored local `data/`; its hash and provider
manifest are recorded by the replay JSON. Re-run the frozen selection and
friction scenarios with:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/yahoo_adjusted_daily_5y_2021-12-27_2026-12-30.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --gross-exposure 0.75 --fee-bps 5 --borrow-apr 0.05 \
  --side long_short --latency-sessions 1 --freeze-first-fold-rule \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_refresh_through_20261230.json

stockfish-daytrade-factor-execution-stress \
  --bars data/yahoo_adjusted_daily_5y_2021-12-27_2026-12-30.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_refresh_through_20261230.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --borrow-apr 0.05 --latency-sessions 1 --fee-bps-per-side 50 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_refresh_through_20261230_50bp.json
```

The saved JSON, selected validation grid, daily returns, and position stream
are beside this report. Cost-sensitivity JSON and daily return files are
saved for 10, 25, and 50 bp per side. Bootstrap and HAC summaries can be
recomputed with `stockfish_homonym.train.strategy_evidence.analyze_return_stream`.
