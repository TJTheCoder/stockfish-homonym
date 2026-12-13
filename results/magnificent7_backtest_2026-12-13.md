# Magnificent Seven AMAGO backtest

**Status:** AMAGO training and the out-of-sample M7 backtest completed successfully. All recorded target allocations and realized stock weights summed to at most 100%.

## Data and protocol

- Source: free Yahoo Finance daily adjusted closes, downloaded 2026-12-13 and cached locally.
- Data: 3,663 synchronized daily bars from 2012-05-18 through 2026-12-11 for AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, and SPY.
- Split: train through 2021-02-10 (60%), validation through 2024-01-10 (next 20%), and final test from 2024-01-11 onward.
- Test: 732 close-to-close returns, from 2024-01-12 through 2026-12-11.
- Agent: upstream AMAGO 3.4.0 at UT-Austin-RPL/amago commit `54c25ab`; transformer policy, 20 training epochs, 4 actors, 252 steps per actor per epoch, and 16 replay batches per epoch.
- Action: seven `Box(0, 1)` stock allocations. The environment clips each coordinate to `[0, 1]`, then applies `weights = action / max(1, sum(action))`. Unused portfolio value remains cash. Transaction costs are 5 basis points per dollar traded.

## Results

| Strategy | Total return | CAGR | Annual volatility | Sharpe | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|---:|---:|
| AMAGO | 94.25% | 25.68% | 26.36% | 1.00 | -28.90% | 4.02x |
| Equal-weight fixed-share buy-and-hold | 75.73% | 21.42% | 28.19% | 0.83 | -30.41% | 0.34x |
| Daily-rebalanced equal-weight | 95.37% | 25.93% | 26.89% | 0.99 | -29.02% | 3.59x |
| SPY buy-and-hold | 52.83% | 15.72% | 16.18% | 0.98 | -18.76% | 0.34x |
| SPY 200-day trend filter | 66.12% | 19.09% | 21.97% | 0.91 | -21.41% | 6.33x |
| Cash | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% | 0.00x |

The learned policy used the entire budget on every test day. Its average realized stock weights were AAPL 19.81%, MSFT 17.04%, NVDA 17.40%, AMZN 12.25%, GOOGL 9.62%, META 12.00%, and TSLA 11.88%. It came close to, but did not beat, the simple always-invested daily-rebalanced equal-weight basket on total return or Sharpe. This run does not establish that AMAGO found a useful allocation edge.

Detailed files: [`magnificent7_metrics_2026-12-13.csv`](magnificent7_metrics_2026-12-13.csv) and [`magnificent7_test_equity_2024-01-12_to_2026-12-11.csv`](magnificent7_test_equity_2024-01-12_to_2026-12-11.csv).

## Limits

Yahoo's historical prices are suitable for a free research prototype, not guaranteed financial data. This experiment uses the present-day M7 membership throughout the history, so it has survivorship bias and does not model historical membership. It also excludes taxes, variable spreads, market impact, and brokerage fills. This is not a live trading system.
