# Stockfish Homonym

Stockfish Homonym is a **daily stock portfolio research and backtesting project**. AMAGO 3.4.0 trains a sequence-model policy on free, split- and dividend-adjusted daily price history. The learned policy is evaluated on a later, untouched date range and compared with fixed-share equal-weight buy-and-hold, a daily-rebalanced equal-weight basket, SPY buy-and-hold, and cash.

## What changed

The original project trained a recurrent agent in a hand-built C++ market simulator. Its task was to buy a fixed number of shares over a short episode and compete with TWAP on execution shortfall. It did not read historical prices or choose a long-term stock portfolio. The vendored learning code was based on an older AMAGO snapshot and the `~/amago` checkout was not installed in the project environment.

The universe is the Magnificent Seven: AAPL, MSFT, NVDA, AMZN, GOOGL, META, and TSLA. SPY supplies market features and a broad-market reference. AMAGO returns one continuous allocation per stock in `Box(low=0, high=1, shape=(7,))`. The environment applies `weights = action / max(1, action.sum())`: allocations totaling at most 100% stay unchanged, while larger totals are scaled proportionally to 100%. The remainder is cash. After each close-time decision, the policy earns the next day's adjusted-close returns. All stock trades incur the configurable transaction cost (default 5 basis points per dollar traded). Observations include backward-looking momentum, volatility, trend, market conditions, cash, exposure, drawdown, and current per-stock weights.

The data is split chronologically: first 60% for AMAGO training, next 20% for validation, and final 20% for the reported test. Feature windows only look backward. The final test interval is replayed once as a contiguous period, so metrics include all available unseen test dates. Episodes sample contiguous windows from the training split. No leverage, short selling, margin, or live order routing is implemented.

Daily bars are the practical default for a free multi-year experiment. Free 5-minute data typically has far less history; this project prioritizes multiple market regimes and a meaningful held-out period over intraday noise. Yahoo Finance data is convenient and free for research, but is not an exchange-grade or guaranteed feed. Downloaded prices are cached locally so a run can be repeated without another download.

## Setup

AMAGO requires Python 3.10+ and supports Gymnasium through 0.29. The supplied environment works with the existing `stockfish-homonym` Conda environment in WSL:

```bash
conda env update -n stockfish-homonym -f environment.yml --prune
conda activate stockfish-homonym
pip install -e .
```

The AMAGO dependency is pinned to the upstream source revision used for this rework (`UT-Austin-RPL/amago` commit `54c25ab`, AMAGO 3.4.0). There is no paid data, tracking service, or GPU requirement. Training defaults to CPU-compatible settings and does not log to Weights & Biases.

## Run the full experiment

```bash
stockfish-run
```

The command downloads/caches daily adjusted prices from 2010 onward, trains AMAGO, backtests the final 20% of dates, and writes:

- `data/daily_adjusted_close.csv` — downloaded price cache
- `artifacts/magnificent7_amago/report.md` — benchmark comparison
- `artifacts/magnificent7_amago/metrics.csv` and `metrics.json` — performance metrics
- `artifacts/magnificent7_amago/amago_test_equity.csv` — daily AMAGO test equity, returns, per-stock weights, and turnover
- `artifacts/magnificent7_amago/amago_daily_stocks/` — AMAGO checkpoints and replay buffer

Useful overrides:

```bash
stockfish-run --epochs 8 --actors 2 --refresh-data
stockfish-run --start 2012-01-01 --end 2026-01-01 --episode-steps 252
stockfish-run --evaluate-only  # rerun the test using the most recent saved checkpoint
```

The first run may take several minutes on CPU. The dataset must have at least 1,000 synchronized daily observations. A cached download can be reused with the default command.

## Reported metrics

Total return, CAGR, annualized daily-return volatility, annualized Sharpe ratio, maximum drawdown, annualized turnover, and observation count are written for AMAGO, fixed-share equal-weight buy-and-hold, daily-rebalanced equal-weight, SPY buy-and-hold, an SPY 200-day trend filter, and cash. Buy-and-hold buys equal dollar amounts once and holds fixed shares. The rebalanced baseline and trend filter reset the stock sleeve to equal weights each day; AMAGO chooses the seven weights independently subject to the total budget. Costs apply to all stock trades. Cash earns zero. Metrics are descriptive backtest results, not evidence of expected future returns.

The [December 2026 Magnificent Seven report](results/magnificent7_backtest_2026-12-13.md) records a completed 20-epoch AMAGO run with the bounded Box allocation action and a 732-return held-out backtest. The earlier [five-stock report](results/backtest_2026-12-13.md) documents the first version of the project.

## Scope and limitations

This is research code, not an investment recommendation or a live trading bot. Historical US equities contain survivorship and data-vendor biases; the fixed ticker list was selected in advance, does not model delisted stocks, and does not include taxes, dividends as cash flows, market impact, bid/ask spread variation, or order execution. Adjusted closes account for splits and dividends in the price series, but the simple return and cost model is not a full brokerage simulator. Results depend on the selected interval, tickers, random seed, training budget, and assumptions. Compare the learned policy with passive references and inspect the full equity curve before drawing conclusions.

AMAGO is the upstream [UT Austin RPL project](https://github.com/UT-Austin-RPL/amago), licensed under MIT. Market data is downloaded from [Yahoo Finance](https://finance.yahoo.com/).
