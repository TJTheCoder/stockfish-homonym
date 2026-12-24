# Stockfish Homonym

Stockfish Homonym is a **daily stock portfolio research and backtesting project**. AMAGO 3.4.0 trains sequence-model policies on free, split- and dividend-adjusted daily prices. It now includes both the preserved Magnificent Seven exposure experiment and a dynamic-universe S&P 100 proxy experiment.

## What changed

The original project trained a recurrent agent in a hand-built C++ market simulator. Its task was to buy a fixed number of shares over a short episode and compete with TWAP on execution shortfall. It did not read historical prices or choose a long-term stock portfolio. The vendored learning code was based on an older AMAGO snapshot and the `~/amago` checkout was not installed in the project environment.

The preserved Magnificent Seven experiment uses AAPL, MSFT, NVDA, AMZN, GOOGL, META, and TSLA, with an eight-dimensional action: total exposure plus seven relative stock preferences. See the original M7 reports and the controlled exposure comparison below.

The data is split chronologically: first 60% for AMAGO training, next 20% for validation, and final 20% for the reported test. Feature windows only look backward. The final test interval is replayed once as a contiguous period, so metrics include all available unseen test dates. Episodes sample contiguous windows from the training split. No leverage, short selling, margin, or live order routing is implemented.

Daily bars are the practical default for a free multi-year experiment. Free 5-minute data typically has far less history; this project prioritizes multiple market regimes and a meaningful held-out period over intraday noise. Yahoo Finance data is convenient and free for research, but is not an exchange-grade or guaranteed feed. Downloaded prices are cached locally so a run can be repeated without another download.

## Setup

AMAGO requires Python 3.10+ and supports Gymnasium through 0.29. The supplied environment works with the existing `stockfish-homonym` Conda environment in WSL:

```bash
conda env update -n stockfish-homonym -f environment.yml --prune
conda activate stockfish-homonym
pip install -e .
```

AMAGO 3.4.0 is vendored in the repository at upstream commit `54c25ab6da9371614c47352f569a56c0fe938d3b`; installing this project no longer needs to clone AMAGO. Its upstream MIT license and revision are recorded in `third_party/amago/`. Base AMAGO dependencies are declared in `pyproject.toml`. There is no paid data, tracking service, or GPU requirement. Training can run on CPU, though broad-universe experiments are faster with a GPU.

## Run the controlled exposure experiment

```bash
stockfish-run
```

The command downloads/caches daily adjusted prices from 2010 onward, trains a fresh 8D policy with the original training budget and seed, replays the existing 7D checkpoint, and compares both on the same test range. It writes to new isolated run folders so prior results are retained:

- `data/daily_adjusted_close.csv` — downloaded price cache
- `artifacts/magnificent7_exposure8_2026-12-13/` — new AMAGO checkpoint and replay buffer
- `results/magnificent7_exposure8_2026-12-13/report.md` — controlled comparison and behavior statistics
- `results/magnificent7_exposure8_2026-12-13/` — metrics, daily action traces, training/validation performance, and plots

Useful overrides:

```bash
stockfish-run --epochs 8 --actors 2 --refresh-data
stockfish-run --start 2012-01-01 --end 2026-01-01 --episode-steps 252
python -m unittest discover -s tests -v
```

The first run may take several minutes on CPU. The dataset must have at least 1,000 synchronized daily observations. A cached download can be reused with the default command.

## Run the dynamic-universe S&P 100 proxy experiment

```bash
python -m stockfish_homonym.train.sp100_experiment
```

This experiment uses a 128-slot observation and a 129-dimensional cash-plus-stock action. Shared per-stock encoders and action heads preserve permutation equivariance; identity IDs track issuers and share classes across ticker changes, and masks distinguish padding, active names, valid prices, and trade eligibility. The market representation feeds AMAGO's temporal Transformer. The cash-first hierarchical decoder produces long-only weights summing to one. Point-in-time security values and membership-driven liquidations are tracked by stable security IDs, with 5 basis-point costs on actual trades.

The free historical membership source reconstructs quarterly S&P 100 rosters from SEC-filed OEF ETF holdings. It is **not official point-in-time S&P 100 constituent history** and has missing snapshots and approximate effective dates. The report labels this as a proxy, delays each roster until its recorded public date, and records incomplete Yahoo price coverage. OEF is used as an ETF proxy for the capitalization-weighted S&P 100, not as an index series.

The default run uses the 20-epoch, 4-actor, 252-steps-per-actor, 16-batch budget and seed 7. It writes new files without replacing the previous M7 experiments:

- `data/sp100_proxy/` — membership cache, ticker prices, and stable-ID price panel
- `artifacts/sp100_entity_amago_2026-12-13/` — AMAGO checkpoint and replay buffer
- `results/sp100_entity_amago_2026-12-13/report.md` — protocol, metrics, behavior, and limitations
- `results/sp100_entity_amago_2026-12-13/` — daily actions, benchmark curves, metrics, training traces, and plots

The historical test interval has already been used by earlier work and is a development comparison, not a fresh independent holdout. The trained policy was lower-return than the simple portfolio and ETF benchmarks in this run; it should not be treated as having found an investment edge.

## Broad S&P 500 and AMAGO manager research

The free broad-universe research loader caches adjusted daily closes for current S&P 500 constituents and SPY/QQQ reference series. Run the causal factor controls first, then the five-day AMAGO selection manager:

```bash
stockfish-factor-research --data data/us_large_universe --output results/large_universe_factor
stockfish-large-manager --data data/us_large_universe --output results/large_universe_manager
```

The constituent roster is the current roster, applied to historical prices, so backtests have survivorship bias. The cached December 2026 panel contains the S&P 500 roster and QQQ reference; the live Nasdaq 100 roster endpoint timed out during this download. The manager uses AMAGO MultiBinary training. Its optional deterministic top-eight evaluation projects learned Bernoulli scores to exactly eight names, so that result is separate from the trained Bernoulli action distribution.

## Reported metrics

Total return, CAGR, annualized daily-return volatility, annualized Sharpe ratio, maximum drawdown, annualized turnover, and observation count are reported for both AMAGO policies, fixed-share equal-weight buy-and-hold, daily-rebalanced equal-weight, SPY buy-and-hold, an SPY 200-day trend filter, and cash. Exposure and per-stock allocation distributions are included for the 8D policy. The original 7D environment and checkpoint are preserved as a development baseline. The shared test dates were already examined in the 7D experiment, so this controlled comparison is not a fresh independent test. Cash earns zero. Metrics are descriptive backtest results, not evidence of expected future returns.

The December 2026 reports and checkpoints for each experiment are written to separate folders under `results/` and `artifacts/`.

## Scope and limitations

This is research code, not an investment recommendation or a live trading bot. Historical US equities contain survivorship and data-vendor biases; the fixed ticker list was selected in advance, does not model delisted stocks, and does not include taxes, dividends as cash flows, market impact, bid/ask spread variation, or order execution. Adjusted closes account for splits and dividends in the price series, but the simple return and cost model is not a full brokerage simulator. Results depend on the selected interval, tickers, random seed, training budget, and assumptions. Compare the learned policy with passive references and inspect the full equity curve before drawing conclusions.

AMAGO is the upstream [UT Austin RPL project](https://github.com/UT-Austin-RPL/amago), licensed under MIT. Market data is downloaded from [Yahoo Finance](https://finance.yahoo.com/).
