# Repository analysis and rework decisions

## Original repository

The original README described a **stock execution** problem in a synthetic C++ market, rather than a strategy that chooses stocks or market exposure:

- A C++ market simulator and Python bridge built a ten-stock simulated market with price regimes.
- `PlatformExecutionEnv` asked for a fixed 250-share purchase over 60 decisions after a 20-step warmup. The six actions selected a child-order size or waited/swept.
- The 58-element observation combined inventory urgency, the target stock price/volatility, synthetic recommender rankings, and portfolio state.
- The reward combined implementation shortfall, urgency, and risk. A `PlatformTwapAgent` populated demonstrations and served as the benchmark.
- Training and evaluation used a vendored copy of AMAGO modules under `stockfish_homonym/learning`.

That architecture was a plausible execution-simulator experiment, but it did not address the original goal of learning from real AAPL/MSFT-style market history. It had no historical data adapter, point-in-time train/test split, stock return accounting, or held-out historical backtest.

## AMAGO state found in WSL

The existing `~/amago` clone was at `2d85600` (`v3.1-32-g2d85600`) and the `stockfish-homonym` Conda environment could not import AMAGO. I fast-forwarded the clone to upstream commit `54c25ab` (`v3.4.0-2-g54c25ab`) and installed that source into the project environment. The project now pins the same upstream commit as a normal dependency and uses AMAGO's public `Experiment`, environment adapter, replay dataset, agent, and network components. AMAGO's FlashAttention extension is optional; the project explicitly uses AMAGO's built-in PyTorch attention so a fresh CPU-only install works.

## New research task

The portfolio action was then upgraded to a continuous stock-weight vector for the Magnificent Seven (AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA). Each coordinate is in `[0, 1]`; proportionally normalizing by `max(1, sum(action))` guarantees no leverage and leaves the remainder in cash. The environment charges 5 basis points on all traded stock notional by default. SPY supplies market features and a broad-market benchmark. The agent observes trailing per-stock momentum, volatility, trend, current weights, cash, exposure, and drawdown; it acts after close `t` and earns the subsequent `t` to `t+1` return. Buy-and-hold purchases equal dollar amounts once and then holds fixed shares.

Yahoo Finance supplies free daily data. A synchronized dataset from January 2010 to the latest available session is split in time order: 60% training, 20% validation, 20% final test. The final period is run as a continuous, one-pass backtest. The comparison includes equal-weight buy-and-hold, SPY buy-and-hold, an SPY 200-day trend-filtered basket, and cash. This makes the result interpretable even if reinforcement learning fails to beat a simple passive strategy.

Daily bars were selected over five-minute bars because free intraday history is substantially shorter and would leave a weaker multi-regime held-out test. This project is a backtest, not live execution; point-in-time membership, delisted securities, brokerage fill modeling, taxes, and market impact remain outside scope.
