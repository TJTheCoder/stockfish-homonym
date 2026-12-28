# Controlled Stockfish RL market-exposure experiment

**Status:** Eight-dimensional Stockfish RL was trained from scratch and evaluated on the same historical test period used by the seven-dimensional baseline. This is a development comparison, not an independent held-out test.

## Protocol

- Data: 3,663 synchronized daily bars, 2012-05-18 through 2026-12-11; M7 plus SPY.
- Split: train through 2021-02-10, validation through 2024-01-10, shared test returns 2024-01-12 00:00:00 through 2026-12-11 00:00:00 (732 days).
- Stockfish RL budget and seed: 20 epochs, 4 actors, 252 steps per actor per epoch, 16 batches per epoch, seed 7; 5 bps transaction cost.
- Action: `Box(0, 1, shape=(8,))`; first coordinate is exposure, next seven are relative stock preferences. The continuous wrapper was verified to map actor `[-1, 1]` outputs back into the environment `[0, 1]` Box.

## Shared test-period comparison

| Strategy | Total return | CAGR | Annual volatility | Sharpe | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|---:|---:|
| Stockfish RL 8D | 63.55% | 18.46% | 18.78% | 1.00 | -20.94% | 2.77x |
| Stockfish RL 7D baseline | 94.25% | 25.68% | 26.36% | 1.00 | -28.90% | 4.02x |
| EqualWeightBuyHold | 75.73% | 21.42% | 28.19% | 0.83 | -30.41% | 0.34x |
| DailyRebalancedEqualWeight | 95.37% | 25.93% | 26.89% | 0.99 | -29.02% | 3.59x |
| SPYBuyHold | 52.83% | 15.72% | 16.18% | 0.98 | -18.76% | 0.34x |
| SPY200DayTrend | 66.12% | 19.09% | 21.97% | 0.91 | -21.41% | 6.33x |
| Cash | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% | 0.00x |

## Exposure and allocation behavior

Realized exposure mean 0.696, standard deviation 0.007, minimum 0.672, maximum 0.722.
Share of test days below each exposure cutoff: 25%: 0.0%, 50%: 0.0%, 75%: 100.0%, 99%: 100.0%.

Exposure action summary (mean / standard deviation / min / max; Box scale [0, 1]):
- Training policy before exploration: 0.603 / 0.138 / 0.082 / 0.981.
- Training after epsilon-greedy exploration: 0.602 / 0.161 / 0.000 / 1.000.
- Deterministic test policy: 0.695 / 0.006 / 0.675 / 0.712 (raw normalized mean 0.391).

| Stock | Mean portfolio weight | Standard deviation |
|---|---:|---:|
| AAPL | 9.36% | 0.16% |
| MSFT | 9.92% | 0.20% |
| NVDA | 11.74% | 0.35% |
| AMZN | 12.36% | 0.25% |
| GOOGL | 9.77% | 0.24% |
| META | 7.40% | 0.21% |
| TSLA | 9.00% | 0.31% |

## Training and validation

Training completed 80 episodes; episode total return mean/std/min/max: 21.66% / 16.77% / -9.20% / 64.76%.
Validation Stockfish RL 8D: 43.69% total return, Sharpe 0.67, max drawdown -36.32%; baseline Stockfish RL7: 67.02%, Sharpe 0.71, max drawdown -47.32%.

Raw normalized policy and exploration-perturbed actions are recorded by training step. Deterministic validation and test raw outputs and mapped Box actions are in the corresponding daily action CSVs. The exploration wrapper uses the same epsilon-greedy schedule as the prior run.

## Plots

- `cumulative_portfolio_value.png`
- `daily_market_exposure.png`
- `stock_and_cash_allocations.png`
- `drawdown.png`

## Files

All outputs are in this run's isolated results directory; previous experiments were left unchanged. Raw trace files include `training_policy_and_exploration_actions.csv`, `training_exploration_daily_steps.csv`, and deterministic validation/test action CSVs.

## Limitations

The test range has already been used for the previous 7D experiment and this is a controlled development comparison. Current M7 constituents are applied historically (survivorship bias); the experiment uses adjusted daily prices and omits taxes, spreads beyond the fixed 5 bps fee, market impact, and brokerage fills. It is not a live-trading system.
