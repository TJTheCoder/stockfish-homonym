# Repository structure and research status

## Integrated implementation

All installable Python code is under `stockfish_homonym/`. The reinforcement-learning runtime is in `stockfish_homonym/rl/`, beside the market environments, data loaders, backtest tools, and training entry points. Internal imports use this project namespace, and the project wheel includes the runtime. There is no separate RL package to install. The MIT notice required by the integrated source remains at `stockfish_homonym/rl/LICENSE`.

The runtime contains the sequence encoders, actor and critic networks, replay dataset, environment adapters, experiment runner, and command-line helpers used by the trading experiments. The market-specific modules implement portfolio allocation, daily and intraday execution, universe handling, and cost-aware backtests.

## Research status on 2026-12-27

The most recent [three-seed manager report](../results/daytrade_sp500_nasdaq_listed_5y/amago_seed59_61_statistical_evidence.json) uses the same 251-session test block for every seed and models 5 basis points of turnover cost. Test Sharpe was -1.65, -2.48, and -2.67; terminal returns were -31.0%, -46.1%, and -57.2%. All three runs failed to carry their validation results into the test period. These are negative results and are retained as evidence; they do not support the requested 1.5 Sharpe target.

The latest [sequential Rule 201 result](../results/daytrade_sp500_nasdaq_listed_5y/rule201_sequential_fold2_evidence.json) on that period reported 1.4896 annualized Sharpe, 16.5% terminal return, and -8.4% maximum drawdown. Its 20-session HAC Sharpe was 1.32, and the 95% moving-block Sharpe interval crossed zero. It is below the target and remains uncertain. The shared test interval has been inspected repeatedly, so repeated seeds and resampled blocks are not independent market evidence.

The current research weakness is generalization and execution sensitivity: validation-selected RL policies can reverse sign on the final block, and cost, borrow, and stale-signal stresses reduce otherwise attractive point estimates. Preserve those diagnostics when changing strategy code; do not summarize validation-only performance as a successful backtest.

## Storage cleanup

On 2026-12-27, the cleanup removed 786 regenerable FIFO replay-buffer files (4.424 GiB), 79 older full training-state snapshots (1.430 GiB), and 79 older policy snapshots (0.692 GiB). The newest training state and policy snapshot in each affected run were retained. Historical datasets, reports, metrics, daily action and fill traces, and final policy files remain in place.

The Git ignore rules exclude future replay buffers, serialized checkpoint files, and compressed action traces from commits. Keep compact metrics and execution traces as research evidence; regenerate replay buffers when training resumes.
