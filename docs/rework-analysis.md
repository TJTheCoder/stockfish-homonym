# Repository structure and research status

## Integrated implementation

All installable Python code is under `stockfish_homonym/`. The reinforcement-learning runtime is in `stockfish_homonym/rl/`, beside the market environments, data loaders, backtest tools, and training entry points. Internal imports use this project namespace, and the project wheel includes the runtime. There is no separate RL package to install. The MIT notice required by the integrated source remains at `stockfish_homonym/rl/LICENSE`.

The runtime contains the sequence encoders, actor and critic networks, replay dataset, environment adapters, experiment runner, and command-line helpers used by the trading experiments. The market-specific modules implement portfolio allocation, daily and intraday execution, universe handling, and cost-aware backtests.

## Research status on 2026-12-27

The most recent [three-seed manager report](../results/daytrade_sp500_nasdaq_listed_5y/amago_seed59_61_statistical_evidence.json) uses the same 251-session test block for every seed and models 5 basis points of turnover cost. Test Sharpe was -1.65, -2.48, and -2.67; terminal returns were -31.0%, -46.1%, and -57.2%. All three runs failed to carry their validation results into the test period. These are negative results and are retained as evidence; they do not support the requested 1.5 Sharpe target.

The latest [sequential Rule 201 result](../results/daytrade_sp500_nasdaq_listed_5y/rule201_sequential_fold2_evidence.json) on that period reported 1.4896 annualized Sharpe, 16.5% terminal return, and -8.4% maximum drawdown. Its 20-session HAC Sharpe was 1.32, and the 95% moving-block Sharpe interval crossed zero. It is below the target and remains uncertain. The shared test interval has been inspected repeatedly, so repeated seeds and resampled blocks are not independent market evidence.

The current research weakness is generalization and execution sensitivity: validation-selected RL policies can reverse sign on the final block, and cost, borrow, and stale-signal stresses reduce otherwise attractive point estimates. A new three-seed short-only RL retraining with the daily Rule 201 proxy produced test Sharpe -0.62, -0.31, and -0.98 at 25 bp per side; mean terminal return was -50.0%, and drawdowns ranged from -57.4% to -65.2%. At 5 bp, Sharpe ranged from 0.84 to 1.37, still below 1.5. These are unacceptable results for the stated target; the details and paired unmasked diagnostic are in the [2026-12-27 retraining report](../results/daytrade_sp500_nasdaq_listed_5y/rule201_masked_rl_retraining_20261227.md) and [JSON evidence](../results/daytrade_sp500_nasdaq_listed_5y/rule201_masked_rl_retraining_20261227.json). Preserve these diagnostics when changing strategy code; do not summarize validation-only performance as a successful backtest.

A follow-up validation-only run raised the price floor to $10 and trailing dollar ADV floor to $50 million, diversified to eight positions, and cut gross exposure to 50%. All three seeds were still strongly negative on validation (Sharpe -2.52 to -2.95), so that candidate was rejected before test replay. Its [validation report](../results/daytrade_sp500_nasdaq_listed_5y/rule201_liquid_rl_validation_20261227.md) and [JSON evidence](../results/daytrade_sp500_nasdaq_listed_5y/rule201_liquid_rl_validation_20261227.json) preserve the result.

An adaptive exposure rule also failed after validation selection. Among 15
trailing-Sharpe and volatility-target combinations, the best validation rule
scored 1.868; it then scored 1.010 Sharpe on the saved test interval, with
-41.4% maximum drawdown and a 0.880 HAC-20 Sharpe. Its five-session
block-bootstrap interval was [-0.45, 2.95]. This reduced drawdown relative to
the unsized stream but worsened Sharpe and remains statistically inconclusive;
the [screen report](../results/daytrade_sp500_nasdaq_listed_5y/rule201_adaptive_risk_screen_20261227.md)
records the rejected rule and exact inputs.

## Execution-aware RL short eligibility

The daily RL short environment previously received adjusted opens, closes, and volume but not daily lows. It could therefore train and score short selections that later failed the project’s daily-OHLC Rule 201 trigger proxy. `DayTradePortfolioEnv` now accepts `rule201_trigger_drop_pct`; for a signal observed after session *t*, it removes a short candidate when the session low is at least that percentage below the previous close. Missing low or previous-close data fails closed. The setting is applied consistently to training, checkpoint validation, test replay, fee replays, and the momentum and random controls, and the action trace records blocked and unknown symbols. New short CLI runs default to the 10% proxy; a counterfactual without it requires the explicit `--disable-rule201-trigger-proxy` flag.

This is deliberately the same conservative availability proxy used by the factor research. Rule 201 limits execution price relative to the current national best bid after a 10% circuit-breaker decline; it is not a blanket ban on short sales ([SEC Rule 201 FAQ](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7)). Daily OHLC data cannot establish whether an order above the bid was executable, so this mask is a sensitivity model and cannot replace quote-level replay. The three-seed 25 bp-per-side retraining batch finished on the existing split and failed; the paired same-checkpoint replay without the mask reports Sharpe 2.52, but 99.3% of its selected position slots match the proxy-flagged set. That unmasked number is not a valid execution result. The repeated dates diagnose implementation sensitivity and seed instability, not fresh market confirmation.

The repository already contains a normalized NBBO replay and a NYSE Daily TAQ adapter. The workspace has no licensed multi-year NBBO files or market-data credentials; the free one-day TAQ sample only validates parsing. The [TAQ and execution-data review](../results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md) records the data gap and the quote-level acceptance criteria, so the next execution improvement requires licensed historical quotes rather than another OHLC-only score adjustment.

## Storage cleanup

The first cleanup pass removed 786 regenerable FIFO replay-buffer files (4.424 GiB), 79 older full training-state snapshots (1.430 GiB), and 79 older policy snapshots (0.692 GiB). The 2026-12-27 follow-up removed another 172 obsolete policy, epoch, and optimizer checkpoint payloads (1.286 GiB). Their original paths, byte sizes, and SHA-256 hashes are in the [cleanup manifest](../results/checkpoint_cleanup_manifest_20261227.json).

The removed files were ignored local artifacts. Experiment configs, reports, metrics, daily returns, and action traces remain available; no serialized model checkpoints remain under `results/` or `artifacts/`. Regenerate weights by training again if a future experiment needs them. Generated build, install, test, and Python cache directories were also removed. Keep compact metrics and execution traces as research evidence; regenerate replay buffers and model weights when training resumes.
