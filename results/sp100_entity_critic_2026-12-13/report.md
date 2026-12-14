# Entity-aware AMAGO critic comparison

## Summary

The entity-aware critic completed the prescribed 20-epoch AMAGO run. It beat the previous same-seed AMAGO policy by 2.55 percentage points in total return, but annual turnover rose from 3.36x to 9.06x, annual volatility increased, maximum drawdown worsened, and Sharpe declined slightly. More importantly, its 31.32% return was almost identical to the ex-post constant-exposure equal-weight result (31.27%). The exact daily-target-exposure equal-weight portfolio returned 31.31%. The evidence does **not** establish a meaningful improvement in stock selection or generalizable investment performance.

The run is a development comparison: the historical test period was already examined. It is not an independent holdout or evidence of readiness for live trading.

## Protocol and original critic investigation

AMAGO 3.4.0; 20 epochs, 4 actors, 252 interaction steps per actor per epoch, 16 training batches per epoch, seed 7, and a 5 bps base transaction cost. We reused the exact cached SEC OEF holdings-derived S&P 100 proxy, daily price panel, chronological splits, observations, entity-aware actor, temporal Transformer, reward, execution simulator, and exploration settings from the previous S&P 100 run. The 2023-12-13 through 2026-12-11 test interval has 752 daily returns.

AMAGO's default continuous `NCritics` receives the temporal state, gamma encoding, and fixed-dimensional action vector. It receives no per-security market observations or IDs, and a coordinate-specific MLP implicitly associates each action coordinate with its fixed position. Simultaneous permutations of securities and associated actions have no invariance guarantee; action gradients can therefore be position-specific. The update uses replay actions for TD learning, sampled actor actions for the online actor objective, and target actor/critic actions for bootstrap targets. We retained AMAGO's critic ensemble, REDQ-style target reduction, PopArt, multiple discount factors, replay masks, losses, optimizer, and target updates.

The replacement critic differentiably decodes AMAGO's internal `[-1,1]` actions through the environment's `[0,1]` cash/equity decoder into actual portfolio weights. Each security representation combines numerical market features, identity, masks, current weight, proposed weight, and proposed change. A shared entity/action network processes those pairs; masked mean and max pooling preserve permutation invariance while representing the whole portfolio. Cash, current portfolio state, market/global features, exposure, turnover, concentration, temporal state, and gamma enter the Q head. A thin custom Agent forwards matching observations into current-action, actor-action, and next-state target critic calls. Target critic parameters are frozen while gradients pass through Q to actor actions.

## Tests and integration

All 32 repository tests passed, including the six focused entity-critic tests. They cover PyTorch/NumPy decoder parity for variable roster counts (including zero), permutation invariance, padding invariance, zero eligible names, economically equivalent raw actions, distinct portfolio sensitivity, finite nonzero action gradients, and the lack of a permutation guarantee in the original AMAGO critic. The actual 20-epoch run exercised replay actions, actor samples, target actions, critic/target updates, batched sequences, checkpoint writing/reloading, and deterministic inference. The loaded policy produced the saved test actions. `critic_scenarios.csv` also exercises deterministic inference against seven alternative economic portfolios.

## Performance comparison

All returns are over the same test window. Turnover is annualized one-way portfolio turnover. Costs are cumulative cost as a fraction of starting equity.

| Strategy | Total return | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Annual turnover | Costs | Mean equity exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Entity critic AMAGO | 31.32% | 9.56% | 8.49% | 1.12 | 1.65 | -9.94% | 0.96 | 9.06x | 0.0162 | 61.22% |
| Previous AMAGO critic | 28.76% | 8.84% | 7.65% | 1.15 | 1.67 | -8.87% | 1.00 | 3.36x | 0.0060 | 58.05% |
| S100EqualWeightDaily | 54.37% | 15.66% | 13.37% | 1.16 | 1.69 | -15.20% | 1.03 | 3.63x | 0.0073 | 100.00% |
| S100EqualWeightBuyHold | 54.84% | 15.78% | 12.86% | 1.20 | 1.76 | -15.75% | 1.00 | 0.43x | 0.0007 | 95.04% |
| S100EqualWeight70Cash | 36.28% | 10.93% | 9.36% | 1.16 | 1.69 | -10.82% | 1.01 | 2.56x | 0.0047 | 70.01% |
| Cash | 0.00% | 0.00% | 0.00% | 0.00 | 0.00 | 0.00% | 0.00 | 0.00x | 0.0000 | 0.00% |
| OEF_S100_ETF_Proxy | 62.30% | 17.62% | 16.93% | 1.04 | 1.52 | -19.80% | 0.89 | 0.34x | 0.0005 | n/a |
| SPYBuyHold | 57.50% | 16.44% | 16.06% | 1.03 | 1.50 | -18.76% | 0.88 | 0.34x | 0.0005 | n/a |
| EqualWeight_ConstantExposureMatched_ExPost | 31.26% | 9.54% | 8.18% | 1.16 | 1.69 | -9.51% | 1.00 | 2.25x | 0.0040 | 61.22% |
| EqualWeight_ExactDailyExposure | 31.31% | 9.56% | 8.49% | 1.12 | 1.64 | -9.95% | 0.96 | 9.01x | 0.0161 | 61.22% |

The constant-exposure equal-weight benchmark matches the agent's mean test exposure and is explicitly ex-post. The daily equal-weight benchmark uses the agent's exact daily target exposure, same eligible names, decoder, simulator, and transaction cost. These are diagnostic comparisons, not untuned investable strategies. New critic minus exact-daily-target-exposure equal weight was +0.006 percentage points total return (31.317% vs. 31.311%); new critic minus constant exposure equal weight was +0.053 points. Under this control, stock selection contributed effectively zero to this test result. This isolates little evidence of stock selection value.

## Policy behavior and learning diagnostics

The untrained deterministic policy returned 23.06% on the test period (initialization diagnostic only); the trained policy returned 31.32%. Validation return was 22.71%. There were 80 training episodes and 320 logged update steps.

- Mean equity exposure: 61.22% (SD 3.90 percentage points); minimum 51.70%, maximum 70.37%.
- Days below 25%, 50%, 75%, and 99% exposure: 0.00%, 0.00%, 100.00%, and 100.00%.
- Mean cash: 38.78%; mean effective holdings: 99.93; average HHI is approximately 0.0100. Thus it held nearly equal weights across eligible stocks.
- Exposure action coordinates from training exploration, deterministic validation, and deterministic test are saved in `raw_exposure_actions.json`. Full raw actions and daily allocations are in the daily CSVs.

| Training metric | First update | Last update | Mean |
|---|---:|---:|---:|
| Actor Loss | 13.63 | 7.962 | 4.35 |
| Critic Loss | 0.03279 | 0.3739 | 0.3 |
| Actor Grad Norm | 0.4869 | 0.4459 | 0.4664 |
| Critic Grad Norm | 0.0137 | 0.576 | 0.2949 |
| TD Error Abs Mean | 0.7118 | 0.4488 | 0.5803 |
| Entity Q Mean | 0.01674 | -0.02418 | -0.003717 |
| Entity Q Std | 0.08513 | 0.03099 | 0.05806 |
| Entity Q Ensemble Disagreement | 0.09005 | 0.01246 | 0.05125 |
| Actor Sampled Q Mean | 0.01657 | -0.02274 | -0.003083 |
| Entity Action Exposure Mean | 0.4817 | 0.5271 | 0.5044 |

Across the 320 updates, mean absolute TD error declined from 0.712 to 0.449 and critic ensemble disagreement from 0.090 to 0.012. Mean Q standard deviation fell from 0.085 to 0.031. These describe optimization behavior; Q values are not calibrated expected returns. Gradient norms are logged in `critic_training_diagnostics.csv`. Critic loss increased over training while TD error declined; no monotonic training metric alone proves improved learning.

### Controlled portfolio Q check

The critic scored seven alternatives at 25 evenly spaced test states: all cash, fully invested equal weight, 50/50 cash/equities, momentum weighted, concentrated top momentum, random diversified, and the actor action. For each scenario, a one-session net log reward was independently computed from the same current holdings and prices with the same 5 bps cost.

| Scenario | Mean critic Q (ensemble and gammas) | Mean next-session net log reward |
|---|---:|---:|
| actor | 0.00275 | 0.062% |
| all_cash | -0.00128 | -0.032% |
| concentrated_top_momentum | 0.00115 | 0.855% |
| fully_invested_equal_weight | 0.00306 | 0.088% |
| half_cash_equal_weight | 0.00200 | 0.047% |
| momentum_weighted | 0.00070 | -0.091% |
| random_diversified | 0.00240 | 0.104% |

The average within-state Spearman correlation between Q rankings and realized one-session rewards was 0.28 (median 0.36). This weak positive signal over just 25 states and seven choices is noisy; the critic assigned the highest average Q to equal weight, not to the scenario with the highest realized average next-session reward. It does not establish calibrated or reliably useful Q estimates. Complete sampled scenario Q, target exposure, and next-session reward rows are in `critic_scenarios.csv`; grouped statistics are in `critic_scenario_summary.json`.

## Cost sensitivity and market conditions

The same deterministic policy was replayed under alternative fees; actions were held fixed.

| Fee (bps) | Total return | CAGR | Sharpe | Max drawdown | Annual turnover | Total costs / initial equity |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 31.32% | 9.56% | 1.12 | -9.94% | 9.06x | 0.0162 |
| 10 | 29.56% | 9.07% | 1.06 | -10.01% | 9.05x | 0.0321 |
| 25 | 24.44% | 7.60% | 0.91 | -10.21% | 9.03x | 0.0785 |

Calendar-year and backward-looking SPY 20-session trend slices are descriptive; calendar 2023 contains only 12 test returns. Trend-slice returns compound only the sessions belonging to each category, and the slices overlap, so neither should be read as an independent trial.

| Period | Days | Return | Annualized volatility | Sharpe | Mean exposure |
|---|---:|---:|---:|---:|---:|
| Calendar 2023 | 12 | 2.11% | 7.15% | 6.18 | 58.61% |
| Calendar 2024 | 252 | 11.88% | 6.68% | 1.71 | 61.57% |
| Calendar 2025 | 250 | 10.70% | 10.48% | 1.03 | 60.94% |
| Calendar 2026 | 238 | 3.83% | 7.94% | 0.54 | 61.26% |
| SPY nonpositive trailing 20-session return | 220 | -13.17% | 12.71% | -1.21 | 63.03% |
| SPY positive trailing 20-session return | 532 | 51.23% | 5.82% | 3.40 | 60.47% |

## Computational cost

The model contains 959,360 parameters. The 20-epoch training and initial/final policy evaluation took 126.6 seconds in this environment (NVIDIA GeForce RTX 5070); the separate seven-scenario critic probe ran afterward.

## Limitations and interpretation

- The roster is a quarterly SEC OEF holdings reconstruction, not verified official point-in-time S&P 100 membership; two snapshots are absent in this historical range. Filing/publication timing is delayed, but residual survivorship and proxy errors remain.
- Prices are free Yahoo Finance adjusted closes with incomplete historic name coverage. Missing next-close prices conservatively write off affected holdings. Daily files contain writeoff amounts; their cost is embedded in returns.
- Trading at daily closes is idealized. The simulator charges turnover-based fees but does not model spread, market impact, partial fills, taxes, borrow, or intraday execution.
- One seed was run. Five-seed replication was not conducted, so uncertainty across seeds is unknown. The tested historical interval is development data, and no performance claim should be generalized to a future market.
- This is simulated research only. No broker is connected and no trades are sent.

## Artifacts

This directory contains the trained checkpoint and state dict; initial, validation, and test action records; benchmark daily records; all-stock average/standard-deviation weights; per-update training metrics; scenario Q/reward checks; fee sensitivity; market-condition slices; metrics; and plots. See `cumulative_value.png`, `daily_exposure.png`, `stock_cash_allocations.png`, and `drawdown.png`. The full cached data remains under `data/sp100_proxy/`.
