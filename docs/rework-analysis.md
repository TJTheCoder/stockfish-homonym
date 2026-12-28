# Repository structure and research status

## Integrated implementation

All installable Python code is under `stockfish_homonym/`. The reinforcement-learning runtime is in `stockfish_homonym/rl/`, beside the market environments, data loaders, backtest tools, and training entry points. Internal imports use this project namespace, and the project wheel includes the runtime. There is no separate RL package to install. The MIT notice required by the integrated source remains at `stockfish_homonym/rl/LICENSE`.

The runtime contains the sequence encoders, actor and critic networks, replay dataset, environment adapters, experiment runner, and command-line helpers used by the trading experiments. The market-specific modules implement portfolio allocation, daily and intraday execution, universe handling, and cost-aware backtests.

## Research status on 2026-12-28

The most recent [three-seed manager report](../results/daytrade_sp500_nasdaq_listed_5y/rl_seed59_61_statistical_evidence.json) uses the same 251-session test block for every seed and models 5 basis points of turnover cost. Test Sharpe was -1.65, -2.48, and -2.67; terminal returns were -31.0%, -46.1%, and -57.2%. All three runs failed to carry their validation results into the test period. These are negative results and are retained as evidence; they do not support the requested 1.5 Sharpe target.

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

A downside-risk reward term was added and screened on the same matched short
universe. Across seeds 96 and 97, the mean validation Sharpe fell from -2.851
with the original log-growth reward to -3.767 with a squared-negative-return
penalty; the second seed's return and drawdown also deteriorated. This
validation-only candidate was rejected without replaying the repeatedly used
test interval. The [screen report](../results/daytrade_sp500_nasdaq_listed_5y/downside_reward_validation_20261227.md)
and [checkpoint-level JSON](../results/daytrade_sp500_nasdaq_listed_5y/downside_reward_validation_20261227.json)
retain the paired results and exact protocol.

A matched long-only RL run also failed at 25 bp per side: seeds 96 and 97
scored -4.98 and -6.43 validation Sharpe, with -57.7% and -71.9% returns.
Replaying the same selected checkpoints at 5 bp and 0 bp per side improved
their scores but still left mean Sharpe at -1.60 and -0.60. The policy was
negative even before costs, so it was rejected before test replay. The
[validation report](../results/daytrade_sp500_nasdaq_listed_5y/long_only_rl_validation_20261227.md)
and [JSON evidence](../results/daytrade_sp500_nasdaq_listed_5y/long_only_rl_validation_20261227.json)
include all selected and per-checkpoint metrics.

The long-only screen exposed a deterministic-action mismatch: manager
inference forced exactly `top_k` names even though the actor emits Bernoulli
selection probabilities, and the environment kept full exposure when only a
few names were selected. A learned global trade gate now controls the basket
count, and gross exposure scales with that count. With a neutral initial gate,
paired validation Sharpes were 0.332 and 0.418 at 5 bp costs; both seeds chose
exactly two names every session, seed 96 selected epoch 0, and both five-session
bootstrap intervals included negative Sharpe. This improved the earlier long
pair's point returns but did not make the gate adaptive or reach the target.
The actor now also accepts a causal training-normalized 20-session daily range
feature. Its paired short-side range-prior screen produced validation Sharpes
of 4.95 and 5.24 at 5 bp, but the same frozen checkpoints fell to 0.62 and 0.71
with a $10 price floor and $50M ADV, and -0.45 and -0.27 after excluding 889
symbols with reverse-split histories. One stale session left Sharpe at 2.14 and
2.28 with roughly -30% maximum drawdown. The 10% opening-gap screen blocked
28 entries per seed but left the headline point estimates above 4.7; this does
not cure the concentration and corporate-action dependence. The
[execution-stress report](../results/daytrade_sp500_nasdaq_listed_5y/rl_range_prior_execution_stress_20261227.md)
preserves the frozen-checkpoint traces and bootstrap evidence, and the
[selection-gate diagnostic](../results/daytrade_sp500_nasdaq_listed_5y/rl_selection_gate_diagnostic_20261227.md)
records the neutral-gate comparison. Neither candidate is cleared for trading.

## Execution-aware RL short eligibility

The daily RL short environment previously received adjusted opens, closes, and volume but not daily lows. It could therefore train and score short selections that later failed the project’s daily-OHLC Rule 201 trigger proxy. `DayTradePortfolioEnv` now accepts `rule201_trigger_drop_pct`; for a signal observed after session *t*, it removes a short candidate when the session low is at least that percentage below the previous close. Missing low or previous-close data fails closed. The setting is applied consistently to training, checkpoint validation, test replay, fee replays, and the momentum and random controls, and the action trace records blocked and unknown symbols. New short CLI runs default to the 10% proxy; a counterfactual without it requires the explicit `--disable-rule201-trigger-proxy` flag.

This is deliberately the same conservative availability proxy used by the factor research. Rule 201 limits execution price relative to the current national best bid after a 10% circuit-breaker decline; it is not a blanket ban on short sales ([SEC Rule 201 FAQ](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7)). Daily OHLC data cannot establish whether an order above the bid was executable, so this mask is a sensitivity model and cannot replace quote-level replay. The three-seed 25 bp-per-side retraining batch finished on the existing split and failed; the paired same-checkpoint replay without the mask reports Sharpe 2.52, but 99.3% of its selected position slots match the proxy-flagged set. That unmasked number is not a valid execution result. The repeated dates diagnose implementation sensitivity and seed instability, not fresh market confirmation.

The optional `--rule201-open-gap-drop-pct` sensitivity also removes a selected short at fill time when the next-session open is already down by the configured amount from the prior close. It blocked 28 entries for each range-prior seed at 10%, about 4.9% and 5.6% of selected entries. The remaining high point estimates are not sufficient evidence: the same frozen policy loses most of its Sharpe under the $50M ADV screen and turns negative after the retrospective reverse-split exclusion. This opening-gap proxy is also based on adjusted daily OHLC and does not establish executable prices.

The daily RL market factory now accepts `--reverse-split-actions` and passes a dated as-traded price proxy into eligibility while keeping the adjusted OHLC data for return calculation and the split-invariant `close * volume` ADV series. This fixes a missing adjustment in RL training and replay, but the available 1,646-row event file covers reverse splits only and is incomplete. The paired strict-screen seeds 106 and 107 (minimum price $20, ADV $100M, 5 bp, 5% borrow) selected only 0.397 and 0.272 validation Sharpe; frozen test Sharpe was -0.056 and 0.623 at zero added lag, then -0.524 and -0.593 with one stale session. Both seeds lost money at 25 bp. The one-lag 5-session block-bootstrap probabilities of Sharpe ≥ 1.5 were 0.1% for each seed. The [split-aware report](../results/daytrade_sp500_nasdaq_listed_5y/rl_split_aware_price20_adv100_report.md) and per-seed archives preserve the selected weights, hashes, costs, return streams, and bootstrap evidence. This corrects the screening input but does not rescue the RL result or make the dataset a clean holdout.

A ten-seed validation-only batch relaxed the screen to $10 and $50M ADV. Mean selected Sharpe was -0.046, median -0.084, and mean return -17.72%; all ten returns were negative, mean maximum drawdown was -44.32%, and no seed reached Sharpe 1.5. Five-session bootstrap probabilities of Sharpe ≥ 1.5 ranged from 7.1% to 20.8%, conditional on the same validation interval and checkpoint search. An equal-weight ensemble of all ten also failed at -0.040 Sharpe, -17.09% return, and -42.45% maximum drawdown; it was not replayed on test data. The [validation report](../results/daytrade_sp500_nasdaq_listed_5y/rl_split_aware_price10_adv50_validation_report.md), [ensemble archive](../results/daytrade_sp500_nasdaq_listed_5y/rl_split_aware_price10_adv50_validation_ensemble/), and ten per-seed archives retain the metrics and configurations.

A fixed-checkpoint confidence threshold was then tested at 0.05–0.90 on strict-screen seeds 106 and 107. The baseline threshold of zero remained best on both seeds by Sharpe and return; higher thresholds either reduced returns sharply or left the policies in cash. The [threshold report](../results/daytrade_sp500_nasdaq_listed_5y/rl_confidence_gate_price20_adv100_report.md) retains all 14 validation-only replays and their daily streams.

A separate long-only screen used eight positions, 50% exposure, a $20 price floor, $100M trailing ADV, a modest 0.25 momentum prior, and no learned ticker embeddings. Seeds 120 and 121 selected -1.070 and -0.646 validation Sharpe, respectively, with -14.2% and -15.3% returns. Five-session bootstrap probabilities of Sharpe ≥ 1.5 were 0.12% and 0.26%; neither checkpoint was tested on the repeatedly reused later block. The [long-only validation report](../results/daytrade_sp500_nasdaq_listed_5y/rl_long_momentum_split_aware_validation_report.md) and per-seed archives preserve the results.

A separate hourly screen used the available 2024-12-24–2026-12-24 S&P 500 panel (504 current-roster symbols), with a 100-session validation interval and a later 100-session block left unevaluated. Two frozen long-only RL seeds scored -7.03 and -9.54 Sharpe after 10 bp per-side costs; their exact-checkpoint zero-cost replays scored 0.29 and -0.80. A fixed volatility-adjusted hourly momentum rule scored 0.45, while two reversal rules lost. This evidence rejects the current hourly policies and does not establish executable performance; the [hourly report](../results/daytrade_sp500_60m_2y/rl_hourly_validation_report.md) contains the protocol, costs, confidence intervals, threshold replays, and archived return streams.

The no-identity hourly follow-up selected -2.93 and -5.31 validation Sharpe at 10 bp. Its frozen fee sweep found one seed at 1.69 Sharpe under 1 bp, then 0.78 at 2.5 bp and -0.08 at 5 bp; the second seed was negative even at zero fee. This is not a stable signal, so the later block remains closed. The [ablation report](../results/daytrade_sp500_60m_2y/rl_hourly_noidentity_ablation_report.md) preserves both trained seeds and all fee replays.

A small 0.005 selection-persistence prior cut seed205 turnover to 1.42x per session, but seed206 remained at 2.37x. Their 10 bp validation Sharpes were -1.09 and -7.44; frozen 5 bp results were 0.16 and -3.32, respectively. The [persistence report](../results/daytrade_sp500_60m_2y/rl_hourly_persistence005_report.md) retains both runs and fee replay. A 0.25 causal volatility-adjusted 78-bar momentum actor prior then selected -1.58 and -1.55 Sharpe at 10 bp in seeds 207 and 208, with 5-session bootstrap probabilities of Sharpe ≥ 1.5 near 4% for each. Adding same-seed persistence did not help: 10 bp Sharpe was -1.46 and -1.65, frozen 5 bp Sharpe was 0.11 and 0.01, and a one-extra-hour-bar delay at 5 bp produced -1.06 and -1.03. The [factor-prior report](../results/daytrade_sp500_60m_2y/rl_hourly_factorprior025_report.md) and [paired persistence follow-up](../results/daytrade_sp500_60m_2y/rl_hourly_factorpersist_report.md) retain full validation evidence; the later block remains closed.

The repository already contains a normalized NBBO replay and a NYSE Daily TAQ adapter. No market-data API credential is present in the current environment, and the workspace has no licensed multi-year NBBO files; the free one-day TAQ sample only validates parsing. Massive documents five years of aggregate bars on its Starter plan but lists historical NBBO quote access under Advanced, so longer OHLCV history alone will not fill the quote-level execution gap ([Massive history and plan coverage](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have)). The [TAQ and execution-data review](../results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md) records the quote-level acceptance criteria.

## Broker and regulatory execution gaps

The simulator is not a broker-compliance model. The SEC's Rule 201 restriction is evaluated against the current national best bid after a 10% intraday decline and applies for the rest of that session and the following session; a daily low and next open cannot establish whether a particular short order was permissible or executable. Regulation SHO also requires a documented locate before a short sale, which this dataset does not model ([SEC Regulation SHO overview](https://www.sec.gov/investor/pubs/regsho.htm)). FINRA's replacement intraday-margin requirements took effect June 4, 2026, with firms allowed to transition through October 20, 2027; implementation and house requirements vary by broker, and are not in this backtest ([FINRA intraday-margin overview](https://syndication.finra.org/content/understanding-new-intraday-margin-requirements)). These broker-specific constraints are another reason the OHLC results cannot establish live execution readiness.

## Storage cleanup

The first cleanup pass removed 786 regenerable FIFO replay-buffer files (4.424 GiB), 79 older full training-state snapshots (1.430 GiB), and 79 older policy snapshots (0.692 GiB). The 2026-12-27 follow-up removed another 172 obsolete policy, epoch, and optimizer checkpoint payloads (1.286 GiB). Their original paths, byte sizes, and SHA-256 hashes are in the [cleanup manifest](../results/checkpoint_cleanup_manifest_20261227.json).

The latest pass also removed 46 orphaned training-state fragments (354,600 bytes) and the obsolete untracked synthetic run under `artifacts/overnight_2026-12-14_0040` (3 files, 21,075 bytes). The [cleanup manifest](../results/checkpoint_cleanup_manifest_20261227.json) records hashes for the 46 training-state files and identifies the separate untracked-artifact removal. Generated build, install, test, and Python cache directories were also removed. The rejected split-aware run now retains one selected policy per seed (22.9 MB total) because those exact weights are needed to reproduce its frozen and lagged replays; replay buffers and optimizer states were deleted after the validation artifacts were archived.

On 2026-12-28, six completed, validation-rejected temporary runs (short seeds 110, 111, 114, and 115; long-momentum seeds 120 and 121) were removed after byte-for-byte verification of their five compact archived result files. This removed 276 temporary files totaling 3,311,909,935 bytes, including replay buffers and model/optimizer checkpoints; the [temporary-run cleanup manifest](../results/training_temp_cleanup_20261228.json) records each path, size, hash, and archive destination.

The same day, fourteen completed confidence-threshold validation replays were archived byte-for-byte and their 98 temporary output files (638,673 bytes) were removed. Their configs, checkpoint scores, decisions, selected return streams, and evidence remain in the [threshold archive](../results/daytrade_sp500_nasdaq_listed_5y/rl_confidence_gate_price20_adv100_validation/); the [cleanup manifest](../results/confidence_gate_temp_cleanup_20261228.json) records file hashes and destinations.

The hourly seed 201/202 runs were then archived and their 162 temporary files (2,788,507,692 bytes) were removed after SHA-256 verification of every preserved artifact. This removed replay buffers, optimizer states, and redundant checkpoints; selected policies, validation returns, decisions, metrics, configs, hourly factor streams, and threshold replays remain in the [hourly archive](../results/daytrade_sp500_60m_2y/rl_hourly_validation/). The [hourly cleanup manifest](../results/hourly_rl_temp_cleanup_20261228.json) records each original path, size, hash, and archive destination where retained.

The same cleanup removed the 152 temporary threshold/factor replay files and helper scripts (1,925,563 bytes) after matching each archived output to its recorded SHA-256. The [replay cleanup manifest](../results/hourly_replay_temp_cleanup_20261228.json) lists the retained archive path for every removed replay result.

The two completed hourly no-identity training runs then had 161 temporary files (2,788,444,375 bytes) removed after verifying their 16 compact archived artifacts; replay buffers and redundant optimizer/checkpoint state were discarded. The [seed cleanup manifests](../results/hourly_noidentity_seed203_cleanup_20261228.json) and [seed204 cleanup manifest](../results/hourly_noidentity_seed204_cleanup_20261228.json) record file hashes and archived destinations. The 10 frozen fee replays plus their queue configuration removed another 61 temporary files (1,038,346 bytes) after exact archive verification; see the [fee replay cleanup manifest](../results/hourly_noidentity_fee_replay_cleanup_20261228.json).

The persistence-prior runs removed another 163 temporary training files totaling 2,788,555,195 bytes after verifying their 16 archived evaluation artifacts. The two 5 bp replays and queue config removed 15 additional temporary files (227,012 bytes) after hash verification. The [seed205 cleanup manifest](../results/hourly_persistence005_seed205_cleanup_20261228.json), [seed206 cleanup manifest](../results/hourly_persistence005_seed206_cleanup_20261228.json), and [replay cleanup manifest](../results/hourly_persistence005_replay_cleanup_20261228.json) preserve the original file hashes and archive destinations.

The hourly factor-prior and same-seed zero-prior runs, their 16 frozen fee replays, and four one-extra-bar lag replays removed 464 temporary files totaling 5,579,269,593 bytes after hashing the selected policies, configs, validation metrics, return streams, and decisions. The 24 cleanup manifests are indexed in the [factor-prior archive](../results/daytrade_sp500_60m_2y/rl_hourly_factorprior025/archive_index.json).
