# Stockfish Homonym overnight learning investigation

**Run:** 2026-12-14, result directory `results/overnight_2026-12-14_0040/`
**Code baseline:** `ae8e6c48a610ed2366711fc8c4f12e5541d2f620`
**Framework:** AMAGO 3.4.0; PyTorch 2.11.0; NumPy 2.2.6; Gymnasium 0.29.1
**Hardware:** NVIDIA GeForce RTX 5070 (12 GB); 24 GiB system RAM; 16 CPU cores.

## Executive result

The experiment shows that AMAGO can learn some deliberately clear synthetic signals, especially market exposure in an observable regime and winner selection in a four-stock task. It does not show reliable stock selection on the historical S&P 100 proxy. On the historical development-test interval, both long-trained policies were almost equal-weight portfolios; their returns were statistically indistinguishable from equal-weight portfolios following the same daily exposure path.

Pooled training completed 1,000 epochs / 16,000 optimizer updates. Validation selected epoch 210. The selected policy returned 45.21% on the previously examined test interval, but exact daily exposure-matched equal weight returned 45.16%. The annualized paired difference was 0.012 percentage points (five-session block-bootstrap 95% interval −0.037 to +0.059 pp).

Attention training was interrupted after the epoch-440 AMAGO resumable state (7,140 updates); it did not reach the planned 750-epoch comparison point or 1,000-epoch target. Validation selected epoch 330. On the same test interval it returned 40.58%, versus 40.30% for exact daily exposure-matched equal weight. The annualized paired difference was 0.068 pp (95% interval −0.029 to +0.168 pp). The confidence interval includes zero.

The requested eight-hour work envelope was exceeded while the attention run remained active. The attention run ended before the intended stop milestone; its last AMAGO state, policy checkpoints, validation history, and recovered complete log rows are preserved. No test results were used to select either checkpoint. This is a development comparison on a repeatedly examined test period, not a fresh independent holdout.

## What changed and how the experiment was controlled

Added reusable synthetic markets A–F and a runner that reuses the existing Stockfish Homonym environment, economic decoder, actor, entity-aware critic, AMAGO replay, and objectives. The historical runner adds separate train, validation, and test reporting, regular AMAGO resumable states, validation-selected policy checkpoints, test milestone evaluation, and continuously streamed training/exploration diagnostics. The historical benchmark evaluator computes fee sensitivity, exposure-matched comparisons, standard investable references, and paired five-session block-bootstrap uncertainty.

For the historical comparison, the data, chronological splits, observations, reward, decoder, transaction costs, architecture configurations, seed (7), actor/critic training settings, and 5,040-step exploration anneal were held fixed. The primary changed variable was training duration; pooled and cross-sectional attention were trained as separate runs from scratch. Selection used maximum deterministic full-validation net log growth. Test-period policies were evaluated only after that selection.

The fixed exploration schedule uses base epsilon 0.5 to 0.05 over 5,040 actor steps per actor. AMAGO's existing per-rollout random multiplier was retained (uniform 0–1), so realized late-run epsilon values are often below the nominal 0.05 endpoint. No structured-exploration pilot or hyperparameter tuning was mixed into the primary runs.

### Data and splits

The cache contains 3,758 daily rows from 2012-01-03 through 2026-12-11, with 159 security IDs across history and a dynamic universe capacity of 128 (101 names in the reported test-period portfolio). Chronological split endpoints are train through 2020-12-15, validation through 2023-12-12, and test 2023-12-13 through 2026-12-11 (752 sessions). The cached data is the project’s holdings-derived S&P 100 proxy, not an official index series. The test interval is the same interval used by the earlier Stockfish Homonym reports.

The source manifest is `results/sp100_cross_attention_2026-12-13/data_manifest.json`; run-specific data, versions, settings, and source hashes are in each historical run’s `manifest.json`.

## Synthetic learning checks

Independent price paths were used for synthetic train, validation, and test periods. Task A keeps the profitable security identity fixed across those paths; the separate identity-generalization stress run changes it. Results below are the validation-selected policy on the independent synthetic test path.

| Task | AMAGO result | Simple reference | Finding |
|---|---:|---:|---|
| A: obvious winner, four names | Pooled +13.28%, 20.8% exposure, 1.56 effective holdings; attention +9.75%, 27.6% exposure, 2.46 holdings | Equal weight −8.98%; oracle +132.29% | Learns to allocate substantially more to the fixed winner, though it does not reach the oracle. Pooled’s mean test weight on the winner was 16.4%, versus about 1.0–2.3% per other name. |
| B: all names decline | −1.52%, 2.0% exposure | Cash 0%; equal weight −52.15% | Learns cash preservation. |
| C: predictable rotating winner | −3.39%, 22.7% exposure, 3.99 holdings | Equal weight −12.99%; oracle +97.73% | Risk reduction helps against equal weight, but the agent does not learn the rotation. Winner was the largest position on 76% of days, but mean winner weight was only 6.0% versus 5.6% per nonwinner. |
| D: observable market regimes | +23.28%, 48.8% mean exposure | Equal weight −5.37%; oracle +27.26% | Strongest result: exposure averaged 86.8% in favorable regimes and 10.8% in unfavorable regimes on the independent test path. |
| E: changing identity, ordering, and profitable behavior | −3.67%, 24.6% exposure, 3.99 effective holdings | Equal weight −13.86%; oracle +85.93% | Corrected 100-epoch run stayed negative (test Sharpe −3.42). The winner was largest on 79.3% of days, but mean winner weight was 6.55% versus 6.01% per nonwinner. |
| F: no predictable opportunity, seed 7 | −2.75%, 53.5% exposure | Cash 0%; equal weight −4.11% | No reliable cash or selection behavior. |
| F: no predictable opportunity, seed 8 | −0.32%, 24.6% exposure | Cash 0%; equal weight +2.29% | Seed results differ; no repeated edge. |
| A with 16 names | −12.90%, 28.6% exposure, 15.96 holdings | Equal weight −35.68%; oracle +119.53% | Does not concentrate on the winner at larger universe size. |

Task D demonstrates that the environment and learner can support a useful exposure signal when it is clear and observable. Task C remains a weak rotation result. The corrected Task E run does not establish profitable identity/order transfer: its validation-selected policy lost 3.67% on the independent synthetic test path and remained mostly in cash. Its slight preference for the rotating winner did not produce a positive return. The sharp contrast between four-name Task A and sixteen-name Task A points to difficult cross-sectional credit assignment rather than a complete inability to learn any financial signal.

### Correction: shuffled-slot Task E environment

The full test suite exposed that `_ShuffledSlotsMixin` changed the order used
to decode actions but inherited `_obs()`'s sorted slot layout. In Task E, the
policy could therefore choose one displayed security while the environment
applied that action coordinate to another. The mixin now builds a shared
shuffled slot layout for both observation construction and action decoding, and
regression tests verify the correspondence. The original Task E checkpoint
and metrics predate this fix and remain invalidated. Task E was retrained from
scratch for 100 epochs (1,600 optimizer updates) with the original seed and
protocol. The validation-selected epoch-100 checkpoint returned −3.67% on its
independent 720-session test path after the 5 bp fee, with Sharpe −3.42,
maximum drawdown −3.74%, and mean exposure 24.6%. Mean cash was 75.4%; the
winner's mean weight was 6.55% versus 6.01% per nonwinner. This single-seed,
four-security synthetic result is a failed transfer test, not evidence for a
market edge. The corrected run, manifest, validation history, metrics, and
test portfolio are in
`synthetic/task_E_identity_order_pooled_seed7_100ep_corrected/`.

The corrected run completed on an RTX A5000 through the cooperative GPU queue
with an 80% utilization ceiling and a 25% PyTorch memory fraction. It used
1.96 GiB peak process RSS and 3.58 GiB peak allocated GPU memory. After the
slot-alignment fix, the full test suite passed 147 tests with one warning for
optional FlashAttention.

### Critic and exploration checks

The synthetic Task A critic probe compared controlled cash, equal-weight, partial-exposure, momentum, concentrated, random, known-winner, and actor portfolios. Its continuation policy rebalanced to each action’s fixed target weights. Across 23 validation states, within-state Spearman ranking correlations were about 0.39 at one session and 0.24–0.36 at 20 sessions, depending on the indexed gamma head. This is moderate ranking information on a small, easy synthetic task—not evidence that the critic learned historical stock-selection value. Discount heads are preserved separately in the CSV; they are not averaged.

Historical exploratory allocations covered a broad range of market exposures but rarely explored concentrated stock weights. Pooled exploration logged 1,008,000 actions: mean exposure 67.9% (SD 27.8 pp), 1.2% of actions below 5% exposure, 28.5% above 95%, and mean 65 effective holdings. Maximum stock weight averaged 1.4% and never exceeded 3.1%. Mean portfolio L1 distance from the deterministic actor was 0.027. Attention’s recovered 449,568 complete actions had mean exposure 57.6% (SD 17.7 pp), 1.3% below 5%, 4.1% above 95%, and 66.3 effective holdings; its actor-distance mean was 0.024. The sampler explores exposure more than it explores concentrated relative allocations. The attention counts end at interruption.

## Historical training and checkpoint selection

| Architecture | Planned / completed | Best validation checkpoint | Best validation return | Validation Sharpe | Validation max drawdown | Mean exposure | Effective holdings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled entity encoder + entity-aware critic | 1,000 / 1,000 epochs; 16,000 updates | 210 epochs; 3,360 updates | +38.84% | 0.84 | −18.03% | 84.2% | 99.60 |
| Cross-sectional attention + entity-aware critic | 1,000 / 440 epochs saved; 7,140 updates | 330 epochs; 5,280 updates | +24.07% | 0.63 | −16.60% | 70.7% | 99.50 |

Pooled validation rose through roughly epoch 210, then fluctuated and deteriorated: the 500-epoch validation return was +26.19%, and the 1,000-epoch endpoint was about +17.2% (net log growth 0.1585, Sharpe 0.47, max drawdown −20.0%). The validation-selected checkpoint is therefore much earlier than the final checkpoint. Attention validation was lower and relatively flat through its last complete validation at epoch 440 (+18.77%); its selected epoch remained 330. The incomplete attention run cannot establish whether it would catch up at 500–750 epochs.

Pooled rolling training episodes averaged +28.0% total return across 4,000 sampled one-year episodes; the last 100 averaged +57.0%. These overlapping sampled training episodes are not an independent performance estimate. The attention interruption occurred before the runner could write its final `training_episodes.csv`; its optimizer, Q, TD, replay, gradient, and validation streams were recovered, but a complete attention episode-return summary is unavailable. Training diagnostics are under each run’s `logs/` and `training_diagnostics.csv.gz`/`amago_metrics` files.

### Development-test performance of validation-selected policies

Returns include 5 bps transaction cost per trade. Costs are cumulative fractions of initial capital. Exposure-matched equal weight uses the agent’s exact daily target exposure and isolates relative stock selection. The constant validation-exposure reference uses only validation data. The ex-post constant-exposure reference uses the test mean exposure and is explicitly diagnostic.

| Strategy | Total return | CAGR | Ann. vol. | Sharpe | Sortino | Max DD | Calmar | Turnover / year | Costs | Mean exposure | Effective holdings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled selected, epoch 210 | 45.21% | 13.31% | 11.63% | 1.133 | 1.689 | −14.67% | 0.908 | 15.37× | 2.90% | 75.34% | 99.94 |
| Pooled exact daily exposure equal weight | 45.16% | 13.30% | 11.62% | 1.133 | 1.688 | −14.67% | 0.907 | 15.21× | 2.87% | 75.34% | 99.97 |
| Pooled constant exposure from validation | 44.65% | 13.17% | 11.26% | 1.156 | 1.686 | −12.91% | 1.020 | 3.06× | 0.59% | 84.21% | 99.97 |
| Pooled ex-post constant exposure equal weight | 39.38% | 11.77% | 10.07% | 1.155 | 1.686 | −11.61% | 1.014 | 2.75× | 0.51% | 75.35% | 99.97 |
| Attention selected, epoch 330 | 40.58% | 12.09% | 9.74% | 1.221 | 1.828 | −11.41% | 1.060 | 11.95× | 2.21% | 69.11% | 99.84 |
| Attention exact daily exposure equal weight | 40.30% | 12.01% | 9.74% | 1.214 | 1.815 | −11.42% | 1.052 | 12.03× | 2.23% | 69.11% | 99.97 |
| Attention constant exposure from validation | 36.69% | 11.04% | 9.45% | 1.155 | 1.686 | −10.93% | 1.011 | 2.59× | 0.48% | 70.73% | 99.97 |
| S&P 100 proxy daily equal weight | 54.37% | 15.66% | 13.37% | 1.156 | 1.686 | −15.20% | 1.030 | 3.63× | 0.73% | 100.00% | 99.97 |
| S&P 100 proxy equal-weight buy and hold | 54.84% | 15.78% | 12.86% | 1.204 | 1.757 | −15.75% | 1.002 | 0.43× | 0.07% | 95.04% | 85.42 |
| S&P 100 proxy 70/30 | 36.28% | 10.93% | 9.36% | 1.155 | 1.686 | −10.82% | 1.010 | 2.56× | 0.47% | 70.01% | 99.97 |
| OEF buy and hold | 62.30% | 17.62% | 16.93% | 1.043 | 1.522 | −19.80% | 0.890 | 0.34× | 0.05% | — | — |
| SPY buy and hold | 57.50% | 16.44% | 16.06% | 1.028 | 1.505 | −18.76% | 0.877 | 0.34× | 0.05% | — | — |
| Cash | 0.00% | 0.00% | 0.00% | 0.000 | 0.000 | 0.00% | 0.000 | 0.00× | 0.00% | — | — |

The paired five-session block-bootstrap stock-selection result was +0.012 pp annualized for pooled (95% interval −0.037 to +0.059) and +0.068 pp for attention (−0.029 to +0.168). Both intervals include zero. Pooled’s higher raw return than attention does not establish a stock-picking edge; attention had lower exposure and better risk metrics, while both had almost identical equal-weight stock allocations.

Pooled duration test returns were non-monotonic: +35.3% at 20 epochs, +39.6% at 200, +51.4% at 500, +47.0% at 750, and +36.2% at 1,000. These are descriptive checks on an already examined test interval; validation remains the checkpoint-selection basis. At every duration, the exact-exposure stock-selection block-bootstrap interval included zero. Attention was evaluated through its selected 330-epoch checkpoint and milestones 20, 50, 100, 200, and 300 only.

### Transaction-cost sensitivity

| Policy | 5 bps return / Sharpe | 10 bps return / Sharpe | 25 bps return / Sharpe |
|---|---:|---:|---:|
| Pooled selected | 45.21% / 1.133 | 41.91% / 1.068 | 32.28% / 0.868 |
| Attention selected | 40.58% / 1.221 | 38.10% / 1.159 | 30.92% / 0.974 |

Costs consume a substantial part of the pooled strategy’s result: 2.90% cumulative at 5 bps and 14.07% at 25 bps. Attention costs were 2.21% and 10.67%, respectively. Both agents trade much more than passive reference portfolios.

Earlier matched 20-epoch experiments on this same development interval had five-seed average exact-exposure stock-selection deltas of +0.0145 pp (SD 0.039) for pooled entity-aware critic and +0.0349 pp (SD 0.070) for attention. Their small mean differences likewise did not show a repeatable stock-selection effect. Multiple seeds on one market interval are not multiple independent market trials.

## Answers to the requested questions

1. **Can the project learn obvious synthetic strategies?** Yes, on a small fixed-winner task and especially observable broad-market regimes. It learned the rotating winner weakly, did not learn 16-name selection or consistent cash preservation across seeds, and the corrected Task E run stayed negative without establishing profitable identity/order transfer.
2. **Does longer training improve learning?** It improved some pooled validation scores early, but not monotonically. The best pooled checkpoint was epoch 210; the 1,000-epoch endpoint was materially worse. Attention’s best checkpoint through interruption was 330.
3. **Does longer training improve stock selection after costs?** No supported evidence. Exact exposure-matched deltas remain tiny and paired uncertainty intervals include zero at both selected checkpoints and predefined pooled milestones.
4. **Does attention become useful with more training?** Not in the available matched historical comparison. It gave lower exposure and better Sharpe/drawdown than pooled on the development test, but less total return and no significant selection edge. The attention run is incomplete at epoch 440, so the 750/1,000 question remains open.
5. **Can the critic distinguish profitable synthetic portfolios?** Partially. Synthetic rank correlations were positive but moderate (.24–.39) across only 23 states. This does not explain historical selection failure.
6. **Is exploration sufficiently diverse?** It explores a wide range of exposure but not concentrated relative allocations. Mean exploratory-vs-actor portfolio L1 distance was only .024–.027; largest stock weights remained below 3.1% in the historical exploration samples.
7. **Is there overfitting or policy collapse?** Pooled validation peaked around 210 and declined substantially later, consistent with overfitting or unstable policy learning. No numerical collapse was observed. The output portfolio itself stayed near equal weight rather than collapsing into a single security.
8. **Which architecture/checkpoint is preferable?** By validation net log growth, pooled epoch 210. Attention epoch 330 had less test return but lower risk and better Sharpe. Neither is supported as a stock-selection strategy; the answer is provisional because attention stopped early.
9. **What succeeded, failed, or is incomplete?** Synthetic A/D and pooled 1,000-epoch training/backtesting succeeded. B learned cash preservation but not full cash. Corrected Task E, C, F, and the 16-stock task did not establish reliable selection/generalization. Attention stopped after its epoch-440 resumable state; its 1,000-epoch target and 500/750 milestones are incomplete.
10. **Next development priority?** Improve economic action exploration and the cross-sectional learning signal, then validate on a genuinely untouched future period. Do not extend the current historical run or deploy it with real capital based on these backtests.

## Operational issues and recovery

- One synthetic pooled attempt refused an already non-empty output directory before training; it was rerun into a fresh `retry2` directory. The failure is documented under `launch_failures.json`.
- One historical launch used system Python without AMAGO and failed before training. It was immediately restarted with the `stockfish-homonym` conda environment; the traceback is retained under `failed_launches/`.
- The first pooled post-hoc evaluator pass exposed a capitalization bug in an internal metric lookup. It was fixed and the evaluation completed successfully; its original traceback is retained in `/tmp/overnight_runs/evaluate_pooled.log` during this local session.
- Attention process termination left zero-padded/incomplete tails in three streamed JSONL files. Recovery retained every complete row (449,568 exploration actions, 22,528 actor-distance samples, 7,141 update diagnostics, and 939 AMAGO metric records) and preserved compressed raw interrupted copies. Recovery counts are in the attention run’s `interruption_status.json`.
- The critic probe had an early duplicate-gamma presentation issue. The retained authoritative output indexes each AMAGO gamma head separately in `critic_validation_probe_gamma_heads/`; earlier probe output directories are retained for audit.

## Limits and interpretation

This is an offline research backtest, not a deployed bot and not evidence of a real-money edge. The price panel is a holdings-derived universe proxy with incomplete history and possible survivorship/membership bias. Missing-price handling can write positions off. Execution uses the project’s same-close simulator and simplified proportional transaction costs; cash earns zero interest. No broker was connected and no trades were made. Reusing the same historical interval for prior experiments and this development comparison makes test statistics descriptive, not independent confirmation. The synthetic worlds are deliberately simple and do not model market impact or realistic distributions.

## Artifacts and reproduction

Plots are in `plots/`: historical validation/exposure, development-test wealth and drawdown, portfolio allocations, duration and stock-selection deltas, critic diagnostics, exploration distributions, synthetic learning and critic results, and prior seed variability. Daily actions, weights, exact-exposure references, metrics, manifests, and compressed diagnostics are stored within each run directory. `gpu_utilization.csv` and each run’s `resource_usage.json` contain resource samples.

Run from the repository root with the `stockfish-homonym` conda Python:

```bash
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python -m stockfish_homonym.train.overnight_research \
  --mode historical --architecture pooled --seed 7 --epochs 1000 \
  --run-dir results/overnight_2026-12-14_0040/historical/seed7_pooled_1000ep \
  --output-dir artifacts/overnight_2026-12-14_0040/historical/seed7_pooled_1000ep
```

Resume the attention run from the saved epoch-440 state:

```bash
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python -m stockfish_homonym.train.overnight_research \
  --mode historical --architecture attention --seed 7 --epochs 1000 --resume \
  --run-dir results/overnight_2026-12-14_0040/historical/seed7_attention_1000ep \
  --output-dir artifacts/overnight_2026-12-14_0040/historical/seed7_attention_1000ep
```

Evaluate a completed or interrupted run’s validation-selected checkpoint and available milestones:

```bash
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python -m stockfish_homonym.train.overnight_evaluate_historical \
  --run-dir results/overnight_2026-12-14_0040/historical/seed7_attention_1000ep \
  --output-dir results/overnight_2026-12-14_0040/historical/seed7_attention_1000ep/financial_evaluation \
  --architecture attention --epochs 1000 --seed 7
```

Regenerate figures with `/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python results/overnight_2026-12-14_0040/make_overnight_plots.py`. Run the full suite with `/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python -m pytest -q`.

## Test result

Final repository test suite: **42 passed**, 17 dependency/deprecation warnings. `py_compile` and `git diff --check` are also run before commit.
