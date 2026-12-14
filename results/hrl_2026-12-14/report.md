# Stockfish Homonym — hierarchical RL investigation

**Run date:** 2026-12-14
**Repository baseline:** `7fec707ba615a69b92b3be7222b1fdce81b9c5e6`
**Experiment root:** `results/hrl_2026-12-14/`

## Executive result

The repository now has a concrete HRL foundation and the required native AMAGO MultiBinary smoke works for 4- and 16-bit actions. The core portfolio-mask and temporal-abstraction code passes the full existing test suite. However, the requested staged financial study is not complete: no trained strategic manager has yet been compared with random, momentum, equal-weight, or a frozen learned allocator on historical data. This report does not claim the hierarchy solves the known 16-stock selection failure.

## AMAGO source and learning semantics

The installed `stockfish-homonym` Conda environment uses AMAGO 3.4.0, pinned to upstream commit `54c25ab6da9371614c47352f569a56c0fe938d3b`. The inspected upstream code detects Gymnasium `MultiBinary`, uses a Bernoulli distribution, adapts actions with its MultiBinary wrapper, and supports action-conditioned critics. The Bernoulli distribution marks samples non-differentiable, making the standard differentiable online actor objective unsuitable. AMAGO's `offline_coeff` is advantage-filtered behavior regression over replay; disabling `online_coeff` does not disable learning from newly collected trajectories. Its standard epsilon-greedy strategy rejects MultiBinary, requiring the project-local structured strategy.

One practical upstream issue was verified in a smoke run: AMAGO 3.4.0's deterministic `get_actions(sample=False)` path takes the Bernoulli mean and casts it to integer, which makes probabilities in `[0,1)` become zero. The project manager agents threshold probabilities at 0.5 for deterministic inference.

## Implemented

- `EquivariantManagerActor` makes shared per-security Bernoulli logits from security features, identity, masks, portfolio context, and manager temporal state. It uses no slot-position embeddings and supports pooled or cross-sectional attention configuration. Invalid securities receive suppressed logits.
- `EntitySelectionCritic` represents shared security/action pairs and combines symmetric masked pooling with portfolio-level selection statistics, preserving AMAGO's critic ensemble and target-update machinery.
- `EntityManagerAgent` adapts AMAGO's replay-filtered Bernoulli policy regression to the entity-aware critic. Its log probability is averaged over eligible dimensions so padding does not scale the policy loss.
- `AMAGOBinaryExploration` and `StructuredBinaryExploration` provide varied cardinalities and mask invalid securities before recording the action in replay.
- `ManagerCycleEnv` takes one binary action and advances a shared `DynamicSP100Env` portfolio for up to five daily steps. It aggregates the existing net log-growth rewards as `sum(gamma**j * reward[j])`; its effective cycle discount is `gamma**H`. Partial cycles report their actual length and discount. This is a single-gamma cycle objective, not AMAGO's per-head exact daily-horizon equivalence.
- `DynamicMaskedAllocatorEnv` preserves `Box(129)`, keeps selection by stable security ID, and enforces manager approval together with current trade eligibility on every daily action. New memberships wait for the next manager selection; a removed or ineligible ID cannot pass approval to another security occupying its old slot. Empty selections produce cash through the existing decoder. A single market environment remains the source of portfolio accounting and transaction costs.
- Existing allocator actor/critic setup accepts the expanded 12-stock-feature and 10-global-feature observation. The entity critic combines the manager approval channel with trade eligibility when decoding portfolios.

## Native AMAGO MultiBinary smoke

The smoke used a small synthetic environment in which selecting all coordinates is optimal. Each dimensionality ran 60 epochs, 240 optimizer updates, AMAGO replay collection and policy checkpoint writing. Values below are the mean Bernoulli probability / expected fraction of ones on the fixed smoke observation; reward equals this value in this environment.

| Action dimension | Before | After | Deterministic action after | Replay files | Round-trip |
|---:|---:|---:|---|---:|---|
| 4 | 0.485 | 0.814 | `[1,1,1,1]` | 100 | pass |
| 16 | 0.501 | 0.557 | `[1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,1]` | 100 | pass |

These are one-seed API/learning checks, not the specified synthetic-market research. In particular, the all-ones task does not test constrained cardinality, causal financial signals, unseen identities, or the investment-cycle effect.

## Correctness validation

Command:

```bash
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/pytest -q
```

Result: **53 passed, 17 warnings, 10.16 seconds**. Warnings were upstream/dependency notices (AMAGO optional FlashAttention, PyTorch deprecations/Dynamo warning, and pytest/AnyIO deprecation); no tests failed.

Added tests cover stable ID resolution, equal-weight exposure round trips, cash and mask behavior, deterministic seeded structured exploration, shared five-day portfolio stepping and discount, five-day allocator mask cadence, actor permutation equivariance, critic permutation invariance, and finite critic gradients.

## Requested questions and evidence-backed answers

1. **Does native AMAGO MultiBinary learning work?** Yes for the smoke path at 4 and 16 actions: replay, critic/actor updates, deterministic actions and save/reload all worked. The 16-dimensional improvement is small.
2. **Can the manager learn meaningful stock selection?** Not established. The smoke target is all ones and no financial manager training was run.
3. **Does hierarchy solve the 16-stock synthetic failure?** Not tested yet.
4. **Does it scale to 32/64/about 100?** Not tested yet. The implementation accepts the existing 128-slot interface; that is an interface property, not scaling evidence.
5. **Does a smaller approved universe improve the allocator?** Not measured.
6. **Does the manager beat random/momentum?** Not measured.
7. **Does the allocator beat equal weight inside the selected universe?** Not measured.
8. **Does temporal abstraction help?** Not measured. Five-day reward aggregation is implemented; no 1/5/10/20-day ablation is complete.
9. **Does the full hierarchy make money after costs?** No full hierarchy backtest has been run. No claim is made.
10. **How much is exposure vs selection vs weighting?** Attribution has not been run.
11. **What risks remain?** The project inherits the proxy-membership, incomplete coverage, missing-price accounting, historical survivorship/corporate-action, same-close execution, simplified cost, zero cash yield and repeatedly examined development-test limitations documented in the existing analysis. Concentrated selections additionally increase company, sector, liquidity and drawdown risks.
12. **Next priority?** Add an end-to-end training/evaluation coordinator that first runs Stage 0 on independent synthetic paths, then demonstrates learned manager selection on task A at 16 names against random/momentum/equal-weight baselines before spending budget on historical training.

## Not performed in this iteration

The following were requested but are not complete: Stages 0–4 training; training the allocator under randomized subsets; trained manager studies at 4/16/32/64/~100 over independent train/validation/test paths and multiple seeds; identity/order generalization; learned manager versus random/momentum comparisons; exposure-matched financial attribution; 5/10/25 bp fee sensitivity; block-bootstrap uncertainty; manager and allocator training diagnostics; resource profiling; cycle/cardinality ablations; historical end-to-end evaluation; complete hierarchical daily action/selection history and financial plots. The repository has no full HRL training coordinator yet. Existing overnight flat-agent experiments are not substitutes for these missing HRL results.

No brokerage connection, live trading, or deployment was performed. This research implementation is not ready for capital.

## Reproduction

```bash
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/python -m stockfish_homonym.train.multibinary_smoke \
  --epochs 60 --out results/hrl_2026-12-14/native_multibinary_smoke_retry1
/home/tanuj/miniconda3/envs/stockfish-homonym/bin/pytest -q
```

Smoke JSON, AMAGO checkpoints, and verified project state-dict snapshots are retained under `native_multibinary_smoke_retry1/`. The state snapshots are local experiment artifacts and are intentionally not included in the source push; the concise JSON results and reports are tracked.
