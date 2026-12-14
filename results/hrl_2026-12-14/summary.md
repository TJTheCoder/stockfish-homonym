# HRL investigation — summary

**Status: core components implemented and feasibility evidence gathered; full financial HRL experiment not yet completed.**

The project now contains a native AMAGO `MultiBinary(128)` strategic-manager path, a permutation-equivariant per-security Bernoulli actor, a set-invariant action-conditioned critic, structured subset exploration, stable-security-ID approval masks, a five-day manager-cycle simulator, and a daily allocator environment that delegates all accounting to one `DynamicSP100Env` portfolio.

The installed AMAGO 3.4.0 matches upstream commit `54c25ab6da9371614c47352f569a56c0fe938d3b`. Its Bernoulli distribution supports MultiBinary actions and its replay-filtered policy-regression objective can train from online-collected replay with `online_coeff=0` and `offline_coeff=1`. The stock EpsilonGreedy wrapper rejects MultiBinary, so the project supplies structured binary exploration. AMAGO 3.4.0 also truncates Bernoulli means when asked for deterministic actions; the project-local agents threshold at 0.5 instead.

The native AMAGO smoke completed 60 epochs and 240 optimizer updates at each action dimension. In its all-ones-optimal environment, mean reward increased from 0.485 to 0.814 for 4 actions and from 0.501 to 0.557 for 16 actions. Both runs wrote 100 replay trajectories and passed state-dict save/reload equality. The 16-action gain is small and comes from one seed on a deliberately simple task. It establishes that the learning path runs, not that security selection scales or is useful financially.

Validation: **53 repository tests passed**. Permutation, stable-ID mask, five-day cadence, common portfolio accounting, cash-preserving equal-weight decoding, structured exploration, and actor/critic gradient checks are included.

The requested stages 0–4, five-seed synthetic scale study (4/16/32/64/~100), trained learned-manager financial comparisons, fee sensitivity, attribution, bootstrap uncertainty, and end-to-end dual-agent historical backtest have **not** been run. No investment edge or readiness conclusion is supported. See [`report.md`](report.md) for evidence, implementation details, limitations, and the next experiment sequence. Smoke outputs and model state snapshots are under `native_multibinary_smoke_retry1/`.
