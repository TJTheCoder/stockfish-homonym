# AMAGO short-side seed 87 with momentum prior

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Run definition

Seed 87 repeats the common-stock short-side seed 86 setup with one change: the
actor receives a 0.05 prior on causal 120-session momentum. It uses the saved
3,757-name NASDAQ common-share plus S&P 500 roster (3,756 names with bars),
SPY benchmark, first-40% train / next-20% validation / final-40% test split,
top four shorts, 75% gross exposure, 5 bp per-side costs, 5% annual borrow,
and $5–$10,000 price and $10M 20-session ADV screens. Source bars have SHA256
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

## Result

The validation winner was epoch 6 at Sharpe 1.698. It fell to test Sharpe
0.413, +2.1% total return, and -68.6% maximum drawdown. The five-session
block-bootstrap interval was [-0.75, 1.83], and only 30.5% of rolling
63-session windows reached 1.5. Policy Sharpe fell to 0.138 at 10 bp and
-0.581 at 25 bp per side.

The saved actions reconcile to the trainer's daily returns within
`3.8e-16`. The split-proxy cash mask gives Sharpe -0.160, with 223 of 2,008
positions rejected; rescaling the remaining names gives -0.510, and excluding
all observed reverse-split symbols gives -0.062. The momentum prior did not
turn the positive validation result into a positive test result.

## Artifacts

Metrics, configuration, checkpoint scores, daily returns, target actions, and
selection frequencies are under `amago_common_short_seed87_top4_prior005_fee5/`.
The action-level split proxy and its daily returns are in the matching
`amago_common_short_seed87_top4_prior005_fee5_splitproxy_action_audit.json`
and `_daily.csv` files. No checkpoint is a candidate.

The job used GPU 5 through the cooperative scheduler with an 80% utilization
ceiling, 50% resume threshold, 25% VRAM allocation, and one managed job. It
finished with exit code 0.
