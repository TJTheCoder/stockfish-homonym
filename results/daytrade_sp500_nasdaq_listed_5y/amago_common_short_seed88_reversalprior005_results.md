# AMAGO short-side seed 88 with a one-session reversal prior

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Run

Seed 88 repeats the common-stock short-side setup with a causal prior favoring
names with low one-session close returns. The actor adds `-0.05 * logret_1`
to each eligible name's selection logit; AMAGO learns a residual policy as
before. The run uses the 3,757-name NASDAQ common-stock plus S&P 500 roster
(3,756 with bars), first-40% train / next-20% validation / final-40% test,
top four shorts, 75% gross exposure, 5 bp per-side fees, 5% annual borrow,
and a $5–$10,000 price / $10M 20-session ADV screen. The source bars have
SHA256 `65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

## Result

The best validation checkpoint was epoch 6 at Sharpe -0.059; all five
validation checkpoints were negative. Its held-out test Sharpe was 3.078,
with +13,940% total return, -52.9% maximum drawdown, and annual turnover
374.8x. The five-session bootstrap interval was [1.56, 4.79], but the
63-session rolling Sharpe reached -1.39. The gap between negative validation
and very high test return is a major regime/selection warning.

The saved action log reproduces the trainer's daily returns to `3.6e-16`.
Applying the partial reverse-split eligibility proxy to the logged actions
rejects 911 of 2,008 positions and reduces Sharpe to 0.670 (bootstrap
[-0.71, 2.32]); rescaling remaining names gives 0.294, while excluding every
symbol with an observed reverse split gives 0.137. With one stale session,
raw Sharpe is 3.012 but split-proxy cash-mask Sharpe is 0.431. At 10 bp per
side, raw Sharpe is 2.884 and split-proxy cash-mask Sharpe is 0.499. The
reversal prior therefore does not resolve the previously observed split
sensitivity.

## Artifacts and reproduction

Metrics, configuration, checkpoint scores, daily returns, selected names,
selection frequencies, and test actions are under
`amago_common_short_seed88_top4_reversalprior005_fee5/`. The 5 bp split proxy,
one-session-delay audit, and 10 bp audit are in the matching
`amago_common_short_seed88_reversalprior005_fee*_splitproxy_action_audit.json`
files and daily CSVs. The training job used GPU 5 through the cooperative
scheduler with an 80% utilization ceiling, 50% resume threshold, 25% VRAM
allocation, and one managed job; it exited 0 and freed GPU 5.

The actor prior is implemented in
[`manager_model.py`](../../stockfish_homonym/env/manager_model.py) and exposed
by `intraday_manager.py` as `--return-reversal-prior-scale`. Its logit
direction is covered by `test_manager_return_reversal_prior_adds_negative_one_session_return`.

This is not a candidate for deployment: the high raw test statistic conflicts
with negative validation, a 52.9% drawdown, and a split-proxy Sharpe below 1.
The split-action snapshot is incomplete and retrospective, and this replay
does not rerun the policy under corrected observations. The dates are reused
research data, not a prospective holdout.
