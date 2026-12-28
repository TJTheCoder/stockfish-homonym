# RL selection and exposure-gate diagnostic

## Decision

The first learned exposure-gate setup improved paired validation point
estimates from a neutral initial logit, but did not reach the 1.5 Sharpe screen
or learn to abstain. Do not promote it or use it to justify real-money trading.
The later range-prior candidate also fails robustness screens; see the
[frozen-checkpoint execution stress report](rl_range_prior_execution_stress_20261227.md).

## Neutral gate result

The previous manager runner always chose exactly `top_k` names, even though
the actor emits Bernoulli probabilities. In the old checkpoints, changing an
inference threshold jumped from forced-top-k losses to all cash. A global gate
was added to scale expected basket size, and the manager wrapper scales
exposure by selected count divided by the target count.

Two matched long-side seeds used a gate initial logit of zero, four maximum
names, 75% maximum exposure, 5 bp per-side turnover costs, a $5 minimum price,
and $10 million trailing ADV. Training used 40% of the sessions through
2023-12-26; the only selection interval was the 251-session 2024 validation
year, ending 2024-12-24. The later interval was not evaluated.

| Seed | Selected epoch | Validation Sharpe | Return | Max drawdown | HAC-20 Sharpe | 5-session bootstrap 95% interval | Bootstrap share at Sharpe >= 1.5 | No-trade days | Names per day |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 0 | 0.332 | +2.72% | -12.49% | 0.230 | [-2.26, 2.51] | 14.1% | 0 / 251 | 2 / 251 |
| 97 | 8 | 0.418 | +5.19% | -17.78% | 0.332 | [-1.81, 2.45] | 14.0% | 0 / 251 | 2 / 251 |

Both seeds improved return relative to the earlier five-bp long gate pair, but
the selected policies did not learn cash days: the gate stayed near 0.5 and
selected exactly two stocks every session. Seed 96 selected its initial
checkpoint, before optimizer updates. The uncertainty intervals include
negative Sharpe and the bootstrap probability of positive terminal return is
only 56.5% and 59.0%. The two seeds share one market year, so they show training
variation rather than independent market confirmation.

Against the matching default-gate runs, the Sharpe differences were +0.516 and
+0.469. A paired five-session bootstrap gave 95% intervals of [-1.25, 1.79]
and [-1.11, 2.01], with only 67.8% and 72.6% of resamples favoring the neutral
gate. Lowering exposure improved the point estimates, but this paired evidence
does not establish a reliable improvement.

Exact daily returns, decisions, checkpoint scores, configurations, hashes, and
additional evidence are in [`rl_gate_neutral_seed96`](rl_gate_neutral_seed96/)
and [`rl_gate_neutral_seed97`](rl_gate_neutral_seed97/).

## Range-prior experiment

The existing factor audit identified the trailing 20-session mean of
`(high-low)/close` as a repeated ranking signal. The environment now provides
that causal, train-normalized daily feature to the manager, and a configurable
actor prior can bias selections toward higher-range names. The paired
short-side run with prior scale 1.0 scored 4.953 and 5.242 Sharpe at 5 bp per
side and 5% modeled borrow on the 2024 validation year. That score is fragile:
the $10/$50M ADV screen scored 0.621 and 0.714, one extra stale session scored
2.135 and 2.284 with about -30% drawdown, and retrospective exclusion of 889
reverse-split-history symbols scored -0.447 and -0.274. A separate 10% opening
gap screen blocked 28 entries in each seed (4.9% and 5.6% of selected entries)
but left Sharpe at 4.785 and 5.079. The large split-exclusion collapse is a
strong signal that the unfiltered result depends on the flagged names; none of
these validation-only replays is a live execution result. Full return streams,
configurations, and dependence-aware evidence are in the linked stress report.

## Data and evidence limits

The panel contains auto-adjusted daily OHLCV from 2021-12-27 through
2026-12-24, with a current 3,757-name roster and 3,756 matched stocks. A daily
bar replay approximates a next-open entry and same-session close exit; it does
not contain quotes, auction prints, actual borrow/locate availability, or
execution-quality measurements. Current membership applied historically also
creates survivorship bias. Existing later periods have already been examined
in prior work, and the 2024 validation interval has now been used to compare
multiple candidate signals, so it is not a fresh holdout.
