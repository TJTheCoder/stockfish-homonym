# Lower-gate no-identity RL validation screen

## Protocol

This predeclared five-seed screen used the Alpaca SIP 15-minute pilot panel
from December 27, 2021 through December 30, 2026: 14 stocks plus SPY, 488,640
validated rows, and 1,258 sessions. Training used the first 60% of sessions;
the 251-session 2025 validation block selected checkpoints, and the final 20%
test block was not loaded or scored.

All runs used long-only targets, at most 0.75 gross exposure, four selected
names, 10 bp per dollar traded per side, one additional completed 15-minute
bar of signal delay, disabled security identity embeddings, and an initial
trade-gate logit of zero. Each seed selected its best validation-Sharpe
checkpoint from the saved checkpoints; the reported validation metrics are
therefore selection-conditional and optimistic. Five-session moving-block
bootstrap intervals use 5,000 replicates per seed and do not correct for
checkpoint selection or regime change.

## Results

| Seed | Validation Sharpe | Return | Max drawdown | Annual turnover | Mean names selected | Positive sessions | Profit factor | 5-session Sharpe interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | -16.032 | -93.69% | -93.69% | 2,840x | 3.00 | 9.2% | 0.059 | [-21.47, -11.85] |
| 19 | -12.145 | -84.20% | -84.20% | 1,738x | 2.00 | 16.7% | 0.114 | [-15.01, -9.39] |
| 31 | -20.756 | -93.25% | -93.25% | 2,743x | 2.00 | 6.4% | 0.031 | [-28.22, -14.79] |
| 43 | -18.309 | -87.79% | -87.79% | 2,098x | 2.00 | 8.8% | 0.034 | [-21.11, -15.80] |
| 59 | -7.584 | -81.50% | -81.50% | 1,632x | 3.10 | 24.3% | 0.242 | [-10.87, -5.07] |

Mean validation Sharpe was -14.965 (seed standard deviation 5.203), mean
return was -88.09%, and mean annual turnover was 2,210x. The policy selected
zero names on 0% of recorded manager decisions in all five seeds; the
initialized gate did not learn to stay in cash. In the 5,000-replicate
bootstrap, no seed had a positive-terminal-return replicate or a
Sharpe-at-least-1.5 replicate; every Sharpe interval was below zero.

## Interpretation and limits

The lower gate did not solve the behavior seen in the first no-identity
screen: it reduced the selected basket to about two or three names, but the
policy still traded too frequently and lost most of its equity after modeled
turnover costs. These results fail validation and provide no basis for
strategy paper orders.

The screen ran before commit `5669232` added an observation mask for
forced-flat session and episode transitions. The environment already flattened
those transitions; the mask now prevents the policy from choosing an action
that execution ignores. Treat this report as a pre-mask training experiment;
the later persistence ablation uses the corrected observation mask.

The 14-stock panel is a pilot, not a broad-universe performance claim. SIP
OHLCV bars do not establish NBBO fills, market impact, queue position, or live
latency. All strategy paper orders remain disabled. The paper account's
one-share routing smoke check is operational evidence only and is unrelated
to these returns. The next predeclared experiment tests a 1.0 selection
persistence prior on the same pilot and validation block.
