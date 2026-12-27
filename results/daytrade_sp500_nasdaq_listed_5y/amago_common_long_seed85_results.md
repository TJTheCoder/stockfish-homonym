# AMAGO long-side seed 85 on the common-stock roster

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Run definition

This is the universe-controlled repeat of the full-listing seed 85 run. It
uses the saved 3,757-name NASDAQ common-share plus S&P 500 roster; 3,756 names
have bars, with SPY used as the benchmark. The panel runs from 2021-12-27
through 2026-12-24, uses the same 40%/20%/40% chronological split and seed 85,
and keeps the 30-epoch training budget, long side, top eight, 75% exposure,
5 bp per-side costs, $5–$10,000 price range, and $10M 20-session ADV screen
fixed. The input data hash is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

The roster is current and applied backward, and the OHLCV bars are adjusted
daily Yahoo data. This controls the security-type mismatch in the preceding
run, but it does not remove historical membership survivorship or create
quote-level executable fills.

## Result

All five validation checkpoints were negative; epoch 12 was selected at
Sharpe -0.212. On the 502-session final block, policy Sharpe was -2.281,
terminal return -75.9%, maximum drawdown -77.9%, and annual turnover 377.5x.
The five-session block-bootstrap 95% Sharpe interval was [-3.82, -0.83], and
none of the 440 rolling 63-session windows reached Sharpe 1.5.

All simple controls were also negative: 60-session momentum -2.530,
equal-weight -1.698, and random top-eight -1.439. The policy scored -2.989 at
10 bp and -4.360 at 25 bp per side. This result rejects the long-side
configuration on both the broad listing panel and the common-stock panel.

The action log reconciles to the trainer's daily returns within `3.9e-16`.
Applying the available retrospective reverse-split price/ADV proxy and
leaving rejected positions in cash produces Sharpe -2.587, with 396 of 4,016
proposed positions rejected. Rescaling eligible positions produces -2.567;
excluding every observed reverse-split symbol produces -2.189. The proxy is
incomplete and retrospective, so these are stress replays rather than
point-in-time policy evaluation.

## Artifacts

Full metrics, source manifest, configuration, checkpoint scores, daily policy
and baseline returns, action targets, and selected-name frequencies are saved
under `amago_common_long_seed85_top8_fee5/`. The split-proxy audit, hashes,
and daily scenarios are saved in
`amago_common_long_seed85_top8_fee5_splitproxy_action_audit.json` and the
matching `_daily.csv` file. No checkpoint was selected as a candidate.

The job used GPU 5 through the cooperative scheduler, with an 80% utilization
ceiling, 50% resume threshold, 25% VRAM allocation, and one managed job. It
finished with exit code 0. The next AMAGO trial changes to the short side,
which is the stronger historical sleeve, while retaining the same common
roster, costs, liquidity screen, and date split.
