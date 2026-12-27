# AMAGO short-side seed 86 and momentum-control audit

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Run definition

Seed 86 used the saved 3,757-name NASDAQ common-share plus S&P 500 roster;
3,756 names have bars, with SPY used as the benchmark. It trained the AMAGO
manager for 30 epochs on the first 40% of the 2021-12-27 through 2026-12-24
panel, selected the checkpoint on the next 20%, and evaluated the final 40%
once. The policy shorted up to four names at 75% gross exposure, with 5 bp
per-side costs, 5% annual borrow, a $5–$10,000 price screen, and $10M
20-session ADV. The panel hash is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

## Learned policy

Epoch 18 won validation at Sharpe 1.286. Test Sharpe was 0.537, terminal
return +26.4%, and maximum drawdown -49.3%; annual turnover was 377.5x. The
five-session bootstrap interval was [-0.64, 1.95], and 40.2% of rolling
63-session windows reached 1.5. Policy Sharpe was 0.455 at 10 bp and 0.327 at
25 bp per side.

The action replay reconciled to logged daily returns within `3.5e-16`. Under
the retrospective split-proxy price/ADV mask, Sharpe was -0.135 with 375 of
2,008 positions rejected; side-rescaling gave 0.347 and excluding all
observed reverse-split symbols gave -0.183. This learned policy does not pass
the target.

## Fixed 60-session momentum control

The same test run's short-side momentum control selects the four highest
60-session momentum names. Its raw test Sharpe was 2.249, terminal return
+2,180.9%, and maximum drawdown -42.9%. Fold Sharpes were 1.51 and 3.13; the
five-session bootstrap interval was [0.80, 3.72]. Dropping the five largest
positive sessions still left Sharpe 1.86. This control is a promising raw
historical result, but it shares the project's repeatedly inspected test
dates and was not a trained AMAGO policy.

The action log reconciles within `4.7e-16`. The robustness replays were:

| Treatment | Sharpe | Max drawdown | Notes |
|---|---:|---:|---|
| Raw targets, 5 bp / side | 2.249 | -42.9% | Reference action log |
| Split-proxy rejected positions left in cash, 5 bp | 1.266 | -53.1% | 364 / 2,008 positions rejected |
| One extra stale session, 5 bp | 1.638 | -43.0% | No split mask |
| One extra stale session plus split-proxy cash mask | 1.020 | -39.3% | 364 / 2,004 positions rejected |
| Split-proxy cash mask, $10 minimum and $50M ADV | 1.223 | -40.2% | 1,151 / 2,008 positions rejected |
| Same stronger screen and one extra stale session | 1.211 | -42.3% | 1,148 / 2,004 positions rejected |
| Split-proxy cash mask, 25 bp / side | 0.475 | -64.9% | Raw 25 bp Sharpe was 1.386 |
| Exclude all observed reverse-split symbols | 0.777 | -40.6% | 1,153 positions rejected |

No screened or higher-cost result reaches Sharpe 1.5. The reverse-split
snapshot is incomplete and retrospective; the saved action mask is not policy
inference on corrected historical inputs. Daily adjusted Yahoo bars do not
model quotes, spread, market impact, locates, or broker fills. The raw
2,180.9% gain is therefore not an executable-return estimate.

## Artifacts and reproduction

Policy metrics and controls are in `amago_common_short_seed86_top4_fee5/`.
The eval-only export of momentum targets is
`amago_common_short_seed86_momentum_export/test_momentum_actions.csv.gz`.
Policy, raw momentum, split-proxy, one-session-delay, 25 bp, and stronger
liquidity-screen replays are saved in the adjacent `amago_common_short_seed86*`
audit JSON and `_daily.csv` files. The saved action hash and input hashes are
included in each JSON.

For example, reproduce the one-session-delay audit with:

```bash
python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_short_seed86_momentum_export/test_momentum_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --fee-bps-per-side 5 --borrow-apr 0.05 --lag-sessions 1 \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --adv-sessions 20 \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_common_short_seed86_momentum_lag1_splitproxy_audit.json
```

The training job and eval-only export both ran through the cooperative GPU
scheduler on GPU 5 with an 80% utilization ceiling and 50% resume threshold.
The exact selected names for the momentum control are now persisted so future
lag, cost, and corporate-action replays do not rely on the daily summary alone.
