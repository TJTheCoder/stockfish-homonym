# AMAGO long-side seed 85 replay

> **Correction notice (2026-12-26):** Split-proxy action-audit and eligibility
> results in this report are superseded because dollar ADV was multiplied by
> a reverse-split ratio twice. Native policy results without this action proxy
> are unaffected by this specific bug. See
> [the correction record](split_proxy_adv_correction.md).

## Run definition

Seed 85 trained the existing AMAGO manager for 30 epochs on the first 40% of
the 2021-12-27 through 2026-12-24 daily panel, selected a checkpoint on the
next 20%, and evaluated the final 40% once. It selected up to eight names,
used 75% long exposure, traded next-session open to close, and charged 5 bp
per side on traded notional. The shared 5% annual borrow setting is recorded
but no borrow charge is applied to this long-only run. Price and liquidity
screens were $5–$10,000 and $10 million 20-session average dollar volume. The
data hash is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.

The run used the full current NASDAQ-listed directory plus current S&P 500
members: 5,910 tradable symbols, with SPY used separately as the benchmark.
This includes ETFs, warrants, units,
and other securities; it is not the saved 3,757-name common-stock roster. The
roster is also applied backward across the entire history. Bars are
auto-adjusted daily Yahoo OHLCV, not quote-level executable prices. The run is
therefore a universe/configuration check, not evidence for the requested
common-stock trading scope.

## Result

The validation-selected checkpoint was epoch 6 at Sharpe -0.062. All five
checked checkpoints had negative validation Sharpe. On the 502-session test,
the selected policy had Sharpe -1.443, total return -67.2%, maximum drawdown
-69.4%, and annual turnover 377.7x. The five-session block-bootstrap 95%
interval for Sharpe was [-2.81, -0.05]; 47.4% of sessions were positive and
14.1% of 63-session rolling windows reached Sharpe 1.5.

The controls were also negative: 60-session momentum Sharpe -2.720,
75%-exposure equal-weight Sharpe -1.767, and random top-eight Sharpe -0.589.
Policy Sharpe was -2.210 at 10 bp per side and -3.883 at 25 bp. There is no
positive result to carry forward from this configuration.

The saved target weights reconcile to the logged daily returns within
`3.6e-16`. Applying the available retrospective reverse-split price and ADV
proxy while leaving rejected positions in cash changed Sharpe to -0.695
(155 of 4,016 positions rejected); rescaling eligible survivors gave -0.718.
Excluding every symbol with an observed reverse split gave -1.036. These are
position-level proxy replays, not policy inference on point-in-time corrected
observations, and the split-action snapshot is incomplete.

## Reproduction and artifacts

The full metrics and source-data manifest are in `amago_long_seed85_top8_fee5/metrics.json`;
the exact command arguments are in `run_config.json`, and checkpoint selection
scores are in `validation_checkpoint_scores.csv`. Daily policy and baseline
returns, target-weight actions, and selection counts are saved alongside
those files. The split-proxy action replay and its input hashes are in
`amago_long_seed85_top8_fee5_splitproxy_action_audit.json`, with daily
scenario returns in the matching `_daily.csv` file.

Recreate the proxy audit from the repository root with:

```bash
python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_long_seed85_top8_fee5/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --fee-bps-per-side 5 --min-price 5 --max-price 10000 \
  --min-dollar-adv 10000000 --adv-sessions 20 \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_long_seed85_top8_fee5_splitproxy_action_audit.json
```

The run used one GPU through the cooperative scheduler, capped at 80%
utilization with a 50% resume threshold. Its training and evaluation finished
with exit code 0. The next controlled replication uses the saved common-stock
roster so that the universe filter is explicit.
