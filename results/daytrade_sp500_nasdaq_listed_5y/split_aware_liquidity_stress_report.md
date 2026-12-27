# Split-aware price and liquidity screens

> **Correction notice (2026-12-26):** All metrics in this report are
> superseded. The reverse-split proxy multiplied already split-adjusted dollar
> volume by the split ratio a second time. See
> [the correction record](split_proxy_adv_correction.md) for corrected results.

## Protocol

This study reruns the same two-fold daily factor selection used in the
[execution stress study](factor_execution_stress_report.md), with each fold's
240-rule factor/direction/top-k/SPY-gate grid selected only on its validation
window. Before ranking, eligibility uses historical price and dollar volume
reconstructed from the available reverse-split action snapshot. The order is
entered at the next session open and closed at that session close. Selection
uses 5 bp per-side cost and 5% annual short-borrow cost. Test costs include
5 bp and 25 bp per side; signal delay includes zero and one additional
completed session.

The adjusted-price maximum is $10,000 in all three screens. Results are:

| Historical minimum price | Minimum 20-session dollar ADV | Fold validation Sharpes | Test Sharpe at 5 bp | Test folds | Return | Max drawdown | 95% five-session bootstrap interval | One extra stale session Sharpe |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $10 | $10M | 0.940, 2.123 | 0.072 | −0.549, 0.420 | −8.33% | −52.22% | [−1.14, 1.30] | −0.193 |
| $10 | $50M | 0.786, 1.671 | 0.605 | −0.269, 1.195 | 34.13% | −35.33% | [−0.81, 1.95] | −0.430 |
| $20 | $100M | 0.511, 1.504 | −0.602 | −0.946, −0.193 | −33.55% | −53.12% | [−1.92, 0.76] | −0.091 |

The $10/$50M screen is the best of these three, but its aggregate test Sharpe
is 0.605, its bootstrap interval crosses zero, and one additional stale
session makes the result negative. All three screens scored below zero at
25 bp per side. Validation scores did not carry over: even the $20/$100M
screen's 1.504 validation Sharpe in fold two preceded a −0.193 test Sharpe in
that fold. These results do not support a consistent 1.5 test Sharpe under
the split-aware screen.

## Limits

The action snapshot contains known reverse splits only. It omits forward splits
and dividend adjustment factors; the historical price and dollar-volume
screen is therefore a partial as-traded proxy. The current roster is applied
to all prior dates, the test intervals have already been inspected elsewhere
in this project, and the cost model does not estimate name-specific borrow,
locates, halts, or market impact. This is a sensitivity analysis, not a clean
independent holdout.

## Artifacts and reproduction

Each input baseline JSON records the price and liquidity screen. The paired
`*_reselected_5bp.json` and `*_daily.csv` files contain fold validation
choices, fee and latency scenarios, returns, and bootstrap intervals.

For example, reproduce the $10/$50M screen with:

```bash
stockfish-daytrade-factor-execution-stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/split_proxy_price10_adv50m_baseline.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --reselect-validation --selection-cost-bps 5 \
  --output results/daytrade_sp500_nasdaq_listed_5y/split_proxy_price10_adv50m_reselected_5bp.json \
  --latency-sessions 0,1 --fee-bps-per-side 5,25 --borrow-apr 0.05
```

The other two input baselines are `split_proxy_price10_adv10m_baseline.json`
and `split_proxy_price20_adv100m_baseline.json` in this directory.
