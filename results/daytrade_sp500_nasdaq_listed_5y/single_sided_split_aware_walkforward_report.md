# Single-sided split-aware daily factor walk-forward

> **Correction notice (2026-12-26):** Every row and participation estimate in
> this report that uses the reverse-split proxy is superseded. Yahoo OHLC and
> share volume were already split-adjusted, but the old implementation also
> multiplied dollar ADV by the split ratio. See
> [the correction record](split_proxy_adv_correction.md). The plain adjusted-
> price control rows do not use that proxy.

## Protocol

This follow-up evaluates the separate long and short tails because the earlier
full-roster long/short factor result was almost entirely due to its short
sleeve. For each side, ten causal daily factors, both ranking directions, four
top-k settings, and three SPY trend gates (240 candidates) were scored on each
fold's validation year. The selected rule was then replayed on the next year.
The two non-overlapping 251-session test blocks are 2024-12-24 through
2025-12-24 and 2025-12-26 through 2026-12-24.

Unless noted, the NASDAQ-listed common-stock plus S&P 500 panel used a $10
minimum price, $10,000 maximum price, $50M trailing 20-session dollar ADV,
75% gross exposure, 5 bp per-side transaction cost, 5% annual short-borrow
cost, and next-open entry after the signal close. The partial reverse-split
proxy uses the available action snapshot to scale historical prices and dollar
volume before applying the price and ADV screens. Because it applies later
observed events to prior dates, it is a retrospective, noncausal sensitivity,
not a point-in-time trading screen; it is also not a complete corporate-action
history. The current roster is applied
historically, and the Yahoo daily OHLCV is not quote-level execution data.

## Results

| Universe and treatment | Side | Extra stale sessions | Fee / side | Borrow APR | Fold test Sharpes | Combined test Sharpe | Combined return | 95% five-session bootstrap interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full current common-stock roster, adjusted-price screen | Short only | 0 | 5 bp | 5% | 2.97, 4.49 | 3.79 | 12,413% | [2.42, 5.24] |
| Exclude names with a reverse split during sample | Short only | 0 | 5 bp | 5% | -0.45, 0.05 | -0.21 | -22.1% | [-1.48, 1.26] |
| Full roster with partial split-price/ADV proxy | Short only | 0 | 5 bp | 5% | 0.44, 0.33 | 0.38 | 15.7% | [-0.88, 1.80] |
| Full roster with partial split proxy, $5/$10M screen | Short only | 0 | 5 bp | 5% | 2.12, -0.68 | 0.53 | 26.9% | [-0.92, 2.12] |
| Full roster with partial split proxy | Short only | 1 | 5 bp | 5% | 1.31, 1.21 | 1.26 | 117.3% | [0.14, 2.58] |
| Full roster with partial split proxy | Short only | 2 | 5 bp | 5% | -0.98, 1.30 | 0.53 | 31.3% | [-0.93, 2.13] |
| Full roster with partial split proxy | Short only | 1 | 25 bp | 5% | -0.11, 0.06 | 0.00 | -32.1% | [-1.34, 1.40] |
| Full roster with partial split proxy | Short only | 1 | 5 bp | 100% | -0.03, 0.12 | 0.06 | -26.9% | [-1.28, 1.46] |
| Current S&P 500 panel with partial split proxy | Short only | 0 | 5 bp | 5% | -3.32, -1.18 | -1.74 | -52.3% | [-3.26, -0.29] |
| Full common-stock roster, adjusted-price screen | Long only | 0 | 5 bp | 5% | -1.86, -1.98 | -1.80 | -93.7% | [-3.44, -0.46] |
| Current S&P 500 panel with partial split proxy | Long only | 0 | 5 bp | 5% | -0.64, -0.21 | -0.40 | -28.9% | [-1.56, 0.68] |

The uncorrected full-roster short-only result is not a robust result: excluding
reverse-split-history names or applying the available split proxy removes the
edge. One additional stale session gives the strongest corrected result, but
both folds remain below 1.5 and its uncertainty interval spans zero. The
25-bp, higher-borrow, two-session-delay, and S&P 500 checks also fail to show a
stable 1.5+ edge. These runs do not meet the target.

Inverse-volatility sizing used the trailing 20-session open-to-close standard
deviation, scaled each name relative to the eligible universe's median, clipped
the raw multiplier to 0.25–4, and normalized each selected side back to 75%
gross exposure. On the $5/$10M split-proxy screen, validation-selected
inverse-vol20 sizing scored 0.10 combined Sharpe, with fold Sharpes -0.05 and
0.16, -40.0% return, and -81.2% max drawdown. This sizing change did not
stabilize the result.

## Frozen-rule follow-up

The two validation windows overlap the preceding test window: fold one's
2024-12 through 2025-12 test period is fold two's validation period. A separate
run therefore selected a rule only on the first validation year
(2023-12-26–2024-12-23) and held it fixed across both later test years. This
avoids using the first test year to select the second test-year rule. Each
latency and liquidity configuration below independently selected its one rule
on that same first validation year; no rule was reselected between test
folds. Each run uses the $5 historical price floor, $10,000 ceiling, 75% gross
exposure, 5% annual borrow, and the same partial split proxy.

| Minimum 20-session ADV | Extra stale sessions | Fee / side | Frozen rule | Test fold Sharpes | Combined Sharpe | Return | Max drawdown | 95% five-session bootstrap interval |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| $10M | 0 | 5 bp | Intraday return 1, reversal, top 4, SPY 50-day gate | 2.12, 1.84 | 1.98 | 658.0% | -41.5% | [0.62, 3.50] |
| $10M | 1 | 5 bp | Overnight gap 1, reversal, top 8, SPY 50-day gate | 1.46, 0.66 | 1.08 | 102.3% | -32.0% | [-0.13, 2.68] |
| $50M | 0 | 5 bp | Intraday return 1, reversal, top 4, SPY 50-day gate | 1.40, 1.88 | 1.65 | 273.0% | -31.8% | [0.36, 3.12] |
| $50M | 1 | 5 bp | Intraday return 1, momentum, top 4, SPY 50-day gate | 1.36, 1.75 | 1.55 | 207.9% | -28.4% | [0.23, 2.96] |
| $50M | 1 | 25 bp | Intraday return 1, momentum, top 4, SPY 50-day gate | 0.05, 0.56 | 0.30 | 7.8% | -46.1% | [-1.03, 1.68] |

The 5 bp fixed rules produce a combined 1.5+ Sharpe in the $50M cases, but
neither case clears 1.5 in both test years, and the bootstrap intervals are
broad. A 25 bp per-side cost stress with the $50M screen and one-session delay
reduces the combined Sharpe to 0.30. The
$10M zero-delay result also has a 41.5% maximum drawdown and depends on a
zero-extra-delay simulation. The $10M one-session-delay case falls to 1.08.
For the zero-delay runs, the ten symbols with the largest summed position-level
net PnL contributions account for 46% of that sum at $10M ADV and 60% at $50M
ADV. These are still retrospective tests on a current roster, Yahoo adjusted
daily bars, and an incomplete, noncausal split proxy; they do not establish
live capacity or a stable 1.5+ result.

Machine-readable frozen-rule outputs, daily returns, and position audits are
saved beside this report with `frozen_fold1` in their filenames. The CLI option
is `--freeze-first-fold-rule`.

## Order-size participation

Entry and exit dollar notional were compared with trailing 20-session dollar
ADV using the same partial split proxy, while NAV was compounded separately
inside each fold. These are capacity diagnostics; they do not estimate market
impact or alter the backtested returns.

| Screen and timing | Fold | 95th-percentile order / ADV at $100k | At $1M | At $5M | Orders above 5% ADV at $5M |
|---|---:|---:|---:|---:|---:|
| $5 / $10M, zero extra delay | 1 | 0.413% | 4.128% | 20.640% | 42.8% |
| $5 / $10M, zero extra delay | 2 | 0.110% | 1.102% | 5.511% | 6.7% |
| $10 / $50M, one extra stale session | 1 | 0.039% | 0.394% | 1.970% | 0.0% |
| $10 / $50M, one extra stale session | 2 | 0.036% | 0.364% | 1.822% | 0.0% |

The wider screen's first-fold capacity becomes poor at $5M, even before a
market-impact model. The narrower screen has lower participation but scored
only 1.26 Sharpe and fell near zero at 25 bp per side or 100% annual borrow.
Machine-readable details are in
[`side_only_participation_diagnostic.json`](side_only_participation_diagnostic.json).

## Implementation and artifacts

The factor walk-forward CLI now accepts `--side long_short`, `long_only`, or
`short_only`, `--latency-sessions`, `--weighting`, and `--reverse-split-actions`. When a
latency is supplied, the simulator uses the older signal but preserves the
next-open fill date. Each output JSON records the data hash, fold-selected
rules, fees, borrow, split-action hash, and test metrics. Fold grids, daily
returns, and position-level PnL audits sit beside each JSON under this
directory. Unit tests check side-specific exposure, turnover, and stale-signal
fill alignment.

The source panel has 5,911 fetched symbols and 5,035,907 rows, with SHA256
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`. The
S&P-only control uses 504 fetched symbols and SHA256
`00e672f3785aea3a28bfb5c453423bc9173dc28704039baecf8048ab2d47b16c`. Both
panels cover 2021-12-27 through 2026-12-24. The known reverse-split snapshot
contains 1,646 symbol events, but it omits other corporate actions and cannot
remove the current-roster survivorship bias. Borrow availability, locate
failures, halts, taxes, and market impact remain unmodeled.
