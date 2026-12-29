# Recent 2025–2026 strategy screen

**Status: a promising daily-bar candidate has been found, but it has not passed
the full execution and capital robustness screen.** The long-short 20-session
range-reversal rule scored 2.96 combined Sharpe with 5 bp per-side costs, one
stale signal session, and the daily-OHLC short-entry proxy enabled; its
10,000-replicate five-session bootstrap interval was [1.59, 4.83]. At 10 bp
the point Sharpe stayed above 1.5, but the interval lower bound fell to 0.84;
at 25 bp plus one stale session Sharpe fell to 0.59. The four-seed RL policy
screen still failed, and none of these daily-bar results validates real
intraday fills, short availability, or future returns.

## Stockfish RL validation-only screen

Four independent seeds trained on the first 60% of the daily panel and selected
checkpoints on the next 20%. The final 20% (2025-12-26 through 2026-12-24) was
not evaluated for these policies because every validation result failed the
predeclared 1.5 Sharpe gate. All selected checkpoints were replayed on the same
251-session validation block, 2024-12-24 through 2025-12-24.

| Seed | Selected checkpoint | Validation Sharpe | Return | Max drawdown | IID PSR at Sharpe ≥ 1.5 | 5-session block-bootstrap 95% Sharpe interval | Bootstrap fraction ≥ 1.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 219 | 16 | -0.043 | -6.52% | -21.58% | 0.062 | [-1.60, 1.94] | 0.067 |
| 220 | 8 | 0.102 | -1.91% | -22.28% | 0.082 | [-1.47, 2.10] | 0.091 |
| 221 | 8 | 0.458 | +10.06% | -22.28% | 0.149 | [-1.18, 2.40] | 0.162 |
| 222 | 4 | -0.022 | -5.75% | -24.15% | 0.065 | [-1.69, 1.88] | 0.064 |

The mean selected Sharpe was 0.124 and the median was 0.040. Each policy held
two names on all 251 validation sessions; none learned a cash gate. The
bootstrap and PSR calculations are post-selection diagnostics on the same
validation stream used to pick the checkpoint, so they are optimistic and do
not measure future success. The archived selected weights, daily returns,
action tapes, checkpoint scores, configs, and hashes are in
[`rl_recent60_range025_stop10_downside10_20261228/`](rl_recent60_range025_stop10_downside10_20261228/).

The run used four shorts, 75% gross exposure, 5 bp per-side cost, 5% annual
borrow, a $20 price floor, $100 million 20-session dollar-ADV floor, a 10%
daily-OHLC Rule 201 trigger and open-gap proxy, and a 10% OHLC stop with 100 bp
stop slippage. Seed 221 hit the PyTorch per-process VRAM cap while another
workload was using its GPU. It resumed from its saved epoch-12 optimizer
checkpoint on an available device under a 35% memory budget and completed;
the final seed results remain directly comparable to the other three.

## Causal factor walk-forward

The deterministic control screened 10 daily factors, both ranking directions,
four basket sizes, and three SPY trend gates (240 candidates per validation
fold). Each fold chose a rule on its own prior validation year and then replayed
the following test year. Test dates have been examined in earlier repository
work, so these folds are useful historical stress evidence, not an untouched
external holdout. Rule 201 is an OHLC proxy that leaves blocked shorts in cash;
it is not a quote-level determination.

| Universe / side | Cost per side | 2024–2025 test Sharpe | 2025–2026 test Sharpe | Combined Sharpe | Combined return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| $20 price / $100M ADV, short | 5 bp | -0.81 | -0.56 | -0.68 | -41.7% | -48.7% | [-1.78, 0.66] |
| $20 price / $100M ADV, short | 25 bp | -1.11 | -0.81 | -0.94 | -73.4% | -77.7% | [-2.16, 0.45] |
| $20 price / $100M ADV, long-short | 5 bp | -1.42 | -1.81 | -1.59 | -59.2% | -70.9% | [-3.01, -0.26] |
| $5 price / $10M ADV, short | 5 bp | 0.90 | -0.83 | -0.07 | -17.7% | -59.7% | [-1.46, 1.51] |
| $5 price / $10M ADV, short | 25 bp | 1.02 | -0.85 | 0.09 | -38.2% | -87.8% | [-1.32, 1.83] |
| $5 price / $10M ADV, long-only inverse-volatility | 5 bp | -2.90 | -0.68 | -1.68 | -93.7% | -95.4% | [-3.32, -0.37] |
| $5 price / $10M ADV, long-only equal weight | 5 bp | -1.85 | -1.51 | -1.69 | -93.8% | -94.8% | [-3.45, -0.28] |

The low-cost $10M-ADV runs show sharp validation reversals. At 5 bp the
validation rules scored 2.41 and 3.95 Sharpe, then their test folds scored
0.90 and -0.83. At 25 bp the second validation score was 3.08, followed by
-0.85 test Sharpe. This validation-to-test deterioration is the main failure
mode; cheaper modeled costs and a larger candidate universe did not make the
factor procedure stable. Per-fold grids, positions, daily streams, metrics,
commands, and input hashes are archived in
[`factor_price20_adv100m_20261228/`](factor_price20_adv100m_20261228/) and
[`factor_price5_adv10m_20261228/`](factor_price5_adv10m_20261228/), including
the equal-weight long-only run that lost 93.8% across its two test folds.

## Range-reversal execution and cost sensitivity

The older 4.53 Sharpe result is reproducible when the daily-OHLC short-entry
proxy is disabled. With the proxy enabled by default, the same long-short
walk-forward still scored 2.78 at 5 bp and 2.96 at 5 bp with one stale session,
but performance varied sharply with cost and liquidity. All rows below use
the current 3,757-name common-stock roster, 75% gross exposure, 5% annual
borrow, two validation-selected expanding folds, and 10,000 moving-block
bootstrap replicates. Proxy-off rows are assumption sensitivities; they do
not model the short-entry restriction.

| Cost / side | ADV floor | Stale sessions | OHLC proxy | Combined Sharpe | Return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 5 bp | $10M | 0 | Off | 4.53 | +577.0% | -9.0% | [3.23, 6.38] |
| 5 bp | $10M | 0 | On | 2.78 | +132.7% | -9.9% | [1.36, 4.70] |
| 5 bp | $10M | 1 | On | 2.96 | +129.2% | -10.8% | [1.59, 4.83] |
| 10 bp | $10M | 0 | On | 2.03 | +108.4% | -19.3% | [0.56, 4.34] |
| 10 bp | $10M | 1 | On | 2.28 | +95.7% | -11.6% | [0.84, 4.21] |
| 25 bp | $10M | 0 | Off | 3.33 | +1021.7% | -31.5% | [1.68, 5.33] |
| 25 bp | $10M | 0 | On | -1.12 | -83.2% | -87.0% | [-2.27, 0.41] |
| 25 bp | $10M | 1 | On | 0.59 | +25.3% | -16.6% | [-0.56, 2.20] |
| 10 bp | $100M | 1 | On | 0.40 | +14.5% | -26.6% | [-0.82, 1.82] |

At 5 bp and one stale session, the 20-session range-reversal rule was selected
in both folds. Its HAC Sharpe was 2.77, IID PSR probability of Sharpe at least
1.5 was 0.973, and the 10,000-replicate moving-block bootstrap fraction at or
above 1.5 was 0.982 for five-session blocks and 0.992 for 20-session blocks.
Removing the ten largest positive ticker contributors from that continuous
stream left Sharpe 2.04. At 10 bp and one stale session, the equivalent
bootstrap fractions were 0.879 and 0.940; at 25 bp plus one stale session
they were 0.139 and 0.154. PSR and bootstrap values are conditional on the
observed history and do not adjust for strategy selection, prior examination
of these test dates, or a change in market regime.

The proxy blocks every selected short whose prior-session low crossed 10% below
the close two sessions earlier, with no reallocation. This daily-bar rule is a
conservative execution sensitivity, not an NBBO-level Rule 201 replay; it can
block shorts that would have been permitted above the national best bid. The
large proxy-on/off change therefore leaves the real execution effect unknown
until quote data are available. `--disable-rule201-proxy` is included only to
reproduce the older assumption and compare the sensitivity; the proxy remains
on by default. The exact commands, fold grids, test position logs, return
streams, code hashes, and statistical outputs are in
[`range_reversal_proxy_lag_cost_20261228/`](range_reversal_proxy_lag_cost_20261228/).

## Whole-share account-size replay

Whole-share sizing was applied to the 5 bp, one-stale-session, proxy-on
positions. Entry/exit costs and 5% annual borrow were charged on realized
notional; quote spread and market impact were not modeled.

| Starting capital | Target orders filled | Sharpe | Return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---:|---:|---:|---:|---:|---:|
| $1,000 | 23.1% | 1.85 | +24.5% | -4.9% | [0.29, 3.54] |
| $10,000 | 83.5% | 2.27 | +61.5% | -7.7% | [0.74, 3.81] |
| $100,000 | 97.8% | 2.81 | +96.8% | -8.6% | [1.37, 4.35] |
| $999,000 | 99.0% | 2.66 | +99.0% | -9.5% | [1.17, 4.18] |

All four capital-tier interval lower bounds are below 1.5. At 10 bp, whole-share
point Sharpes ranged from 1.97 to 2.30, but their five-session interval lower
bounds ranged from 0.32 to 0.74. The $1,000 account used only 10.9% average
realized gross exposure because 76.9% of target orders rounded to zero shares.
These simulations omit quotes, impact, locate failures, recalls, broker margin
rules, and current point-in-time constituents, so they do not establish that
any account size will earn the historical return.

## Ridge, abstention, and OHLC-stop robustness screen

A constrained nested ridge screen evaluated 384 candidate combinations per
fold on the exact 3,756-symbol common-stock roster. The candidate set varied
raw versus cross-sectional-residual targets, 4/8-name baskets, a 50-session
SPY trend gate, two score thresholds, 0/10/20% daily-OHLC stops, and a 30% SPY
volatility cap. It selected on each prior validation year and replayed the
next year. At 5 bp, test Sharpes were -1.22 and -1.01; at 25 bp they were
-1.79 and 0.00, with the second-fold policy staying in cash.

| Cost per side | 2024–2025 test Sharpe | 2025–2026 test Sharpe | Combined Sharpe | Combined return | Max drawdown | 5-session bootstrap 95% Sharpe interval |
|---:|---:|---:|---:|---:|---:|---:|
| 5 bp | -1.22 | -1.01 | -1.08 | -65.0% | -73.8% | [-2.70, 0.05] |
| 25 bp | -1.79 | 0.00 (cash) | -1.26 | -66.6% | -72.3% | [-2.85, -0.15] |

The 20% stop uses only daily lows and is not a path-aware or executable stop
simulation. These are historical, previously inspected dates; the bootstrap
intervals do not remove selection bias or establish a future return
distribution. Both cost settings failed, so stops, threshold abstention, and
the tested ridge family did not repair the walk-forward deterioration. An
initial pass without a roster filter is retained in the `fee5bp_unfiltered5700`
and `fee25bp_unfiltered5700` audit folders; those 5,700-symbol results are not
used here. The common-stock runs and full candidate grids, daily return
streams, exact commands, code hashes, and input manifests are saved in
[`ridge_risk_walkforward_20261228/`](ridge_risk_walkforward_20261228/).

## Data and execution limits

The 2021-12-27 through 2026-12-24 panel contains daily, auto-adjusted Yahoo
OHLCV for a current 3,757-symbol common-stock roster plus SPY. It does not
contain one-minute bars, NBBO, auction quotes, or order-book data; therefore
these are daily-bar open-to-close simulations, not real intraday fills. The
current roster applied backward creates survivorship bias, the dated reverse-
split file is partial, and adjusted prices retain dividend adjustments. Flat
fees do not model spread, impact, locate availability, broker-specific borrow,
recalls, margin liquidation, or whole-share constraints. The earlier factor
screen rows use zero extra stale sessions; the separate range-reversal screen
tests one stale session, but still cannot model quote latency or executable
fills.

No market-data API credential is configured in this environment. A free route
does exist: Alpaca Basic provides historical SIP quote queries after a
15-minute delay, from a history dating to 2016, with a documented 200-request
per-minute limit ([plans and feed rules](https://docs.alpaca.markets/us/v1.4.2/docs/market-data-faq),
[historical quote endpoint](https://docs.alpaca.markets/us/reference/stockquotes-1)).
I added `stockfish-alpaca-sip-nbbo` to fetch only short windows around the
saved order times. This removes the paid-data gate for a preliminary NBBO price,
spread, size, and quote-coverage audit. Alpaca's historical quote response
does not include the LULD or Rule 201 state; the replay leaves those fields
unknown and fails closed instead of scoring returns. A quote touch also is not
a confirmed broker fill. The free feed is therefore a practical next data
source, but its output cannot clear the full execution gate until missing
status and fill information is independently resolved.

I also verified a public NYSE FTP archive of daily Regulation SHO trigger files
and LULD circuit-breaker files. The public directory runs from 2015 through
2026; I fetched and parsed sample files for 2022-01-03 and 2026-12-24. The SSR
rows carry trigger time and anticipated deactivation date, while LULD rows
carry halt/resume times and band prices ([SSR archive](https://ftp.nyse.com/NYSEGroupSSRCircuitBreakers/),
[LULD archive](https://ftp.nyse.com/NYSEGroupLULDCircuitBreakers/),
[NYSE daily-file notice](https://www.nyse.com/publicdocs/nyse/markets/nyse/LULD-SSR_Trader_Update_20150522.pdf)).
Those files can support short-restriction and trading-pause checks, but they do
not provide the per-update NBBO LULD executability indicators needed to certify
that a quote outside a recorded pause was executable. I have not integrated
these files into the collector; they do not by themselves clear the remaining
LULD gate. Nasdaq's historical band lookup is limited to a 30-day query and is
available only to subscribers ([Band Lookup guide](https://www.nasdaqtrader.com/content/productsservices/trading/compdashuserguide.pdf#page=5)).

For comparison, Massive's Basic and Starter tiers provide two and five years
of aggregate bars but do not include historical NBBO quotes; its current access
table puts quotes on Advanced, listed at $199/month ([subscription
access](https://massive.com/knowledge-base/article/what-are-the-different-massive-subscriptions-i-can-use),
[quote endpoint](https://massive.com/docs/rest/stocks/trades-quotes/quotes),
[plans](https://massive.com/pricing)). NYSE Daily TAQ provides consolidated
trades, quotes, and NBBO history for U.S. equities, with the current
specification estimating an 11 GB compressed NBBO file per trading day
([product](https://www.nyse.com/data-products/catalog/daily-taq),
[file sizes and history](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.4.pdf#page=5)).

The 260-test repository suite passed after the GPU scheduler, ridge-grid,
roster-filter, and factor-proxy sensitivity changes (five warnings: the
missing optional FlashAttention package and four pandas concatenation future warnings). The
scheduler now requires two continuous seconds above the utilization cap before
pausing a running process, which filters brief bursts; its targeted tests
passed. That change is committed and pushed as `53bb82e`.

## Next research gate

Both long-only controls failed badly: inverse-volatility returned -93.7% with
-1.68 combined Sharpe, and equal-weight returned -93.8% with -1.69 combined
Sharpe. The range-reversal candidate clears the point-Sharpe threshold at 5
and 10 bp in this historical daily-bar study, including one stale session, but
its bootstrap support drops below the threshold at 10 bp and it fails at 25
bp and at the $100M ADV screen. The next gate is quote-level, point-in-time
paper execution with realistic borrow and market-impact data; until that
evidence exists, these results are not a real-money readiness claim.
