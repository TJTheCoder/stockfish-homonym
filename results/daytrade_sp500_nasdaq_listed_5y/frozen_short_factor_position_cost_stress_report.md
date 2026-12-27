# Frozen short-factor position replay under costs and delay

> **Correction notice (2026-12-26):** This report replays a split-aware
> baseline whose eligibility used a double-adjusted dollar-ADV proxy. Its
> results are superseded. See
> [the correction record](split_proxy_adv_correction.md).

## Protocol

This replay uses the position log from the short-only rule selected on the
first validation window and held fixed through both later test windows. The
rule ranks one-session intraday returns in reversal order, shorts the top four
eligible names at 75% gross exposure, and uses a 50-session SPY trend gate.
Eligibility came from the existing $5–$10,000 price and $10M trailing ADV
screen with the partial reverse-split price proxy. No rule or basket was
reselected during this replay.

Saved selections are shifted by zero, one, or two sessions. For every case,
the selected names are priced at that session's vendor daily open and close;
per-side fees are charged on entry and cover notional, and annual borrow is
charged per session on short notional. This checks stale-signal and friction
sensitivity for the saved picks. It does not simulate quote-level fills,
short locates, or a point-in-time universe.

The baseline replay agrees with the original daily return series to a maximum
absolute difference of `1.1e-16`. Six focused unit tests cover short PnL,
entry and exit fees, borrow, stale-signal alignment, missing prices, and
deterministic bootstrap output.

## Results

| Extra stale sessions | Fee / side | Borrow APR | Sharpe | Return | Max drawdown | 95% five-session bootstrap interval | Fold Sharpes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 5% | 1.98 | +658.0% | -41.5% | [0.60, 3.41] | 2.12, 1.84 |
| 0 | 10 bp | 5% | 1.76 | +484.2% | -45.2% | [0.39, 3.19] | 1.88, 1.64 |
| 0 | 25 bp | 5% | 1.12 | +167.2% | -56.9% | [-0.27, 2.53] | 1.18, 1.06 |
| 0 | 50 bp | 5% | 0.04 | -27.7% | -71.4% | [-1.33, 1.43] | 0.00, 0.08 |
| 0 | 5 bp | 100% | 1.16 | +182.7% | -56.0% | [-0.22, 2.58] | 1.23, 1.10 |
| 1 | 5 bp | 5% | 0.66 | +53.1% | -53.9% | [-0.70, 1.99] | 1.06, 0.23 |
| 1 | 10 bp | 5% | 0.45 | +17.8% | -57.4% | [-0.91, 1.78] | 0.84, 0.03 |
| 1 | 25 bp | 5% | -0.18 | -46.5% | -68.8% | [-1.54, 1.15] | 0.19, -0.58 |
| 2 | 5 bp | 5% | -0.64 | -66.0% | -73.1% | [-1.85, 0.58] | -0.09, -1.14 |

The zero-lag 5 bp result reaches 1.5 in both test folds, but it has a -41.5%
drawdown and a bootstrap lower bound of 0.60. Ten bp retains a 1.5+ point
estimate in both folds, but its bootstrap lower bound is 0.39. The rule misses
the target under 25 bp per-side fees, a 100% annual borrow rate, or one extra
stale session at 5 bp. It is not a stable 1.5+ result under these stress
cases.

The 36-scenario grid, bootstrap metrics, and daily return rows are in
[`frozen_short_factor_position_cost_stress.json`](frozen_short_factor_position_cost_stress.json)
and [`frozen_short_factor_position_cost_stress_daily.csv`](frozen_short_factor_position_cost_stress_daily.csv).
Reproduce from the repository root with:

```bash
python -m stockfish_homonym.train.frozen_position_cost_stress \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price5_adv10m_frozen_fold1_5bp.json \
  --positions results/daytrade_sp500_nasdaq_listed_5y/side_short_only_split_proxy_price5_adv10m_frozen_fold1_5bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/frozen_short_factor_position_cost_stress.json \
  --daily-output results/daytrade_sp500_nasdaq_listed_5y/frozen_short_factor_position_cost_stress_daily.csv
```

This remains retrospective evidence on current constituents and adjusted
daily bars. The partial reverse-split snapshot does not establish historical
prices or availability for every name. Short sales require borrow and may
incur variable loan fees or forced close-outs; the [SEC Regulation SHO
overview](https://www.sec.gov/investor/pubs/regsho.htm) describes the locate
and delivery rules. The modeled borrow rates do not establish that a broker
would lend these names at those rates. No result here is prospective evidence.

## Wider $50M ADV screen

The same replay was run on the frozen rule with a $50M minimum ADV screen.
This baseline is less concentrated than the $10M screen, but its first test
fold was below 1.5. The stress grid also shows that its point estimate does
not survive modest changes in execution assumptions.

| Extra stale sessions | Fee / side | Borrow APR | Sharpe | Return | Max drawdown | 95% five-session bootstrap interval | Fold Sharpes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 bp | 5% | 1.65 | +273.0% | -31.8% | [0.27, 3.01] | 1.40, 1.88 |
| 0 | 10 bp | 5% | 1.37 | +187.3% | -33.5% | [-0.01, 2.72] | 1.10, 1.63 |
| 0 | 25 bp | 5% | 0.52 | +31.1% | -48.0% | [-0.87, 1.88] | 0.18, 0.85 |
| 0 | 5 bp | 100% | 0.59 | +38.9% | -47.0% | [-0.81, 1.94] | 0.25, 0.91 |
| 1 | 5 bp | 5% | 0.41 | +16.3% | -46.5% | [-1.01, 1.84] | 0.25, 0.57 |
| 2 | 5 bp | 5% | 1.05 | +111.8% | -34.9% | [-0.34, 2.41] | 0.86, 1.26 |

The $50M ADV screen therefore does not produce a candidate that clears 1.5
across both folds and the cost/lag stresses. Its full 36-scenario grid and
daily returns are in
[`frozen_short_factor_adv50m_position_cost_stress.json`](frozen_short_factor_adv50m_position_cost_stress.json)
and [`frozen_short_factor_adv50m_position_cost_stress_daily.csv`](frozen_short_factor_adv50m_position_cost_stress_daily.csv).
Reproduce it by passing the $50M frozen-rule JSON and position log to the
same command shown above.

## Rule 201 trigger-day proxy

Rule 201 does not ban every short sale after a circuit breaker. It restricts
short-sale executions at or below the current national best bid for the rest
of the trigger day and the following day, subject to exceptions. The project
has no NBBO quotes or order records, so this check conservatively skips a
candidate short if the prior session's daily low is at least 10% below the
preceding close. It is an OHLC availability stress, not a reconstruction of
whether an order above the bid could have filled.

| ADV screen | Fee / side | Borrow APR | Extra stale sessions | Sharpe | Return | Max drawdown | Fold Sharpes | Skipped positions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $10M | 5 bp | 5% | 0 | 1.70 | +375.6% | -38.3% | 1.98, 1.44 | 141 |
| $10M | 10 bp | 5% | 0 | 1.49 | +276.2% | -42.4% | 1.74, 1.25 | 141 |
| $10M | 5 bp | 100% | 0 | 0.89 | +95.7% | -53.2% | 1.07, 0.72 | 141 |
| $10M | 5 bp | 5% | 1 | -0.50 | -42.4% | -51.8% | -0.61, -0.37 | 448 |
| $50M | 5 bp | 5% | 0 | 1.48 | +198.3% | -28.3% | 1.66, 1.32 | 92 |
| $50M | 10 bp | 5% | 0 | 1.20 | +133.7% | -32.8% | 1.34, 1.07 | 92 |
| $50M | 5 bp | 100% | 0 | 0.41 | +18.5% | -44.1% | 0.47, 0.36 | 92 |
| $50M | 5 bp | 5% | 1 | -0.97 | -60.0% | -72.2% | -1.39, -0.54 | 271 |

The screened zero-lag $10M baseline still reaches 1.5 in the first fold but
not the second; the $50M result falls below 1.5 overall. The stale-signal
cases are negative for both screens. Since the OHLC proxy skips every
triggered candidate, these values are a conservative fill sensitivity and do
not prove that a real order would have been rejected.

The Rule 201 replay now loads the full market calendar, including the two
sessions before the first test day. This corrected one skipped position on the
first test session; the $10M count is 448 for one stale session (previously
447). The full grids and daily returns are saved in
[`frozen_short_factor_adv10m_rule201_proxy_stress.json`](frozen_short_factor_adv10m_rule201_proxy_stress.json),
[`frozen_short_factor_adv10m_rule201_proxy_stress_daily.csv`](frozen_short_factor_adv10m_rule201_proxy_stress_daily.csv),
[`frozen_short_factor_adv50m_rule201_proxy_stress.json`](frozen_short_factor_adv50m_rule201_proxy_stress.json),
and [`frozen_short_factor_adv50m_rule201_proxy_stress_daily.csv`](frozen_short_factor_adv50m_rule201_proxy_stress_daily.csv).
Reproduce the $10M case by adding
`--skip-rule201-trigger-proxy` to the command above; substitute the $50M
baseline and position-log paths to reproduce the wider screen.
