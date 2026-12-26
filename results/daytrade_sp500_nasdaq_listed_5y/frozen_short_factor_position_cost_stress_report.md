# Frozen short-factor position replay under costs and delay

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
absolute difference of `1.1e-16`. Four focused unit tests cover short PnL,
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
