# Split-proxy dollar-ADV correction

**Status: the split-aware results saved before 2026-12-26 are superseded.**
Fifty-four direct result JSON files and 13 dependent position, risk, and
participation JSON files have been marked invalid; two candidate-matrix
aggregates are marked partially affected. Do not use their split-aware
Sharpes, eligibility counts, participation estimates, or action audits as
current corrected results. Fresh runs are recorded in the two
`factor_corrected_adv_*` artifacts in this directory; see the results table
below once the replay batch is complete.

## What was wrong

The Yahoo Finance panel requests auto-adjusted OHLCV. Historical OHLC prices
and share volume are already adjusted for stock splits. Their product
(`close * volume`) is therefore invariant to the change in share units, though
the auto-adjusted close can still carry dividend adjustments. It remains a
split-invariant ADV proxy rather than exact as-traded turnover. The
partial reverse-split proxy correctly multiplied historical prices by known
later split ratios to approximate the pre-event price basis, but it also
multiplied `close * volume` by those ratios. That second adjustment distorted
average dollar volume and the volume-surge feature.

The defect affected split-aware eligibility in the factor walk-forward,
execution-stress, and AMAGO action-replay paths. It did not alter ordinary
walk-forward runs that did not pass reverse-split actions. The corrected helper
now applies the split factor to price eligibility only; dollar ADV and dollar-
volume signals use Yahoo's split-adjusted `close * volume` unchanged. A
regression test checks both forward- and reverse-split share-basis examples and
rejects mismatched input shapes.

## Corrected replay results

| Screen | Delay | Fee / side | Fold test Sharpes | Combined Sharpe | Return | Max drawdown | Five-session bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| $5 price / $50M ADV, rule selected on fold-one validation and frozen | 0 | 5 bp | 0.98, 1.89 | 1.45 | 234.3% | -36.4% | [0.21, 2.96] |
| $5 price / $10M ADV, rule selected on fold-one validation and frozen | 0 | 5 bp | 1.96, 2.55 | 2.23 | 2,436.4% | -63.1% | [0.89, 4.02] |

The first corrected $50M ADV run is below 1.5 combined Sharpe and below 1.5
in its first test fold. Its selected validation rule was five-session close
momentum, short the high-scoring tail, four names, and a 50-session SPY gate.
The two test folds are fixed and have been repeatedly inspected during this
project, so this result is a corrected historical replay, not a fresh holdout.

The corrected $10M run selected 20-session range reversal, short the high
score tail, four names, and the same SPY gate. Its large 2.23 point estimate
comes with a 63.1% maximum drawdown, 93.9% annualized volatility, -1.35 return
skew, and 10.58 Pearson kurtosis. A 10,000-draw moving-block analysis gave a
five-session Sharpe interval of [0.89, 4.02] and an IID-moment PSR estimate of
0.824 for Sharpe at least 1.5; the latter assumes independent returns and is
not a probability of future success. At 25 bp per side the fixed-rule Sharpe
was 1.68, but fold one was 1.40 and maximum drawdown was 64.1%. At 100% annual
borrow and 5 bp it was 1.71, with fold one at 1.43. At 25 bp and 100% borrow it
fell to 1.15. A one-session stale signal at 25 bp and 100% borrow scored 1.57
combined, while fold one was 1.08. These stresses do not establish a stable
edge.

## Risk-cap and small-account follow-up

A causal multiplier capped to 20% annualized volatility using the previous
63 daily returns reduced the corrected $10M stream's realized annualized
volatility from 93.9% to 23.5% and maximum drawdown from 63.1% to 15.3%. The
point Sharpe was 2.36, with test-fold Sharpes 2.29 and 2.47, +185.5% total
return, HAC-20 Sharpe 2.10, and IID-moment PSR 0.877 at the 1.5 threshold. Its
10,000-replicate five-session bootstrap interval was [1.10, 3.90]. This is a
post-hoc risk-grid result on the same inspected test dates; its interval still
extends below 1.5.

Whole-share flooring was then applied after that multiplier, with 5 bp per
side and 5% borrow. At $1,000, Sharpe was 1.61, return +58.9%, max drawdown
-9.9%, and 70.6% of intended orders reached one share; the five-session
bootstrap interval was [0.25, 2.99]. At $5,000, Sharpe was 2.00, return
+99.9%, drawdown -10.5%, and the interval [0.64, 3.41]. At $10,000, Sharpe was
2.19, return +119.4%, drawdown -10.6%, and the interval [0.84, 3.58]. The
whole-share returns reconcile to the continuous risk-targeted stream within
`1.4e-17`, but none of those bootstrap lower bounds reaches 1.5. These are
conditional historical simulations; short locate, margin liquidation, live
borrow, spread, impact, taxes, and queue position are not modeled.

The cost-aligned 25 bp-per-side validation run selected the same range-reversal
rule. Its frozen-rule test Sharpe was 1.68, with fold Sharpes 1.40 and 2.00,
and maximum drawdown -64.1%. Applying the matching 63-session/20% risk cap
reduced volatility to 23.6% and drawdown to -15.6%, with 1.84 Sharpe and fold
Sharpes 1.77 and 1.95. The 10,000-draw five-session interval was [0.59, 3.34],
the IID-moment PSR estimate at 1.5 was 0.678, and HAC-20 Sharpe was 1.73.
After whole-share sizing, the $1,000 account scored 1.07 Sharpe, +35.8% return,
-10.9% drawdown, and interval [-0.26, 2.46]; the $5,000 account scored 1.36;
the $10,000 account scored 1.55, +70.8% return, -11.1% drawdown, and interval
[0.22, 2.93]. The $1,000 point estimate misses 1.5 and the $10,000 interval
remains below target at its lower end.

| Starting capital | Sharpe | Return | Max drawdown | Orders filled | Five-session bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|
| $1,000 | 1.07 | 35.8% | -10.9% | 70.4% | [-0.26, 2.46] |
| $5,000 | 1.36 | 55.8% | -10.8% | 82.5% | [0.01, 2.81] |
| $10,000 | 1.55 | 70.8% | -11.1% | 87.7% | [0.22, 2.93] |
| $25,000 | 1.86 | 100.1% | -11.1% | 90.2% | [0.59, 3.23] |
| $50,000 | 2.06 | 121.4% | -11.1% | 91.6% | [0.78, 3.39] |
| $100,000 | 2.00 | 121.4% | -11.1% | 93.2% | [0.72, 3.35] |
| $250,000 | 1.97 | 123.6% | -11.1% | 94.5% | [0.67, 3.28] |
| $500,000 | 1.95 | 126.8% | -13.5% | 95.9% | [0.58, 3.33] |
| $999,000 | 1.87 | 122.1% | -14.7% | 96.5% | [0.55, 3.25] |

Every account-size bootstrap lower bound remains below 1.5. Larger-account
participation is still computed against daily ADV without a calibrated impact
curve, so the increase in filled orders does not validate capacity.

The corrected AMAGO seed-88 action audit also remains weak under the price and
ADV mask. The logged unmasked targets had Sharpe 3.08, but rejecting the
positions failing the corrected mask left 1.28 Sharpe (1,186 of 2,008
positions executed; bootstrap interval [-0.16, 2.90]). Rescaling the surviving
positions by side scored 0.78. With one additional stale session, the cash-mask
variant scored 0.31. This is a post-hoc replay of logged actions, not fresh
policy inference under corrected observations.

## Limits

The correction does not make the split action history complete. The snapshot
contains reverse splits only, the vendor prices also carry dividend
adjustments, and applying later actions to earlier dates is retrospective.
The roster is current membership applied backward. Daily OHLC bars do not
contain quotes, auction fills, short locates, or name-specific borrow costs.
The corrected replay fixes the specific double-adjustment bug; it does not
resolve those independent data and execution limitations.

The next data gate is a security-level historical panel with dated identifiers,
delisted names, and delisting returns. The [CRSP data description guide](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/#page=74)
documents daily delisting returns and permanent security identifiers that can
support that replay. This workspace's current Yahoo/current-roster snapshot
does not contain that history. Short legs also need date- and share-specific
locate evidence: [SEC Regulation SHO guidance](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-8)
says brokers must have reasonable grounds to borrow and complete a locate on
the short-sale date. A constant borrow APR cannot establish that an order
could have been placed. FINRA's [current frequent-intraday-trading overview](https://syndication.finra.org/content/frequent-intraday-trading-understanding-basics)
also identifies trading costs and intraday margin as account-level variables;
neither is reproduced by this end-of-day OHLC replay.

## Reproduction artifacts

- Corrected 5 bp walk-forward: `factor_corrected_adv_price5_adv10m_frozen_5bp.json` and matching test positions/daily CSVs.
- Cost-aligned 25 bp walk-forward: `factor_corrected_adv_price5_adv10m_frozen_25bp.json` and matching test positions/daily CSVs.
- Delay, fee, and borrow grid: `factor_corrected_adv_price5_adv10m_execution_stress.json`.
- Statistical diagnostics: `factor_corrected_adv_price5_adv10m_statistical_evidence.json`.
- Causal volatility cap: `factor_corrected_adv_price5_adv10m_volatility_controls.json` and its daily multiplier/return CSV.
- Whole-share risk-cap replay: `factor_corrected_adv_price5_adv10m_vol20lb63_small_account_stress.json`.
- Cost-aligned 25 bp risk-cap and whole-share replay: `factor_corrected_adv_price5_adv10m_25bp_volatility_controls.json`, `factor_corrected_adv_price5_adv10m_25bp_vol20lb63_statistical_evidence.json`, and `factor_corrected_adv_price5_adv10m_25bp_vol20lb63_small_account_stress.json`.
- Corrected AMAGO action audits: `amago_seed88_corrected_adv_action_audit.json` and `amago_seed88_corrected_adv_lag1_action_audit.json`.

The corrected factor selection and stress grid can be regenerated with:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 5 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp.json

stockfish-daytrade-factor-execution-stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --latency-sessions 0,1,2 --fee-bps-per-side 5,10,25 --borrow-apr 0.05,1.0 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_execution_stress.json

stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 5 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_5bp.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_riskbase_5bp.json

stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --side short_only --fee-bps 25 --borrow-apr 0.05 --gross-exposure 0.75 \
  --freeze-first-fold-rule \
  --validation-warmup-output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --validation-warmup-fee-bps 25 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp.json

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_test_daily_folded.csv \
  --date-column timestamp --fold-column fold \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_5bp.csv \
  --lookback-days 20,63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls.json

python -m stockfish_homonym.train.frozen_portfolio_risk_sizing \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_test_daily_25bp_folded.csv \
  --date-column timestamp --fold-column fold \
  --warmup-daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_validation_warmup_25bp.csv \
  --lookback-days 63 --target-annual-volatility 0.20,0.25,0.30,0.35 \
  --adverse-variant vol20pct_lb63 \
  --positions-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls.json

stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_5bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --risk-multiplier-column vol20pct_lb63_multiplier \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_vol20lb63_small_account_stress.json

stockfish-small-account-share-stress \
  --positions results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_frozen_25bp_test_positions.csv \
  --daily results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --risk-multiplier-column vol20pct_lb63_multiplier \
  --fee-bps-per-side 25 --borrow-apr 0.05 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_vol20lb63_small_account_stress.json

python -m stockfish_homonym.train.strategy_evidence \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --replicates 10000 --bootstrap-seed 20261226 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_vol20lb63_statistical_evidence.json

python -m stockfish_homonym.train.strategy_evidence \
  --daily-csv results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_volatility_controls_daily.csv \
  --daily-return-column vol20pct_lb63_return \
  --replicates 10000 --bootstrap-seed 20261226 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_corrected_adv_price5_adv10m_25bp_vol20lb63_statistical_evidence.json

python -m stockfish_homonym.train.amago_action_replay \
  --actions results/daytrade_sp500_nasdaq_listed_5y/amago_common_short_seed88_top4_reversalprior005_fee5/test_intraday_actions.csv.gz \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --lag-sessions 0 \
  --output results/daytrade_sp500_nasdaq_listed_5y/amago_seed88_corrected_adv_action_audit.json
```
