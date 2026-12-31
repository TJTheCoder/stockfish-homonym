# Stockfish Homonym

Stockfish Homonym is a stock portfolio research and backtesting project. Its daily and intraday experiments use the integrated reinforcement-learning runtime in `stockfish_homonym/rl/`.

## What changed

The original project trained a recurrent agent in a hand-built C++ market simulator. Its task was to buy a fixed number of shares over a short episode and compete with TWAP on execution shortfall. It did not read historical prices or choose a stock portfolio. The learning runtime now lives inside this repository and installs with the project.

The preserved Magnificent Seven experiment uses AAPL, MSFT, NVDA, AMZN, GOOGL, META, and TSLA, with an eight-dimensional action: total exposure plus seven relative stock preferences. See the original M7 reports and the controlled exposure comparison below.

The data is split chronologically: first 60% for Stockfish RL training, next 20% for validation, and final 20% for the reported test. Feature windows only look backward. Each individual run selects a checkpoint on validation and evaluates the final period once as a contiguous block, but many research variants have reused those same dates; the existing test results are development evidence, not a fresh independent holdout. Episodes sample contiguous windows from the training split. Portfolio exposure is unlevered; the daily day-trading manager also supports a short-only simulation with modeled borrow cost, but does not implement margin accounting, a locate feed, or live order routing.

The day-trading path supports daily open-to-close trades and hourly or sub-hour bars. The fetch command supports Yahoo Finance and Massive aggregate bars: Yahoo hourly history is limited to about two years, while a Massive subscription can expose a longer bars window subject to its plan. Massive bars are OHLCV aggregates, not NBBO quotes or executable fills. Daily Yahoo bars can reach five years and simulate long or short positions from the next session open through that session close; Yahoo data is not an exchange-grade consolidated feed.

## Setup

The project requires Python 3.10+ and supports Gymnasium through 0.29. Create or update the Conda environment, then install this repository:

```bash
conda env update -n stockfish-homonym -f environment.yml --prune
conda activate stockfish-homonym
pip install -e '.[test]'
```

The reinforcement-learning runtime, environment wrappers, replay storage, and policy networks are packaged under `stockfish_homonym/rl/`. They require no separate install or runtime package. The integrated code retains its MIT license notice at `stockfish_homonym/rl/LICENSE`. Training can run on CPU, though broad-universe experiments are faster with a GPU.

Completed historical model-weight and training-state checkpoint files were
removed during cleanup; experiment configs, reports, validation score tables,
daily returns, and action traces remain. The paths, byte counts, and SHA-256
digests are recorded in the
[2026-12-31 cleanup manifest](results/checkpoint_cleanup_manifest_20261231.json).

## Run the controlled exposure experiment

```bash
stockfish-run
```

The command downloads/caches daily adjusted prices from 2010 onward, trains a fresh 8D policy and seven-action control with the original training budget and seed, and compares both on the same test range. It reuses a saved seven-action checkpoint when present and rebuilds that control when compact cleanup removed its weights. It writes to new isolated run folders so prior results are retained:

- `data/daily_adjusted_close.csv` — downloaded price cache
- `artifacts/magnificent7_exposure8_2026-12-13/` — new Stockfish RL checkpoint and replay buffer
- `results/magnificent7_exposure8_2026-12-13/report.md` — controlled comparison and behavior statistics
- `results/magnificent7_exposure8_2026-12-13/` — metrics, daily action traces, training/validation performance, and plots

Useful overrides:

```bash
stockfish-run --epochs 8 --actors 2 --refresh-data
stockfish-run --start 2012-01-01 --end 2026-01-01 --episode-steps 252
python -m pytest -q
```

The first run may take several minutes on CPU. The dataset must have at least 1,000 synchronized daily observations. A cached download can be reused with the default command.

## Run the dynamic-universe S&P 100 proxy experiment

```bash
python -m stockfish_homonym.train.sp100_experiment
```

This experiment uses a 128-slot observation and a 129-dimensional cash-plus-stock action. Shared per-stock encoders and action heads preserve permutation equivariance; identity IDs track issuers and share classes across ticker changes, and masks distinguish padding, active names, valid prices, and trade eligibility. The market representation feeds Stockfish RL's temporal Transformer. The cash-first hierarchical decoder produces long-only weights summing to one. Point-in-time security values and membership-driven liquidations are tracked by stable security IDs, with 5 basis-point costs on actual trades.

The free historical membership source reconstructs quarterly S&P 100 rosters from SEC-filed OEF ETF holdings. It is **not official point-in-time S&P 100 constituent history** and has missing snapshots and approximate effective dates. The report labels this as a proxy, delays each roster until its recorded public date, and records incomplete Yahoo price coverage. OEF is used as an ETF proxy for the capitalization-weighted S&P 100, not as an index series.

The default run uses the 20-epoch, 4-actor, 252-steps-per-actor, 16-batch budget and seed 7. It writes new files without replacing the previous M7 experiments:

- `data/sp100_proxy/` — membership cache, ticker prices, and stable-ID price panel

The historical test interval has already been used by earlier work and is a development comparison, not a fresh independent holdout. The trained policy was lower-return than the simple portfolio and ETF benchmarks in this run; it should not be treated as having found an investment edge.

## Broad S&P 500 and Stockfish RL manager research

The free broad-universe research loader caches adjusted daily closes for current S&P 500 constituents and SPY/QQQ reference series. Run the causal factor controls first, then the five-day Stockfish RL selection manager:

```bash
stockfish-factor-research --data data/us_large_universe --output results/large_universe_factor
stockfish-large-manager --data data/us_large_universe --output results/large_universe_manager
```

The constituent roster is the current roster, applied to historical prices, so backtests have survivorship bias. The cached December 2026 panel contains the S&P 500 roster and QQQ reference; the live Nasdaq 100 roster endpoint timed out during this download. The manager uses Stockfish RL MultiBinary training. Its optional deterministic top-eight evaluation projects learned Bernoulli scores to exactly eight names, so that result is separate from the trained Bernoulli action distribution.

## Intraday Stockfish RL manager and cooperative GPU queue

The day-trading path uses causal per-stock features, a Stockfish RL temporal policy, a permutation-equivariant MultiBinary security scorer, an action-conditioned entity critic, and a learned global trade gate. The gate can leave the portfolio in cash or scale gross exposure below its configured maximum; selected names share that exposure equally. All manager simulations scale exposure as needed to cap simultaneous gross entry notional at the lower of current equity and $100,000; backtest leverage cannot exceed 1×. With daily OHLC it observes the prior close, enters at the next session open, and exits at that session close, so it carries no overnight equity. `--intraday-stop-loss-pct` optionally triggers long stops on the session low and short stops on the session high, with adverse fill slippage set by `--stop-slippage-bps`; daily OHLC does not reveal the actual trade path, halts, or executable stop fills, so this is a stop proxy. Hourly and sub-hour files use completed-bar signals and next-open fills. It charges the configured turnover cost. The fetch default requests the current S&P 500 plus Nasdaq 100; use `--universe sp500` for only the S&P 500, `--universe nasdaq_listed` for the full current Nasdaq symbol directory plus S&P 500, or `--universe nasdaq_stocks` for the directory with ETFs and named warrants, rights, units, preferred securities, and debt instruments removed. Choose `--provider massive --period 5y` for plan-authorized longer hourly bars; set `MASSIVE_API_KEY` or `POLYGON_API_KEY` in the environment. The downloader never stores the key in its output manifest. These are static current rosters across historical dates and have survivorship bias. The trainer auto-sizes set capacity to the supplied universe, with a 768-slot floor; `--capacity` can override it.

On intraday transitions where execution must flatten (the session's final bar
or the sampled episode's last step), the observation marks all names
ineligible. This prevents the policy from choosing a basket the simulator will
ignore.

The current $100,000-per-session deployment-cap replay is documented in the
[$100k cap report](results/daytrade_sp500_nasdaq_listed_5y/capital_cap_100k_20261230/report.md).
Here $100,000 means the maximum combined gross entry notional across positions;
the $10M/$50M/$100M figures in older experiments are minimum average-dollar-
volume stock screens, not account capital. On the frozen 502-session daily
candidate, the $100,000 account's 5 bp replay scored 2.89 Sharpe, while the
same positions at 25 bp per side lost 36.9%; quote-level fills, locate
availability, and impact are not yet validated.

For manager ablations, `--disable-identity-embeddings` suppresses learned ticker-ID effects in its timestep encoder, actor, and critic. `--disable-trade-gate` disables the global cash/exposure gate; `--trade-gate-initial-logit` controls its starting logit (default 2.0, or about 88% gate probability); `--disable-cardinality-calibration` lets the policy learn its expected stock count without calibrating it to `--top-k`. `--momentum-prior-scale` adds daily normalized 120-session momentum and is rejected on intraday panels, whose feature channels differ. Hourly RL can use `--vol-adjusted-78bar-prior-scale`, which adds normalized 78-bar log momentum minus half normalized 78-bar volatility, matching the fixed hourly momentum comparator. `--intraday-momentum-prior-scale` adds daily normalized mean open-to-close return over the prior 20 sessions, and `--range-reversal-prior-scale` adds the daily trailing 20-session mean `(high-low)/close` range. `--signal-lag-steps` (also available as the legacy `--signal-lag-sessions`) delays the selected basket by extra manager decisions in evaluation, with cash during warm-up; one step is one bar for intraday data and one session for daily data. `--excluded-symbols-file` supports a static universe-exclusion sensitivity. Short-side `--rule201-open-gap-drop-pct` is an optional daily-OHLC sensitivity that skips a selected short if its next-session open is down by the configured percentage or more from the prior close; it is not a quote-level Rule 201 replay.

For daily bars downloaded with split adjustment, `--reverse-split-actions` accepts a CSV with `symbol,date,split_ratio` columns and applies the dated reverse-split factors to the price eligibility screen in training, validation, controls, and fee replays. It leaves the supplied OHLC series in use for PnL and computes dollar ADV from `close * volume`; the available action file is partial, omits forward splits, and cannot remove dividend-adjustment effects from Yahoo prices.

The latest split-aware short-side validation batch ran ten seeds with a $10 price floor and $50M trailing ADV floor. Mean selected Sharpe was -0.046, mean return -17.72%, mean max drawdown -44.32%, and no seed reached Sharpe 1.5; all ten were rejected before another replay of the reused test interval. The equal-weight ensemble also failed at -0.040 Sharpe and -17.09% return. A matched long-only momentum pair failed at -1.070 and -0.646 validation Sharpe, and a confidence-threshold sweep did not improve the strict-screen seeds. The no-identity hourly S&P 500 RL batch scored -2.93 and -5.31 Sharpe at 10 bp; one seed reached 1.69 at 1 bp, but both lost at 5 bp. A 0.005 persistence prior reduced turnover in one seed but still yielded only 0.16 Sharpe at 5 bp, while the other seed scored -3.32. See the [ten-seed short-side report](results/daytrade_sp500_nasdaq_listed_5y/rl_split_aware_price10_adv50_validation_report.md), [long-only momentum report](results/daytrade_sp500_nasdaq_listed_5y/rl_long_momentum_split_aware_validation_report.md), [confidence-threshold report](results/daytrade_sp500_nasdaq_listed_5y/rl_confidence_gate_price20_adv100_report.md), [hourly RL report](results/daytrade_sp500_60m_2y/rl_hourly_validation_report.md), [hourly no-identity and fee-sensitivity report](results/daytrade_sp500_60m_2y/rl_hourly_noidentity_ablation_report.md), [hourly persistence report](results/daytrade_sp500_60m_2y/rl_hourly_persistence005_report.md), and [research analysis](docs/rework-analysis.md) for full statistics and execution limitations.

The later 60/20/20 RL screen used a 2025 validation year and four fresh seeds; its best Sharpe was 0.458, so the 2026 test block stayed closed for those policies. A matched long-short 20-session range-reversal screen then scored 2.96 at 5 bp and one stale session with the daily-OHLC short-entry proxy enabled; it scored 2.28 at 10 bp but 0.59 at 25 bp, and 0.40 at a $100M ADV floor. Whole-share simulations from $1,000 to $999,000 had point Sharpes above 1.5 at 5 bp, but every bootstrap lower bound stayed below 1.5 and fills, borrow, spread, and impact remain uncertain. The common-stock filtered ridge screen with abstention, stops, and volatility gates failed at -1.08 combined Sharpe at 5 bp and -1.26 at 25 bp. See the [recent screen report](results/daytrade_sp500_nasdaq_listed_5y/research_screen_20261228.md), [range-reversal cost/latency and capital artifacts](results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/), [archived ridge risk grids](results/daytrade_sp500_nasdaq_listed_5y/ridge_risk_walkforward_20261228/), [archived RL reports and action traces](results/daytrade_sp500_nasdaq_listed_5y/rl_recent60_range025_stop10_downside10_20261228/), [high-liquidity factor grids](results/daytrade_sp500_nasdaq_listed_5y/factor_price20_adv100m_20261228/), and [broader-universe factor grids](results/daytrade_sp500_nasdaq_listed_5y/factor_price5_adv10m_20261228/).

`stockfish-daytrade-walkforward` can filter to an explicit stock roster with `--symbols-file` and narrow its nested ridge/rule grid with `--target-modes`, `--alphas`, `--clip-quantiles`, `--top-k-values`, and `--gate-windows`; existing defaults are unchanged. The current screen also uses `--min-scores`, `--stop-losses`, and `--max-spy-vols` to compare cash abstention, OHLC stop proxies, and market-volatility limits. Exact 5 bp and 25 bp commands and full validation grids are archived in the ridge risk results linked above. For the factor walk-forward, the daily-OHLC short-entry proxy is on by default; `--disable-rule201-proxy` reproduces the no-proxy sensitivity and should not be interpreted as quote-level Rule 201 evidence.

The factor walk-forward also accepts `--max-range-mean20` as a signal-date ceiling on the prior 20-session mean `(high-low)/close` range. The fixed 2.5% and 5% ceiling sensitivity lost money in both frozen test folds at 10 bp and 25 bp per side, so these filters were rejected; see the [range-cap sensitivity report](results/daytrade_sp500_nasdaq_listed_5y/range_cap_sensitivity_20261230/report.md). Yahoo can refresh a bounded date window with `--start YYYY-MM-DD --end YYYY-MM-DD` (`--end` is exclusive), which is useful for prospective data checks without splicing recent bars into the frozen five-year panel.

The canonical bar file is a long-form CSV with `timestamp,symbol,open,high,low,close,volume` columns. Keep OHLC prices consistently adjusted for splits and distributions across the supplied history; the Yahoo helper requests adjusted OHLC. The canonical loader rejects non-finite values, quarantines individual bars with impossible high/low bounds, and records removed-row counts in its source manifest. When a symbol filter is supplied, it reads the CSV in bounded chunks and discards unrequested symbols before normalizing and retaining rows; duplicate bars are checked across chunk boundaries. Direct CSV readers used by replay, stress, and capacity tools apply the same OHLC bounds check, reject duplicate selected symbol/date bars, and treat quarantined price rows as unavailable; invalid dates remain gaps in rolling ADV windows. Fetch five years of S&P 500 daily bars and train an open-to-close day-trading manager with:

```bash
stockfish-intraday-fetch --universe sp500 --interval 1d --period 5y \
  --output data/intraday_sp500_daytrade_5y.csv
stockfish-intraday-manager --bars data/intraday_sp500_daytrade_5y.csv \
  --output results/daytrade_seed19 --min-history-sessions 750 \
  --episode-bars 252 --fee-bps 1 --seed 19
```

For an explicit Yahoo window, add both date bounds, for example:

```bash
stockfish-intraday-fetch --universe nasdaq_stocks --provider yfinance \
  --interval 1d --start 2026-12-01 --end 2026-12-30 \
  --output data/yahoo_adjusted_daily_2026-12-01_2026-12-29.csv
```

The fetched window is recorded in the source manifest and remains a separate
data file; it is not an independent long-horizon backtest.

The default research gate requires 750 sessions. Train/validation/test are chronological 60/20/20 splits, and final Sharpe is computed from daily open-to-close returns after entry and exit costs. The test report includes a block-bootstrap interval and 63-session rolling Sharpe summary alongside the full-period Sharpe. Each run selects its checkpoint on validation and evaluates the test dates once; those same dates were reused across variants and are no longer a fresh holdout. The roster is current membership, so historical survivorship bias remains.

### Intraday execution-lag and cost stress

The cached hourly panel covers about two years, not five. Use it to stress the fixed-rule baseline before relying on any Stockfish RL result:

```bash
stockfish-intraday-execution-stress \
  --bars data/intraday_sp500_nasdaq100_60m_2y.csv \
  --output results/intraday_sp500_nasdaq100_60m_execution_stress.json \
  --latency-bars 0,1,2,4 --cost-bps-per-side 1,5,10,25,50 \
  --rebalance-modes every_bar,session_open
```

The tool fits channel normalization on the first 60% of dates, selects a factor and ranking direction on the next 20% at the configured selection cost, then evaluates the unchanged choice on the final 20%. It selects separately for `every_bar` and `session_open`; the second mode holds the open-of-session basket until it exits at the last bar's open. A latency of one bar uses a signal from one additional completed hourly bar earlier and fills at the next available open. Cost scenarios are all-in per dollar traded on each side; they are stress proxies for commission, half-spread, and slippage, not estimates from historical quotes. Results include a five-session block-bootstrap interval, 63-session rolling Sharpe, positive-session concentration, annual turnover, order notional as a fraction of trailing 20-bar dollar volume, and a session-flat SPY reference. The hourly Yahoo panel is not quote-level data, its constituent list is current rather than point-in-time, and the final test window is short relative to a five-year claim.

On the cached 518-stock-plus-SPY panel, the final test contains 101 sessions from August 4 through December 24, 2026. Validation selected `vol_adjusted_78bar` with `every_bar` and `vol_adjusted_12bar` with `session_open`, both with highest-score ranking. `every_bar` achieved Sharpe 2.42 at 1 bp per side, but its five-session block-bootstrap interval was [-0.60, 5.09]. At 5 bp per side its Sharpe was 1.34 with interval [-1.80, 4.01]; only one of 39 rolling 63-session windows reached 1.5. One, two, and four stale-bar delays at 5 bp reduced the `every_bar` test Sharpes to 1.00, 0.72, and -0.10. The top five positive sessions contributed 10.71 percentage points; dropping them lowered its Sharpe to -1.24. The once-per-session mode scored -2.34 at 5 bp with no delay. This is a short, previously inspected test window, so these results do not establish a stable 1.5+ edge. See the [full execution-stress report](results/intraday_sp500_nasdaq100_60m_execution_stress_report.md) and machine-readable artifacts under `results/intraday_sp500_nasdaq100_60m_execution_stress*`.

Before training, compare momentum, reversal, volatility-adjusted, and SPY trend-gated rules on the validation dates only:

```bash
stockfish-daytrade-factors --bars data/intraday_sp500_daytrade_5y.csv \
  --output results/daytrade_validation_factors.csv --fee-bps 1
```

This sweep does not read the held-out test interval.

The ridge evaluator fits a compact cross-sectional model on the first 60% of
the daily panel and replays next-open-to-close fills in `DayTradePortfolioEnv`.
It can restrict fitting and trading to stocks above a prior-close price and a
trailing average dollar-volume threshold:

```bash
stockfish-daytrade-ridge --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --target-mode raw --alpha 1 --top-k 8 --exposure 0.75 \
  --spy-sma-sessions 50 --min-price 1 --min-dollar-adv 1000000 \
  --adv-sessions 20 --fee-bps 5 \
  --output results/daytrade_sp500_nasdaq_listed_5y/daily_ridge.json
```

To choose model strength, target clipping, long/reverse side, top-k, and SPY
trend gate on validation, use the ridge sweep. It exact-replays only the
validation winner and final test:

```bash
stockfish-daytrade-ridge-sweep \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --alphas 0.1,1,10 --target-modes raw,residual --clip-quantiles 0,0.01,0.05 \
  --min-price 1 --min-dollar-adv 1000000 --adv-sessions 20 --fee-bps 1 \
  --output results/daytrade_sp500_nasdaq_listed_5y/ridge_validation_grid.json
```

The 720-rule sweep selected residual-target ridge alpha 0.1, clipped at the
training 1st/99th percentiles, long top four, with an SPY 50-session gate. It
scored 1.80 on validation and 0.55 on the final-year test; test max drawdown
was 32.7%, and only 23% of 63-session test windows reached 1.5. The sweep grid
and exact replay are under `results/daytrade_sp500_nasdaq_listed_5y/ridge_validation_grid*`.

The daily environment also exposes a train-normalized 20-session dollar-volume
surge feature in the existing feature slot, and the ridge trainer now excludes
the first validation fill from its training labels. A fresh 720-rule sweep with
both changes selected residual ridge alpha 0.1, 1% clipping, long top 16, and
the SPY 50-session gate: validation Sharpe 1.63, exact held-out test Sharpe
1.06, test maximum drawdown 5.8%, and 52% of rolling 63-session test windows
at or above 1.5. Its 5-session block-bootstrap interval is [-0.96, 3.35], so
this improves the previous test result but does not establish consistent
1.5 Sharpe. Artifacts are under
`results/daytrade_sp500_nasdaq_listed_5y/ridge_volume_validation_grid*`.
The volume-aware simple-factor sweep selected 20-session intraday momentum
with a 20-session SPY gate and top eight stocks; it scored 0.03 on validation
and 0.21 on test, with -61.9% test drawdown. Its artifacts are
`daily_factor_volume_validation.csv` and `daily_factor_volume_test.json` in
the same results directory.
Training ridge against daily cross-sectional rank targets did not help: the
240-candidate validation sweep selected a rule with -0.79 validation Sharpe
and 0.70 test Sharpe (test drawdown -20.4%). A four-way allocation sweep around
the best volume-aware ridge model selected equal weights again; the other
weighting choices did not beat its 1.63 validation Sharpe. Rank and weighting
artifacts are `ridge_rank_volume_validation_grid*` and
`ridge_weight_validation_grid*`.
At 5 bp per side, validation selected softmax weights but the exact test
Sharpe fell to 0.44 (4.4% return, 11.1% annual volatility, -7.4% drawdown);
only 20% of rolling 63-session windows reached 1.5. This cost sensitivity
does not support a consistent 1.5 claim.
The CPU MLP scorer overfit the training/validation regime: its selected
checkpoint reached 1.82 validation Sharpe but -0.07 test Sharpe at the same
5 bp cost, with -34.9% test drawdown and 11% of rolling 63-session windows at
or above 1.5. Its source is `stockfish_homonym/train/day_trade_mlp.py`; the
model, validation grid, and exact test replay are under
`results/daytrade_sp500_nasdaq_listed_5y/daily_mlp_volume_5bp*`.

The full current Nasdaq-listed plus S&P 500 fetch contains 5,911 returned
symbols and 5,035,907 daily bars across 2021-12-27 through 2026-12-24. This
broader panel exposed a major execution issue: an unfiltered replay reached
2.60 test Sharpe at 1 bp, but selected hundreds of low-price and zero-volume
symbols, including warrants and units, so that number is not treated as
tradable evidence.

At the $1 price / $1M 20-session average dollar-volume gate, the fixed ridge
setting reaches test Sharpes 2.85 / 2.67 / 2.44 at 1 / 5 / 10 bp per side, but
its validation Sharpes are -2.49 / -2.70 / -2.98. The 5-session bootstrap
lower bounds are below 1.5, and only 56–67% of 63-session test windows reach
1.5. This is a recent high-volatility small-cap regime result, not
consistent performance. About 29% of selected position-days are in stocks
below $5, and most selected position-days have under $10M average dollar
volume.

With the stricter $5 / $10M 20-session liquidity gate and 5 bp fees, ridge test
Sharpe is -1.84. A 68-rule validation-only factor sweep under those same
constraints had no positive validation Sharpe; its top rule (120-session
momentum, top four) scored -0.75 on validation and -1.54 on the final-year
test. The validation and test report is
`results/daytrade_sp500_nasdaq_listed_5y/daily_factor_validation_winner_test_price5_adv10m_fee5bp.json`.
All full-universe replays and per-day positions are under
`results/daytrade_sp500_nasdaq_listed_5y/`.

On the smaller current S&P 500 plus Nasdaq 100 panel, an exploratory
ridge configuration had train/validation/test Sharpes of 0.82 / 1.67 / 1.72
at 1 bp; the same rule fell to 1.25 at 5 bp and 0.65 at 10 bp. It was found
after inspecting test results and does not establish consistent performance.
Exact replays and model coefficients are under
`results/daytrade_sp500_nasdaq100_5y/daily_ridge_*`.

Selecting only the highest validation-Sharpe ridge setting (residual target,
alpha 0.01, top four, same exposure and trend gate) yields a 3.29 validation
Sharpe but only 1.05 on the final-year test block. This is the appropriate
validation-only comparison and does not reach the target. Its exact replay is
`results/daytrade_sp500_nasdaq100_5y/daily_ridge_validation_winner_resid_alpha001_top4_sma50.json`.

For a fixed hourly factor rule, `stockfish-intraday-rule` replays fills and
position carry through `IntradayPortfolioEnv` and reports chronological
train/validation/test metrics:

```bash
stockfish-intraday-rule --bars data/intraday_sp500_60m_2y.csv \
  --factor vol_adjusted_78bar --side long --top-k 8 --exposure 0.75 \
  --spy-sma-bars 78 --fee-bps 1 \
  --output results/intraday_exact_rule.json
```

The current two-year S&P 500 hourly panel (2024-12-24 through 2026-12-24)
produces train/validation/test Sharpes of -1.32 / 3.08 / 2.48 for that rule at
1 bp per side. Across all 502 sessions its Sharpe is 0.50. With 5 bp per side,
the latest test block falls to 1.27. This factor was inspected during the wider
rule sweep, so its test block is not a fresh, untouched holdout. The 1.5 target
has not been established consistently across the full sample or under the
higher cost assumption. The final 101-session test block's 5-session block
bootstrap interval is [-1.04, 4.53], and 36% of its 63-session rolling windows
reach 1.5. Exact replay artifacts are under
`results/intraday_sp500_hourly_seed19_eval/`.

The expanded current S&P 500 plus Nasdaq 100 panel contains 518 stocks plus
SPY and 638,334 daily bars across the same five-year period. On that panel, the
validation-selected daily factor has a test Sharpe of 0.68. Four independent
30-epoch Stockfish RL runs (seeds 7, 19, 31, and 43) produced test Sharpes -1.30,
-1.44, 0.29, and -1.58; none reached 1.5. Their report is
`results/daytrade_sp500_nasdaq100_5y/rl_seed_summary.json`.

On the expanded two-year hourly panel, the fixed `vol_adjusted_78bar` rule has
train/validation/test Sharpes -1.56 / 2.35 / 2.42 at 1 bp per side and a
full-sample Sharpe of 0.19. The independent replay in the execution-stress
report reproduces the held-out 2.42 and adds per-side cost and stale-signal
scenarios. At 5 bp its test Sharpe is 1.34, with a five-session block-bootstrap
interval of [-1.80, 4.01]; only 2.6% of the 63-session rolling windows reach
1.5. At 10 bp the test Sharpe is approximately zero. The test dates were
already inspected in the wider hourly search, so the replay is not a fresh
holdout. These results show a recent positive regime at optimistic costs, not
a stable 1.5+ result across execution assumptions. Exact artifacts are under
`results/intraday_sp500_hourly_seed19_eval/` and
`results/intraday_sp500_nasdaq100_60m_execution_stress*`.

The Stockfish RL seed-31 checkpoint, metrics, and scheduler log are under
`results/daytrade_sp500_nasdaq100_5y_seed31/` and
`results/daytrade_sp500_nasdaq100_5y_seed31_logs/`. Seed-specific folders for
the other three runs are in `results/`; their shared scheduler log is under
`results/daytrade_sp500_nasdaq100_5y_replication_logs/`. The daily factor run
is under `results/daytrade_sp500_nasdaq100_5y/`.

A separate 30-epoch Stockfish RL run trained on the current S&P 500 plus Nasdaq 100
60-minute panel (two years, 518 stocks plus SPY, seed 59). Its validation
Sharpe was -5.88 and held-out Sharpe was -4.97 at 5 bp all-in turnover cost,
with -23.45% total return and a five-session bootstrap interval of [-8.61,
-2.97]. Separate checkpoint replays scored -1.13 Sharpe at zero cost and
-2.01 at 1 bp; zero-cost Sharpe's five-session bootstrap interval was
[-4.65, 1.13]. The run completed 200 optimizer updates after five initial epochs
without updates while replay filled. A second process loaded the saved policy
and reproduced the test metrics and daily policy returns to floating-point
tolerance. This confirms replay reproducibility, not another independent test;
the two-year hourly sample and vendor execution assumptions remain limitations.
A nine-value validation-only persistence-prior sweep reduced validation
turnover, but the selected prior still scored -2.31 Sharpe on the already-used
test block; it cut annualized turnover from 1,057 to 396 and produced only
eight distinct baskets across 700 hourly decisions. The CLI can run a
validation replay without touching test data. The grid and persistence result
are included in the linked report. A persistence-aware retrain completed 200
optimizer updates; its top-eight result scored -2.06 Sharpe. A validation-only
basket-size sweep selected two names, but its repeated holdout replay scored
-0.06 Sharpe with -2.16% return and a five-session bootstrap interval of
[-3.60, 2.63]. It also missed the target.
Full protocol and artifacts are in
[`results/intraday_sp500_nasdaq100_60m_rl_seed59_report.md`](results/intraday_sp500_nasdaq100_60m_rl_seed59_report.md).

The newest 5 bp Stockfish RL run uses the volume feature and the cooperative GPU
queue. The queue paused its process when GPU utilization reached 76% and
resumed below the 50% threshold; the job then completed with exit code 0. Its
validation-selected checkpoint had -0.83 validation Sharpe and -0.70 test
Sharpe, so this Stockfish RL training run did not reach the target. Its metrics and
scheduler log are under
`results/daytrade_sp500_nasdaq100_5y/rl_volume_seed19_5bp/` and
`results/daytrade_sp500_nasdaq100_5y/rl_volume_scheduler_logs/`.

Two nested expanding-window ridge evaluations selected parameters only on each
fold's validation year, then replayed the following year. The long-only run at
5 bp had fold test Sharpes -0.10 and 1.83 and combined test Sharpe 0.93 across
502 sessions; 44% of its 63-session rolling windows reached 1.5 and its
5-session block-bootstrap interval was [-0.54, 2.47]. The initial dollar-neutral
long/short run at the same cost had fold test Sharpes -0.56 and 0.85 and
combined Sharpe 0.16. These runs do not show stable 1.5+ performance. The
long/short implementation and its fold grids are available through
`stockfish-daytrade-long-short` and are saved under
`results/daytrade_sp500_nasdaq100_5y/long_short_nested_5bp*`.

Further long/short checks added a validation-selected minimum score-spread
filter and three gross-exposure settings. The combined two-fold test Sharpe was
0.05; its chosen rules traded rarely and did not transfer their validation
returns. Monthly causal refits of those frozen validation choices produced a
combined Sharpe of -1.06, including one test fold with no trades and another at
-1.50. Those results are in `long_short_spread_gate_5bp*` and
`long_short_monthly_refit_5bp*` under the same results directory.

A second validation-only sweep directly ranked 10 causal signals: overnight
gaps, recent intraday and close returns, 5/20/60-session momentum, range, and
volume surge. It selected a one-day reversal for the first fold and 20-session
momentum for the second, but their held-out test Sharpes were -2.63 and -0.81;
combined Sharpe was -1.63 with a 5-session block-bootstrap interval of
[-2.95, -0.44]. Run or inspect it with:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq100_daytrade_5y.csv \
  --min-price 5 --min-dollar-adv 10000000 --fee-bps 5 \
  --output results/daytrade_sp500_nasdaq100_5y/factor_long_short_walkforward_5bp.json
```

Its fold grids and daily returns are under
`results/daytrade_sp500_nasdaq100_5y/factor_long_short_walkforward_5bp*`.

## Full Nasdaq common-stock factor study

**Correction notice (2026-12-26):** Reverse-split-aware results summarized in
this section and in the linked stress reports are superseded: the former
implementation multiplied Yahoo's already split-adjusted dollar turnover by
split ratios a second time. The corrected price-only split proxy and fresh
ADVs are documented in the
[split-proxy correction record](results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md).
The main walk-forward without reverse-split actions is not affected by this
specific calculation bug.

The corrected $5/$10M short-only rule has a 2.23 combined point Sharpe at
5 bp per side, but a -63.1% drawdown; a 10,000-replicate five-session bootstrap
interval is [0.89, 4.02]. A lagged 20% volatility cap reduces the drawdown to
-15.3% and leaves a 2.36 point Sharpe, but its bootstrap lower bound is 1.10.
With whole-share sizing after that cap, the $1,000 account has Sharpe 1.61 and
-9.9% drawdown, while its bootstrap lower bound is 0.25. Those point estimates
do not meet a statistically supported 1.5 threshold, and all use the same
historically inspected test dates. The complete corrections, stress results,
and artifacts are in the
[split-proxy correction record](results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md).
With fold-one rule selection aligned to 25 bp costs and the same risk cap,
the $1,000 whole-share point Sharpe falls to 1.07; at $10,000 it is 1.55, but
the five-session bootstrap interval is [0.22, 2.93].

Applying a conservative Rule 201 OHLC proxy at 25 bp rejected 612 short
entries and reduced the frozen stream to 1.40 Sharpe (folds 1.02 and 1.91,
-61.6% drawdown). A 63-session volatility target chosen on validation (40%)
scored 1.34 on that filtered test stream, with -38.5% drawdown and a
five-session bootstrap interval of [-0.15, 3.18]. The 10% target's 1.51
combined point estimate came from an exploratory test-period grid and still
scored 1.49 on the second fold, so the walk-forward result does not meet 1.5.
With the validation-selected target and whole-share sizing, $1,000 scored 1.07
Sharpe and $10,000 scored 1.91, but the $10,000 five-session bootstrap
interval was [0.37, 3.61]; $999,000 scored 1.42. Every tested capital level's
lower interval bound stayed below 1.5, and removing the five best days left
each account-size Sharpe below 1.5.
See the [Rule 201 proxy and risk-target analysis](results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md#short-sale-price-test-proxy-and-risk-target-selection).
The corrected factor walk-forward now applies that same proxy during
validation scoring and test-position generation; it selected the same rule
and exactly reproduced the standalone stress stream.

`stockfish-intraday-fetch --universe nasdaq_stocks --interval 1d --period 5y`
uses the current Nasdaq Trader roster with its ETF flag and security names to
exclude ETFs, named warrants, rights, units, preferred securities, and debt
instruments, then adds current S&P 500 members. The saved December 2026 common
stock roster contains 3,757 names; 3,756 have bars in the five-year Yahoo panel.
The exact symbol list used here is
`results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt`.

A two-fold expanding walk-forward sweep considered 240 validation-only rules
per fold. Its strongest repeated factor was reversal of the trailing 20-session
high-low range: short the higher-range names and long the lower-range names,
then flatten at the close. With a $5 minimum adjusted price, $10M 20-session
average dollar volume, a $10,000 adjusted-price ceiling, 75% gross exposure,
5 bp per-side costs, and 5% annual borrow cost, test Sharpes were 3.81 and 3.67
for 2024-12-24–2025-12-24 and 2025-12-26–2026-12-24. Combined Sharpe was 3.61,
the 5-session block-bootstrap interval was [2.05, 5.37], and 86% of 63-session
windows reached 1.5. The combined Sharpe remained 3.18 at 25 bp per side; with
$10 minimum adjusted price and $50M average dollar volume, it was 3.95 at 5 bp.

The position audit reconciles each day's net return to selected positions and
fees within 2e-15. However, this result is short-side driven: the short leg's
cumulative daily contribution was +2.31 while the long leg's was -0.16. It also
depends on names with reverse-split histories. Of 3,757 roster symbols, 889 had
at least one reverse split in the five-year window; in an intentionally
retrospective robustness sensitivity, removing all of them reduced combined
Sharpe to 0.41 at 5 bp and -1.41 at 25 bp. Removing only names with two or more
reverse splits yielded 1.71 at 5 bp, but the second test fold
was 1.14; at 25 bp the combined value was 0.35. The 25 bp run with a 500% annual
borrow-cost stress produced 0.32. The high base-case Sharpe is therefore a
measured backtest result under its stated short-borrow assumption, not evidence
that the edge is broadly available or reliable in live short selling; historical
borrow availability, locate failures, halts, and market impact are not modeled.

The exact 5 bp run, including fold grids, daily returns, and position-level
audit, is under
`results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp*`.
The split action snapshot and robustness runs are in the same directory. To
replay the main experiment:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --adv-sessions 20 --gross-exposure 0.75 --fee-bps 5 --borrow-apr 0.05 \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp.json
```

**Execution-assumption update (2026-12-28):** the older long-short range-factor
headline results above were computed without the later daily-OHLC Rule 201
short-entry proxy. A matched current replay reproduces 4.53 Sharpe with that
proxy off; with the proxy on, the 5 bp one-session-lag run scores 2.96 and the
25 bp one-session-lag run scores 0.59. The proxy is a conservative sensitivity,
not an NBBO determination, so the actual effect remains unknown without
quote-level data. The full proxy, lag, cost, statistical, and whole-share
results are in the
[`range-reversal sensitivity archive`](results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/).

The follow-up added validation-selected long-only and short-only modes, a
causal stale-signal delay, and a retrospective partial reverse-split
correction for historical price and dollar-ADV eligibility. The correction
uses split events observed later in the sample, so it is a sensitivity check,
not a point-in-time trading screen. On the full common-stock panel, a short-only
240-rule sweep at a $10 floor and $50M ADV scored 3.79 Sharpe at 5 bp per side,
but excluding the 889 reverse-split-history names reduced it to -0.21. Applying
the known split-ratio proxy and reselecting rules reduced the zero-delay result
to 0.38; one extra stale session rose to 1.26, but its two test folds were only
1.31 and 1.21 and its bootstrap interval was [0.14, 2.58]. Two stale sessions
scored 0.53. At 25 bp per side or 100% annual borrow, the one-session-delay
proxy result was near zero. The wider $5/$10M split-proxy screen also scored
0.53, with fold Sharpes 2.12 and -0.68. On the 504-symbol S&P 500 panel, short-only and
long-only scored -1.74 and -0.40. None of these validation-selected runs
demonstrated 1.5 Sharpe on both test folds under the partial split-aware screen.
Inverse-20-session-volatility sizing on the wider screen scored 0.10 combined,
with fold Sharpes -0.05 and 0.16, so reducing high-volatility position weights
did not stabilize the short basket.
At $5M capital, the wider screen's 95th-percentile order was 20.6% of trailing
ADV in fold one; the narrower lagged screen reduced it to 2.0% but its Sharpe
was only 1.26. The report includes the participation diagnostics.
The split snapshot is incomplete and the roster remains current rather than
point in time. Full fold tables, per-session returns, position audits, and
assumptions are in the
[`single-sided split-aware walk-forward report`](results/daytrade_sp500_nasdaq_listed_5y/single_sided_split_aware_walkforward_report.md).

Because the two-fold selector uses fold one's test year as fold two's
validation year, I also added `--freeze-first-fold-rule`: the fold-one
validation choice is then held unchanged across both test years. At 5 bp per
side the split-proxy short-only run scored 1.98 combined Sharpe on the $10M
ADV screen and 1.65 on the $50M screen, but the $50M annual test Sharpes were
1.40 and 1.88. One stale session yielded 1.08 at $10M and 1.55 at $50M, with
the latter's annual Sharpes at 1.36 and 1.75; 25 bp per side under that $50M
lagged screen reduced it to 0.30. The intervals are wide, drawdowns are large,
and the test uses current membership, Yahoo adjusted daily OHLCV, and an
incomplete retrospective split proxy, so these runs do not demonstrate a
stable 1.5+ result. The frozen-rule output JSON, daily return series, and
position audits are stored under `results/daytrade_sp500_nasdaq_listed_5y/`
with `frozen_fold1` in their filenames.

The factor walk-forward runner can now gate test evaluation with
`--min-validation-sharpe` and `--min-validation-bootstrap-lower`. For example,
requiring validation Sharpe at least 1.5 and a nonnegative five-session
bootstrap lower bound writes a `rejected_before_test` result when the selected
rule misses either threshold, leaving the later test return series unevaluated.
`--max-validation-adjusted-p 0.05` also rejects a rule unless a joint
five-session block bootstrap of the full candidate grid's maximum Sharpe is
significant at 5%; candidate date blocks are shared and each stream is centered
under the zero-mean null before resampling.

The side and latency controls are available on the walk-forward command, for
example:

```bash
stockfish-daytrade-factor-walkforward \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --reverse-split-actions results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_reverse_splits_2021_2026.csv \
  --min-price 10 --max-price 10000 --min-dollar-adv 50000000 \
  --fee-bps 5 --borrow-apr 0.05 --gross-exposure 0.75 \
  --side short_only --latency-sessions 1 \
  --output results/daytrade_sp500_nasdaq_listed_5y/side_short_only.json
```

Add `--weighting inverse_vol20` to allocate less weight to names with high
trailing 20-session open-to-close volatility. The default remains equal
weighting.

The Stockfish RL daily manager now supports a learned short-only basket as well as
long-only selection. Short PnL reverses the next-session open-to-close return,
charges entry and cover costs, and applies a daily share of the configured
annual borrow rate. Price and trailing-dollar-ADV filters are applied before a
name can be selected. The chronological split can be set explicitly; a 40/20/40
split uses the first two years for training, the next year for checkpoint
selection, and the final two years as test data:

```bash
stockfish-intraday-manager \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --output results/daytrade_sp500_nasdaq_common_5y_rl_short_seed70 \
  --side short --borrow-apr 0.05 --fee-bps 5 \
  --min-price 5 --max-price 10000 --min-dollar-adv 10000000 \
  --adv-sessions 20 --train-fraction 0.4 --validation-fraction 0.2 \
  --top-k 4 --exposure 0.75 --epochs 30 --actors 1 \
  --steps-per-epoch 128 --batches-per-epoch 8 --batch-size 1 \
  --max-seq-len 32 --episode-bars 252 --replay-max-trajectories 3 \
  --disable-identity-embeddings --seed 70
```

This remains a daily-bar simulation with current historical membership and no
point-in-time locate availability or quote-level impact model. Evaluation
includes the frozen checkpoint's per-session returns, bootstrap interval,
rolling Sharpe, turnover, and liquidity-screen configuration.
With `--validation-only`, every saved checkpoint's daily validation returns
are retained and a joint five-session block bootstrap adjusts for the
checkpoint search. The validation gate requires Sharpe at least 1.5, a
nonnegative selected-checkpoint bootstrap lower bound, and adjusted p-value at
most 0.05 before a separate run may open test data. That in-run correction
covers checkpoint search within one seed. For a frozen configuration
trained with several random seeds, combine every checkpoint stream from every
seed before any final test replay:

```bash
stockfish-rl-batch-validation \
  --output results/rl_batch_evidence \
  results/rl_seed7 results/rl_seed19 results/rl_seed31
```

The batch gate applies a single five-session max-Sharpe bootstrap across all
supplied seed/checkpoint streams and keeps the test block closed. It corrects
for those seeds and checkpoints only; it does not correct for prior feature,
hyperparameter, universe, or strategy-family searches. Fix those choices
before treating the seed/checkpoint correction as a prospective gate. The tool
requires identical saved run configurations apart from the random seed and
output directory, and all runs must cover the same validation dates. The
current RL and same-slot screens are then compared with
`stockfish-strategy-family-validation`, which applies Bonferroni across those
two families. This still does not correct the many earlier project searches.

```bash
stockfish-strategy-family-validation \
  --slot-report results/alpaca_sip_full_universe_slot_validation.json \
  --rl-report results/rl_batch_evidence/rl_batch_validation.json \
  --output results/strategy_family_validation.json
```

It requires the two reports to use the same validation dates and both to keep
their test blocks closed.
Daily simulations stop at the equity floor and mark an account as ruined so a
Sharpe ratio cannot continue accumulating hypothetical returns after a total
loss.
No short-side checkpoint in this research is cleared for real-money use: the
corrected seed-73 replay reached total loss, while seed 75's 3.53 test Sharpe
and 87x simulated growth came from a test block reused throughout strategy
development.
The current seed-by-seed outcome and saved run artifacts are documented in the
[Stockfish RL short-side results](results/daytrade_sp500_nasdaq_listed_5y/rl_short_seed_results.md).
The evidence gate, relevant trading research, and prospective-validation
protocol are in the
[research validation protocol](results/daytrade_sp500_nasdaq_listed_5y/research_validation_protocol.md).

### Daily factor execution stress

The saved five-year factor choices were replayed with 0/1/2/4 extra stale
signal sessions, 5/10/25/50 bp per-side costs, 5% and 500% annual short-borrow
rates, and compounded position-size participation checks. At 5 bp and 5%
borrow, the fixed choices scored 3.61 with no extra delay and 3.41/3.42/3.80
with 1/2/4 stale sessions. At 25 bp, applying those same 5 bp-selected rules
scored 1.72 with a block-bootstrap interval of [0.23, 3.29]; at 50 bp Sharpe
was -0.67. A separate 25 bp validation-selected result in the preceding
section uses different fold choices, so it is not the same frozen-rule stress.

Removing all names with reverse-split histories and selecting rules again on
that reduced roster produced 0.41 Sharpe at 5 bp, with interval [-1.11, 1.93].
This is a retrospective sensitivity, not a point-in-time tradable universe.
The source prices are auto-adjusted, so the historical $5 floor may differ from
an as-traded price screen before later splits. At $100,000 starting capital,
the 95th-percentile order was 0.066% of trailing
20-session dollar ADV; at $5 million it rose to 3.32%, with a 16.30% maximum.
The participation values are capacity diagnostics and do not feed back into
returns through an impact model. Full scenario tables and assumptions are in
the [daily factor execution stress report](results/daytrade_sp500_nasdaq_listed_5y/factor_execution_stress_report.md).

Whole-share sizing was then applied to the saved positions at starting capital
from $1,000 through $999,000. With the strategy frozen, the $1,000 account
scored 1.38 Sharpe because only 33.8% of intended orders reached one share.
The $5,000 and $10,000 point Sharpes were 2.65 and 3.02, but their five-session
bootstrap intervals extended below 1.5. This is a share-granularity check on
the same reused test history; it does not remove the universe, corporate-action,
borrow, or quote-execution limitations. The full table and reproducible command
are in the [whole-share sizing stress report](results/daytrade_sp500_nasdaq_listed_5y/small_account_whole_share_stress_report.md).

Applying the saved reverse-split ratios to historical adjusted prices and
dollar volume as a partial as-traded proxy, while keeping the original fold
choices fixed, lowered the 5 bp Sharpe to 0.70; one, two, and four stale
sessions scored 0.91, 0.45, and 0.72. The action snapshot lacks forward splits
and dividend adjustment factors, so this is a sensitivity run rather than a
complete historical price reconstruction. Reselecting the 240-rule validation
grid under the same proxy produced 1.13 Sharpe at zero extra delay, with a
95% bootstrap interval of [-0.22, 2.49]; one, two, and four stale sessions
scored -0.06, -2.02, and -0.26. The unchanged-price control reselected the
same rules and validation scores as the saved baseline.

Selecting the 240-rule grid at 25 bp per side under the proxy also failed:
fold validation Sharpes were -0.71 and 0.40, and held-out Sharpe was -0.73 at
25 bp with no extra delay.

Additional validation-reselected screens under that split proxy used a $10
or $20 historical minimum price and $10M/$50M/$100M minimum 20-session ADV.
The strongest was $10/$50M at 0.61 test Sharpe and fell to -0.43 with one
extra stale session; the $10/$10M and $20/$100M screens scored 0.07 and -0.60.
All three were negative at 25 bp. The screen definitions, chosen rules, and
full fee/latency outputs are in the
[`split-aware liquidity stress report`](results/daytrade_sp500_nasdaq_listed_5y/split_aware_liquidity_stress_report.md).

A five-year daily Stockfish RL run on the same 518-stock S&P 500 plus Nasdaq 100 panel
used a persistence prior and a replay cap. Validation-only sweeps selected
four names and a 0.025 prior, but the 251-session test scored -1.32 Sharpe and
-16.95% return at 5 bp. Its bootstrap interval was [-3.51, 0.75], none of 189
rolling windows reached 1.5, and it held the same four-name basket throughout
the test. Applying the same template to two other training seeds gave -1.57
and -0.58 Sharpe; none of the three seeds reached 1.5. Full protocol, seed
summary, and artifacts are in
[`results/daytrade_sp500_nasdaq100_5y_rl_seed59_report.md`](results/daytrade_sp500_nasdaq100_5y_rl_seed59_report.md).

The Stockfish RL manager also trained on the full current NASDAQ-listed plus S&P 500
panel (5,910 assets after preparation). With replay batch size 1 and sequence
length 32, it completed under the GPU queue's 25% VRAM cap. Validation selected
an epoch with 1.60 Sharpe, but test Sharpe was -1.65 with -31.0% return and
-42.1% max drawdown; the same eight names were selected on every test session.
Two additional seeds scored -2.48 and -2.67 test Sharpe, so none of the three
full-universe Stockfish RL seeds reproduced their validation performance. The seed-59
95% five-session bootstrap interval was [-4.04, 0.60]. These runs do not meet
the target; their current-roster daily data and test year also overlap prior
research. Full details and the compact three-seed table are in the
[`full NASDAQ-listed Stockfish RL report`](results/daytrade_sp500_nasdaq_listed_5y_rl_seed59_seq32_report.md).
Suppressing learned security identities in a matched seed-59 ablation scored
-6.30 test Sharpe, -94.1% return, and chose the same eight names every test
session; removing the ID embedding did not fix the policy's generalization.
A follow-up matched run added a 1.0-scale causal 120-session momentum prior to
the stock logits while keeping identity embeddings disabled. Validation Sharpe
was -0.98 and the one-year test Sharpe was -1.16 (-52.3% return, -63.6% max
drawdown) at 5 bp all-in turnover cost. Its five-session block-bootstrap
interval was [-3.27, 0.91], and only 1 of 189 rolling 63-session windows
reached 1.5 Sharpe. The run remains below target; details and compact
reproducibility artifacts are in the
[`identity-free momentum-prior report`](results/daytrade_sp500_nasdaq_listed_5y_rl_seed59_noid_momentum1_report.md).

A paired short-side RL range-prior screen reached 4.95 and 5.24 validation
Sharpe on the same year, but fell to 0.62 and 0.71 with a $10 price floor and
$50M trailing ADV, and to -0.45 and -0.27 after excluding names with reverse
splits during the five-year sample. A one-session signal delay stayed above
2.1 Sharpe while maximum drawdown grew to about 30%. These point estimates do
not establish robust execution or future returns; the complete frozen-policy
stress table and daily traces are in the
[`range-prior execution stress report`](results/daytrade_sp500_nasdaq_listed_5y/rl_range_prior_execution_stress_20261227.md).

A split-aware retest of that RL range prior at a $5 price floor and $25M
trailing ADV scored -0.32 and 0.03 validation Sharpe with -27.8% and -19.4%
returns. A frozen one-session-lag replay with a 10% OHLC stop and 100 bp
adverse stop slippage reduced worst validation days to -4.2% and -6.3%, but
Sharpe stayed -0.05 and 0.13 with negative returns. Matched stop-aware
retraining scored -0.19 and 0.01 before extra lag and -0.44 and -0.05 with
one-session lag; returns remained negative. The stricter $20/$100M
downside-penalized checkpoints also stayed below 0.11 Sharpe after stop and
latency stress. The full replay table, bootstrap evidence, and weights are in the
[`split-aware range-prior report`](results/daytrade_sp500_nasdaq_listed_5y/rl_rangeprior_price5_adv25_20261228/frozen_stress_report.md).

A reproducible daily meta-selector combines four saved ridge-policy streams
(`raw`, `clip1`, `clip5`, `residual`) using only trailing prior-session
Sharpe. It exactly reproduces the earlier 1 bp test result of 1.91 Sharpe, but
the selected configuration had 0.12 train and 0.02 validation Sharpe. At 5 bp
it scored 1.55 on test with a bootstrap interval crossing zero; one extra daily
session of signal latency dropped test Sharpe to -1.76. Two sessions scored
0.37. The test year is previously inspected, and positive returns are
concentrated in a few sessions. The selector, validation grid, fee repricing,
and exact saved-position latency replay are in the
[`meta-policy stress report`](results/daytrade_sp500_nasdaq_listed_5y_meta_selector_report.md).
When its selector grid was retuned on 5 bp validation data, it chose cash and
test Sharpe was 1.42; with one session of delay it stayed in cash on both
validation and test. The 5 bp result above 1.5 therefore does not come from a
positive validation-selected rule. Excluding 889 reverse-split-history names
kept the fixed rule's test Sharpe at 1.54 but its validation Sharpe was -1.81;
full-grid reselection chose cash and scored 0.74 on test. The surviving point
estimate was concentrated in five sessions and its bootstrap interval crossed
zero, as detailed in the
[`meta-policy stress report`](results/daytrade_sp500_nasdaq_listed_5y_meta_selector_report.md).

The latest Rule 201 follow-up tested short replacement, long-only, long-short,
and an Stockfish RL policy trained at 25 bp per side. Replacement of blocked shorts
scored 0.63 combined Sharpe; long-only scored -2.52 and long-short 0.44. The
cost-aligned Stockfish RL policy scored -3.70 on its 502-session test replay and
-3.82 after the Rule 201 OHLC proxy. A test-only volatility-grid choice
reached 1.51 Sharpe, but the validation-selected 40% target scored 1.34, with
a five-session bootstrap interval of [-0.15, 3.18]. The exploratory grid does
not establish repeatable performance. One stale session reduced the
reallocated factor result to -1.52 Sharpe; two sessions scored 0.52. The Stockfish RL
policy fell to -4.74 after one stale session. Full metrics, artifacts, assumptions,
and limitations are in the [updated split-proxy and Rule 201 report](results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md).

A sequential risk-cap retune selected 10% from the 2024-25 window and scored
1.49 Sharpe on 2025-26, with -8.4% drawdown. Whole-share results ranged from
0.09 Sharpe at $1,000 to 1.44 at $999,000; this does not meet the 1.5 target.
Increasing assumed annual borrow from 5% to 100% reduced the fixed-rule test
Sharpe from 1.40 to 0.98; reselecting the factor under 100% borrow also scored
0.98 combined, with fold Sharpes 0.61 and 1.48.
At 50 bp per-side fees, the frozen-rule Sharpe was 0.85; at 100 bp it was
-0.24. A causal SPY-volatility gate did not improve validation Sharpe.
The workspace has no CRSP/WRDS or multi-year consolidated quote files, so the
current results still use a current-roster daily OHLC panel and assumed costs.
I added `stockfish-nyse-taq-normalize` and `stockfish-nbbo-replay` for NYSE TAQ
input and order-time quote scoring. The replay fails closed on missing, stale,
invalid, or too-small quote snapshots and suppresses Sharpe when order coverage
is incomplete. It defaults to a two-second quote-age limit; pass
`--allow-persistent-nbbo` to carry valid quote state through a complete TAQ
stream until it changes or is canceled. A one-day public NYSE sample has now
been checked against all three symbols selected that day at 0, 1, and 2 seconds
of delay, but this does not pass the multi-year quote-level gate.
Short positions also require a known, inactive Rule 201 state at the entry
quote; active or missing restriction data makes the short unscored. The public
sample header omits this field, so its short-side portfolio rows are execution
plumbing checks rather than scoreable returns.
The input schema, assumptions, limitations, and reproduction commands are in
the [NBBO replay gate report](results/daytrade_sp500_nasdaq_listed_5y/split_proxy_adv_correction.md#normalized-nbbo-replay-gate).

For a no-subscription historical quote audit, Alpaca's Basic plan allows SIP
history with a 15-minute delay. Set `APCA_API_KEY_ID` and
`APCA_API_SECRET_KEY` from a free Alpaca account, then fetch two-second windows
around the saved order times and pass them through the same fail-closed replay:

```bash
. ~/.config/stockfish-homonym/alpaca.env

stockfish-alpaca-market-calendar \
  --start 2024-12-24 --end 2026-12-24 \
  --output data/alpaca_market_calendar_2024-12-24_2026-12-24.json

stockfish-alpaca-sip-nbbo \
  --positions results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_positions.csv \
  --market-calendar data/alpaca_market_calendar_2024-12-24_2026-12-24.json \
  --symbols-per-request 200 --max-quote-age-seconds 2 \
  --output /tmp/range_reversal_alpaca_sip_quotes.csv
stockfish-nbbo-replay \
  --positions results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_positions.csv \
  --quotes /tmp/range_reversal_alpaca_sip_quotes.csv \
  --market-calendar data/alpaca_market_calendar_2024-12-24_2026-12-24.json \
  --starting-capital 250000 --max-gross-entry-notional-usd 100000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --max-quote-age-seconds 2 \
  --output /tmp/range_reversal_alpaca_sip_replay.json
```

The collector rate-limits itself below 200 requests per minute, records quote
coverage and input hashes, and preserves the source condition codes. Alpaca's
historical quotes omit LULD and Rule 201 status, so this feed always produces
`luld_status_unknown`; the replay emits no Sharpe. If LULD status is supplied
separately, short positions still fail closed when Rule 201 status is unknown.
This supplies observed NBBO spread and size samples without a paid feed; it is
not an execution-readiness pass.

Fetch the calendar first with `stockfish-alpaca-market-calendar`; the collector
and replay use it to move exits to five seconds before early closes. Alpaca
share-class symbols are translated between the project's `BRK-B` form and
Alpaca's `BRK.B` form. The latest [502-session Alpaca quote audit](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_quote_execution_audit_20261230.md)
found recent two-second quotes for 75.45% of target windows, median round-trip
spread estimates of 20.04 bp for longs and 95.24 bp for shorts, and top-of-book
size shortfalls on 4,430 of 12,215 measurable position rows. Because LULD and
Rule 201 state are missing, it emits no Sharpe; the current short-heavy
candidate does not pass the quote and size diagnostics at a $100,000 daily cap.
The [machine-readable aggregate](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_quote_execution_audit_20261230.json)
contains status counts and input hashes; raw quotes stay in ignored local data.

Alpaca's historical bars API also exposes consolidated SIP bars after the
15-minute delay on the free Basic plan. The new `alpaca_sip` provider in
`stockfish-intraday-fetch` accepts minute or hourly bars, split-adjusts OHLCV,
handles pagination and rate limits, and writes the same long-form format as
the existing Yahoo and Massive providers. Pass a bounded symbol file for a
multi-year minute download; the full 3,757-name roster would produce a very
large dataset. For example, a 5-year, 1-minute fetch is:

```bash
. ~/.config/stockfish-homonym/alpaca.env
stockfish-intraday-fetch \
  --provider alpaca_sip \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/alpaca_minute_pilot_symbols_20261231.txt \
  --interval 1m --start 2021-12-27 --end 2026-12-31 \
  --output data/alpaca_sip_1m_2021-12-27_2026-12-30.csv.gz
```

The endpoint is authenticated with the same `APCA_API_KEY_ID` and
`APCA_API_SECRET_KEY` variables used by the quote collector. It enforces the
15-minute historical end-time delay and stays below the Basic plan's 200
requests-per-minute limit. SIP bars provide consolidated trade aggregates,
not historical NBBO or confirmed fills, so an OHLCV backtest still needs
separate quote and order-size evidence. See Alpaca's [historical data plan
limits](https://docs.alpaca.markets/us/docs/about-market-data-api) and
[historical stock data reference](https://docs.alpaca.markets/us/docs/historical-stock-data-1).
The checked-in 14-stock pilot roster is a small data and strategy-development
slice; it does not establish coverage or performance for every NASDAQ or S&P
500 name. For broader coverage, the chunked collector writes a large universe
without holding all bars in memory and can resume after an interrupted run:

```bash
stockfish-intraday-fetch-universe \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/alpaca_sp500_nasdaq_common_symbols_current_20261231.txt \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --start 2021-12-27 --end '2026-12-30 16:00' --interval 15m \
  --chunk-symbols 50 --request-interval-seconds 0.32 \
  --output data/alpaca_sip_15m_sp500_nasdaq_common_current_2021-12-27_2026-12-30.csv.gz
```

The current S&P 500 and Nasdaq common-stock roster is not point-in-time
membership, so backtests on it retain survivorship and ticker-history bias.
The collector applies the official session calendar to every chunk and writes
a progress manifest; use the same arguments plus `--resume` to continue a
partial fetch. Its compressed CSV consists of concatenated gzip members and
can be loaded by the normal intraday data loader.

Minute bars must be cut against the exchange calendar before resampling:
early-close sessions otherwise include post-close bars under a fixed 16:00
clock filter. Fetch the calendar and build 15-minute bars with:

```bash
stockfish-alpaca-market-calendar \
  --start 2021-12-27 --end 2026-12-30 \
  --output data/alpaca_market_calendar_2021-12-27_2026-12-30.json
stockfish-intraday-resample \
  --bars data/alpaca_sip_1m_pilot_2021-12-27_2026-12-30.csv.gz \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --interval-minutes 15 \
  --output data/alpaca_sip_15m_pilot_2021-12-27_2026-12-30.csv.gz
```

The resampler excludes timestamps at or after each day's official close and
records both input and calendar hashes in the output manifest. This leaves
the last full 15-minute bar ending at the session close, including on early
closes.

The [calendar-corrected five-seed RL screen](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/rl_longonly_fee10_lag1_mem40/screen_results_20261231.md)
failed validation: 0/5 seeds were profitable, mean Sharpe was -4.615, and
the five-day block-bootstrap Sharpe intervals were below zero. The protocol
used a 15-minute extra signal delay, 10 bp per-side costs, long-only 0.75x
exposure, and did not evaluate the later test block. No strategy orders were
sent. The follow-up no-identity five-seed screen also failed: mean Sharpe
-15.22, mean return -96.16%, and mean annualized turnover 3,318.5×; no seed
selected a zero-name policy action. See the [screen report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/rl_longonly_fee10_lag1_noid/screen_results_20261231.md).
Its lower-initial-gate five-seed follow-up also failed, with mean Sharpe
-14.97, mean return -88.09%, and mean annualized turnover 2,210×; none of the
seeds selected a zero-name policy action on recorded decisions. All five
five-session block-bootstrap Sharpe intervals were below zero. See the
[lower-gate report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/rl_longonly_fee10_lag1_noid_gate0/report.md).
The corrected-mask persistence-prior follow-up completed five predeclared
seeds on 2025 validation: mean Sharpe -22.59, mean return -95.58%, and mean
annual turnover 3,407x. All five five-session bootstrap intervals were below
zero; the [full report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/rl_longonly_fee10_lag1_noid_gate0_persist1/report.md)
records each seed. The later test block was not evaluated for this RL screen.

The 78-bar cross-sectional momentum baseline on that 15-symbol pilot also
failed validation: -68.84% return, -5.74 Sharpe, -68.84% maximum drawdown, and
1,089.5 annualized turnover. Its five-session block-bootstrap 95% Sharpe
interval was [-8.48, -3.65]; see the saved
[baseline report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/momentum_top4_fee10_validation_20261231/REPORT.md).
With costs set to zero as a diagnostic, the same signal still returned
-7.33% with -0.29 Sharpe, so the signal itself was weak in addition to its
high turnover costs; its five-session block-bootstrap Sharpe interval was
[-1.89, 1.23]. The fee-free result is not realistic; this validation-only
diagnostic did not access the test block.

The [session-level factor stress](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/session_level_factor_stress_report.md)
selected range reversal on validation, but its session-open test Sharpe was
-1.18 at 5 bp per side and -2.39 at 10 bp with one stale-bar delay. Every
tested cost from 5 to 50 bp and delay from zero to four extra bars lost money.
This pilot test year is not an independent holdout.

The [SPY first-half-hour hypothesis report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/literature_spy_first_halfhour_final_halfhour_report.md)
tests the published [market intraday momentum hypothesis](https://doi.org/10.1016/j.jfineco.2018.05.009)
on current 2021–2026 bars. At one bp per side, the long-or-cash version scored
-1.87 test Sharpe and the directional 1x-gross version scored -3.63; costs and
one-bar execution delay worsened both. The older-sample result did not
replicate in this current pilot, so neither version is eligible for paper
strategy orders.

Aggregating the pilot's 15-minute SIP bars into official-session OHLCV bars
also failed a frozen daily-factor screen. The best of 240 rules already had
-0.26 validation Sharpe; the frozen 2025–2026 long-only test returned -31.65%
with -1.31 Sharpe, -32.09% maximum drawdown, and 289x annual turnover at 5 bp
per side. Its five-session bootstrap Sharpe interval was [-2.71, 0.22]. This
is a 14-name pilot rejection, not a broad-universe result. A joint block
bootstrap across the 240 validation candidates gave an adjusted p-value of
0.962 (95th-percentile null maximum Sharpe 2.69), so the candidate failed the
new validation gate and the later test block was closed in the gated run. The
position audit also shows a pre-cost test return of -8.69% and Sharpe -0.26;
fees worsened rather than created the loss. The
[report and reproduction commands](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/daily_factor_sip_pilot_5bp_longonly_frozen_report.md)
record both the earlier exploratory test and the gated validation screen.

A separate [same-time-of-day momentum hypothesis](https://doi.org/10.1111/j.1540-6261.2010.01573.x)
also failed the pilot validation gate. The best of 208 rules scored -1.84
Sharpe, -12.07% return, and a five-session bootstrap interval of [-3.53,
-0.25]; the search-adjusted p-value was 1.00. Its 2025–2026 test block was
not replayed. Under fixed-rule validation stress, even 0 bp costs scored only
0.92 Sharpe; 1 bp reduced it to 0.37, and a 15-minute delay at zero fees
reduced it to 0.14. See the [pilot report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/intraday_slot_momentum_sip_pilot_report.md).

Re-selecting that same 208-rule grid at 1 bp per side found a 15:30 ET
20-session reversal, top eight names, and a 15-minute entry delay. Its
validation Sharpe was 1.17 and its five-session bootstrap interval was
[-0.82, 3.31]; the selection-adjusted p-value was 0.997. At zero fees the
same rule scored 2.44, but at 5 bp it fell to -3.90 Sharpe. The validation-only
run kept the later block closed and failed the evidence gate. This is a
diagnostic re-selection on the 14-name pilot, not a broad-universe result; see
the [1 bp report](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/intraday_slot_momentum_1bp_validation_only_report.md).

A follow-up pilot screen selected on the same 14-name universe at 10 bp per
side also failed before the test block. The selected rule scored -4.41
validation Sharpe at zero delay; with a 15-minute delay at the same cost,
Sharpe was -9.65 and the five-session bootstrap interval was [-11.69, -7.56].
The selection-adjusted p-value was 1.00. The machine-readable report and its
208-rule validation grid are saved in the
[10 bp/15-minute pilot results](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/intraday_slot_momentum_10bp_15m_validation_only_20261231.json).

A full-universe continuation screen is queued on the five-year Alpaca SIP
15-minute dataset at 10 bp per side. Its selection grid includes a 15-minute
entry lag, and the final validation gate also requires a nonnegative
five-session Sharpe interval at 10 bp per side with that 15-minute lag. The
later test block stays closed in this run; the report will be saved at
[`alpaca_sip_full_universe_slot_10bp_validation_only_20261231.json`](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_full_universe_slot_10bp_validation_only_20261231.json).

The [2026-12-30 Alpaca paper routing smoke check](results/daytrade_sp500_nasdaq_listed_5y/alpaca_paper_execution_smoke_20261230.md)
filled one AAPL share in and out, realized -$0.02, and left no position or
open order. This validates paper order plumbing only; no strategy orders were
sent because the frozen candidate failed its out-of-sample and quote gates.
The hard paper-risk guard is in
[`paper_risk.py`](stockfish_homonym/train/paper_risk.py): it counts existing
gross positions, open entry orders, and proposed long plus short entries
together, ignores Alpaca's reported buying power, and rejects plans above the
lower of current equity or the $100,000 daily cap. The quote and whole-share
replay paths enforce the same 1x equity ceiling. The paper executor below
calls this guard, and no strategy orders have been sent because the candidate
gates failed.

`stockfish-paper-execute` now provides a paper-only, long-only order path. It
checks that each planned symbol is an active, tradable U.S. equity, then reads
account equity, every current position, and open orders from Alpaca's fixed
paper endpoint; it ignores reported buying power, rejects shorts and
unbounded market orders, and checks whole-share limit-buy notional against the
same 1x/$100,000 ceiling. It also counts today's filled buys and all remaining
open buys against a cumulative daily entry budget capped at the lower of
current equity or $100,000, including buys whose positions have since been
closed. Daily fill activity is reconciled to Alpaca order records so fills
from prior-day working orders are still counted, and any non-equity fill
blocks entry. Use `stockfish-paper-execute --account-check` for a read-only
account and risk-budget check. A JSON plan has the form
`{"orders":[{"symbol":"AAPL","qty":1,"limit_price":100.00}]}`. Running
without `--submit` performs a checked dry run; `--submit` submits exactly one
limit buy per fresh account snapshot and never retries an ambiguous request.
Entry and close checks share an advisory lock at
`$XDG_CONFIG_HOME/stockfish-homonym/paper-executor.lock` (or the equivalent
under `~/.config`), so concurrent invocations on this host re-read the account
after the prior invocation finishes. Orders submitted outside this executor can
still race its snapshot; keep this executor as the only order path on the paper
account when relying on its 1x limit.
For exits, `--close-plan close.json` uses the same order shape and can submit
one limit sell only when the account holds enough available long shares; it
rejects an overlapping order for that symbol and cannot open a short. Close
orders reduce exposure and do not consume the entry budget. A limit sell may
remain unfilled, so the close path does not claim an exit until Alpaca reports
a fill. Neither order path generates RL decisions or approves a strategy; the
current candidate gates still fail, so no strategy orders have been sent.
Alpaca documents the distinct paper host and credentials in its
[authentication guide](https://docs.alpaca.markets/us/v1.1/reference/authentication-2),
and its [order guide](https://docs.alpaca.markets/us/docs/orders-at-alpaca)
specifies limit-price decimal precision and order behavior; its
[positions API](https://docs.alpaca.markets/us/reference/getallopenpositions)
supplies total and available share quantities used to cap close orders, and its
[account-activity API](https://docs.alpaca.markets/us/docs/account-activities)
provides the fill records used for the cumulative daily budget, and the
[asset API](https://docs.alpaca.markets/us/reference/get-v2-assets-symbol_or_asset_id)
provides each symbol's active/tradable equity status.

The updated validation-only RL retry completed all five predeclared seeds
with Sharpe ratios from -0.97 to -1.96 and returns from -16% to -28%; the
frozen screen failed and its checkpoint trees were removed after retaining
metrics. The [screen report](results/daytrade_sp500_nasdaq_listed_5y/rl_longonly_fee10_validation_20261230/screen_results_20261231.md)
and [reproduction protocol](results/daytrade_sp500_nasdaq_listed_5y/rl_longonly_fee10_validation_20261230/protocol.md)
record the results. A separate long-only factor run with 10 bp per-side costs
and one-session signal delay returned -34.4% with -0.35 Sharpe across its two
test folds; see the saved
[`factor_longonly_fee10_lag1.json`](results/daytrade_sp500_nasdaq_listed_5y/rl_longonly_fee10_validation_20261230/factor_longonly_fee10_lag1.json).
Neither candidate is approved for strategy paper orders.

The [2026-12-31 prospective signal audit](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_prospective_signal_audit_20261231.md)
found that JEM's 1-for-20 reverse split effective 2026-12-29 was missing from
the dated split file; the event is now recorded and the separate adjusted
history refreshed through Dec 30. JEM and USAR were not shortable or easy to
borrow in the current Alpaca metadata snapshot, and no strategy orders were
sent. The [refreshed five-year replay](results/daytrade_sp500_nasdaq_listed_5y/factor_refresh_through_20261230_report.md)
scored 1.52 Sharpe at 5 bp per side, but its five-session bootstrap interval
was [0.20, 3.08], 25 bp costs reduced Sharpe to 0.56, and 50 bp costs lost
money. This remains a development backtest with no quote-complete historical
fills or borrow evidence. Nasdaq's
[corporate-action notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2026-988)
documents the event.

NYSE also publishes free daily SSR trigger and LULD pause files in its [SSR
archive](https://ftp.nyse.com/NYSEGroupSSRCircuitBreakers/) and [LULD
archive](https://ftp.nyse.com/NYSEGroupLULDCircuitBreakers/). They contain SSR
trigger/deactivation dates and times plus LULD halt/resume intervals, but not
every NBBO LULD executability update; they cannot establish that a quote
outside a recorded pause was executable.

A December 28 paired retraining changed the range-prior scale, downside penalty,
liquidity floor, and stop model. Validation Sharpe rose to 1.31 and 1.36, but a
one-session signal delay reduced it to 0.39 and 0.44; the frozen checkpoints
then scored -0.21 Sharpe and about -22.7% return on the later 502-session
replay, with maximum drawdown near -45%. The point-estimate improvement did not
survive the later market regime. This uses five-year daily Yahoo bars and an
OHLC stop proxy, not quote-level intraday execution; the full metrics, bootstrap
evidence, selected weights, and hashes are in the
[`range-prior stop and downside screen`](results/daytrade_sp500_nasdaq_listed_5y/rl_rangeprior025_stop10_downside10_20261228/report.md).
The same checkpoints also failed a causal SPY 50-session trend gate on
validation (Sharpe -2.06 and -1.83, with 222 of 251 sessions in cash); its
fixed weights and return/action tapes are preserved in that report's
[`trend-gate screen`](results/daytrade_sp500_nasdaq_listed_5y/rl_rangeprior025_stop10_downside10_20261228/spy50_gate_screen/).

Run the validation-only meta-policy sweep with:

```bash
stockfish-daytrade-meta-selector \
  --candidates-json results/daytrade_sp500_nasdaq_listed_5y/meta_policy_candidates.json \
  --output results/daytrade_sp500_nasdaq_listed_5y/meta_selector_reproduction.json \
  --windows=20,42,63,126 --thresholds=-0.5,0,0.5,1,1.5
```

Add `--evaluate-test` after validation selection to score the chosen setting on
the final test block. Add `--bars`, `--fee-bps`, and `--lag-sessions` to reprice
saved candidate positions and test execution delay.

Reproduce the saved-rule cost, latency, borrow, and participation grid with:

```bash
stockfish-daytrade-factor-execution-stress \
  --bars data/intraday_sp500_nasdaq_listed_daytrade_5y.csv \
  --baseline results/daytrade_sp500_nasdaq_listed_5y/factor_common_stock_max10k_5bp.json \
  --symbols-file results/daytrade_sp500_nasdaq_listed_5y/nasdaq_common_stocks_20261224.txt \
  --output results/daytrade_sp500_nasdaq_listed_5y/factor_execution_stress.json
```

For the full current Nasdaq-listed roster plus S&P 500, fetch with `--universe nasdaq_listed`. The roster comes from Nasdaq Trader's current symbol directory and remains a current-roster historical backtest; it does not supply historical constituents or delisted securities.

To queue jobs with utilization-aware GPU sharing, create a JSON file:

```json
{
  "jobs": [
    {"id": "daytrade-seed-7", "command": ["python", "-m", "stockfish_homonym.train.intraday_manager", "--bars", "data/intraday_sp500_daytrade_5y.csv", "--output", "results/daytrade_seed7", "--episode-bars", "252", "--fee-bps", "1", "--seed", "7"], "min_free_memory_gib": 6},
    {"id": "daytrade-seed-19", "command": ["python", "-m", "stockfish_homonym.train.intraday_manager", "--bars", "data/intraday_sp500_daytrade_5y.csv", "--output", "results/daytrade_seed19", "--episode-bars", "252", "--fee-bps", "1", "--seed", "19"], "min_free_memory_gib": 6},
    {"id": "daytrade-seed-31", "command": ["python", "-m", "stockfish_homonym.train.intraday_manager", "--bars", "data/intraday_sp500_daytrade_5y.csv", "--output", "results/daytrade_seed31", "--episode-bars", "252", "--fee-bps", "1", "--seed", "31"], "min_free_memory_gib": 6},
    {"id": "daytrade-seed-43", "command": ["python", "-m", "stockfish_homonym.train.intraday_manager", "--bars", "data/intraday_sp500_daytrade_5y.csv", "--output", "results/daytrade_seed43", "--episode-bars", "252", "--fee-bps", "1", "--seed", "43"], "min_free_memory_gib": 6},
    {"id": "daytrade-seed-59", "command": ["python", "-m", "stockfish_homonym.train.intraday_manager", "--bars", "data/intraday_sp500_daytrade_5y.csv", "--output", "results/daytrade_seed59", "--episode-bars", "252", "--fee-bps", "1", "--seed", "59"], "min_free_memory_gib": 6}
  ]
}
```

Then run:

```bash
stockfish-gpu-queue jobs.json --poll-seconds 1 --memory-fraction 0.25 \
  --max-gpu-utilization-pct 80 --resume-gpu-utilization-pct 50 \
  --max-managed-jobs 2
```

The queue admits at most two managed jobs by default, with a file lock that prevents separate same-user queue invocations from starting another managed job on an occupied GPU. The worker inherits the lock descriptor, so it remains reserved if its queue process exits unexpectedly; `--gpu-lock-dir` can point cooperating queues at a shared directory. It pauses a managed job after total GPU utilization stays above 80% for two seconds, then resumes after utilization falls to 50%; the pause grace is configurable with `--utilization-stop-grace-seconds`. The short grace avoids repeatedly stopping a training process on brief utilization bursts while still yielding to sustained peer demand. If another workload leaves less than the job's requested free VRAM, it sends a clean interrupt and stops that job after a grace period. It passes a PyTorch memory budget to GPU-aware training and evaluation entrypoints, which apply it before CUDA allocations; non-PyTorch allocations remain governed by utilization and free-memory checks. When GPU telemetry disappears, the queue pauses running jobs immediately; because pausing does not release VRAM, it interrupts and stops a job if telemetry remains unavailable for 30 seconds. The timeout is configurable with `--telemetry-failure-grace-seconds`.

The live Dec 31 screen observed two GPU-6 jobs pause at 82% after the two-second
grace and resume when utilization fell to 0%; the GPU-7 job continued. The
training processes retained their state through the pause. See the
[pause/resume observation](results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/gpu_queue_pause_resume_20261231.md).

`intraday_manager` exposes `--batch-size` and `--max-seq-len` to bound replay
training memory for wider stock universes. Lower values reduce GPU activation
memory while preserving the loaded universe and market data; the defaults are
2 sequences and 128 timesteps. If the utilization-aware queue stops a run after
an external workload takes VRAM, restart the same command and output directory
with `--resume-from-epoch N`, where `N` is the last saved training-state epoch;
the optimizer and policy state resume from that checkpoint, and training starts
at the next epoch. This option cannot be combined with `--eval-checkpoint`.

After several independently trained seeds use the same panel and date split, aggregate whether they meet the target:

```bash
stockfish-intraday-report results/daytrade_seed7 results/daytrade_seed19 \
  results/daytrade_seed31 results/daytrade_seed43 results/daytrade_seed59 \
  --target-sharpe 1.5 --output results/daytrade_seed_summary.json
```

The summary checks that runs used the same data hash and test window and reports the fraction of training seeds whose held-out daily Sharpe reached 1.5. Those repeated seeds measure training variability on one held-out market interval; the rolling Sharpe and bootstrap summary expose within-interval variation and uncertainty.

## Reported metrics

Total return, CAGR, annualized daily-return volatility, annualized Sharpe ratio, maximum drawdown, annualized turnover, and observation count are reported for both Stockfish RL policies, fixed-share equal-weight buy-and-hold, daily-rebalanced equal-weight, SPY buy-and-hold, an SPY 200-day trend filter, and cash. Exposure and per-stock allocation distributions are included for the 8D policy. The original 7D environment and recorded results remain as a development baseline; its old checkpoint weights were removed with the historical checkpoint cleanup. The shared test dates were already examined in the 7D experiment, so this controlled comparison is not a fresh independent test. Cash earns zero. Metrics are descriptive backtest results, not evidence of expected future returns.

The December 2026 experiment reports, configurations, metrics, daily actions, and plots are written to separate folders under `results/` and `artifacts/`.

## Scope and limitations

This is research code, not an investment recommendation or a live trading bot. Historical US equities contain survivorship and data-vendor biases; the fixed ticker list was selected in advance, does not model delisted stocks, and does not include taxes, dividends as cash flows, market impact, bid/ask spread variation, or order execution. Adjusted closes account for splits and dividends in the price series, but the simple return and cost model is not a full brokerage simulator. Results depend on the selected interval, tickers, random seed, training budget, and assumptions. Compare the learned policy with passive references and inspect the full equity curve before drawing conclusions.

Market data is downloaded from [Yahoo Finance](https://finance.yahoo.com/).
