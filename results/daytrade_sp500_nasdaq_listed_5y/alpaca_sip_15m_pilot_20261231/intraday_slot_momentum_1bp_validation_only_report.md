# Same-time-of-day pilot re-selection at 1 bp

This exploratory re-selection applies the same 208-rule same-time-of-day
momentum/reversal grid to the 14-stock five-year Alpaca SIP pilot, with 1 bp
per-side fees as the selection assumption. It uses the same chronological
251-session validation period as the original 5 bp run. The current roster is
applied historically, and the 2024-12-26 through 2026-12-30 block was not
replayed. This cost scenario was inspected after the 5 bp pilot, so it is
diagnostic rather than a fresh holdout.

The best validation rule was a 20-session reversal in the 15:30 ET slot, top
eight names, with a 15-minute entry delay. It returned 2.88% with annualized
Sharpe 1.17, a maximum drawdown of 1.60%, and annual turnover of 310.5x. Its
maximum entry gross was 74.5% of equity, within the configured 1x ceiling.
The five-session moving-block bootstrap Sharpe interval was [-0.82, 3.31],
with bootstrap probability 0.392 of Sharpe at least 1.5. The iid PSR estimate
does not account for the search and is not used as the acceptance gate.

The joint five-session block bootstrap across all 208 candidates gave an
adjusted p-value of 0.9965; the 95th-percentile zero-mean null maximum Sharpe
was 3.41. The candidate therefore failed all three gates: validation Sharpe
at least 1.5, a nonnegative bootstrap lower bound, and adjusted p-value at
most 0.05. The 2024-2026 block remained closed.

For this selected rule, zero modeled fees produced Sharpe 2.44, but 1 bp per
side reduced it to 1.17. At 5 bp per side it fell to -3.90, with a -9.30%
terminal return. The apparent zero-fee result is not an executable result;
the bar data do not include bid/ask fills, and the rule turns over more than
300 times per year.

The screen ran in `--validation-only` mode, which keeps the test block closed
even if a later exploratory setting passes its validation gate. The
machine-readable record and full validation grid are in
[`intraday_slot_momentum_1bp_validation_only_20261231.json`](intraday_slot_momentum_1bp_validation_only_20261231.json)
and `intraday_slot_momentum_1bp_validation_only_20261231_validation_grid.csv`.

```bash
stockfish-intraday-slot-momentum \
  --bars data/alpaca_sip_15m_pilot_2021-12-27_2026-12-30.csv.gz \
  --calendar data/alpaca_market_calendar_2021-12-27_2026-12-30.json \
  --output results/daytrade_sp500_nasdaq_listed_5y/alpaca_sip_15m_pilot_20261231/intraday_slot_momentum_1bp_validation_only_20261231.json \
  --capital 100000 --daily-entry-cap 100000 --exposure 0.75 \
  --min-price 5 --min-dollar-adv 10000000 --adv-sessions 20 \
  --selection-fee-bps 1 --validation-bootstrap-replicates 2000 \
  --bootstrap-replicates 1000 --validation-only
```

This is a pilot-universe validation result, not broad-universe or paper-trading
evidence. The broad SIP data collection is still in progress.
