# Alpaca SIP quote audit — 2026-12-30

## What was replayed

This audit collected historical SIP quotes around the frozen range-reversal
candidate's entry and exit times for 502 sessions from 2024-12-24 through
2026-12-24. It used the [free Alpaca Basic historical feed](https://docs.alpaca.markets/us/docs/market-data-faq),
which allows SIP queries after the 15-minute delay, plus Alpaca's [US trading
calendar](https://docs.alpaca.markets/us/reference/legacycalendar). The
calendar moved exits to 12:59:55 ET on the six early-close sessions instead
of querying after the market had closed.

The replay started with $250,000 and capped combined gross entry notional at
$100,000 per session. Position targets were scaled pro rata before whole-share
rounding. Historical quote response data lacks per-update LULD state and
Rule 201 short-sale restriction state, so the replay deliberately emits no
Sharpe. It still audits quote freshness, spreads, displayed size, and the
notional cap across the full date range.

## Coverage and quote status

| Check | Result |
|---|---:|
| Position rows / sessions | 19,482 / 502 |
| Entry and exit quote windows | 38,964 |
| Windows with a quote no older than 2 seconds | 29,399 (75.45%) |
| Full sessions with every required quote and status known | 0 of 502 |
| Sharpe emitted | No |

The replay's first blocking position status was `luld_status_unknown` for
13,431 rows, `stale_quote` for 4,922, `no_quote_before_order_time` for 1,119,
and `nonfirm_quote` for 10. Entry and exit status counts are recorded
separately in the local replay JSON. Every short entry also lacks a known
Rule 201 state in this feed. No missing state was filled in as unrestricted.

## Observed spread and top-size diagnostics

These are valid two-sided quote snapshots no older than two seconds. The
round-trip spread estimate is half the entry spread plus half the exit
spread; it is a quote-cost diagnostic, not a fill or P&L measurement.

| Side | Positions with both snapshots | Median round-trip spread | 90th percentile | 95th percentile |
|---|---:|---:|---:|---:|
| All | 12,212 | 26.93 bp | 112.40 bp | 189.34 bp |
| Long | 9,484 | 20.04 bp | 52.05 bp | 66.63 bp |
| Short | 2,728 | 95.24 bp | 283.82 bp | 379.98 bp |

At the $100,000 cap, both entry and exit displayed size could be compared with
the target whole-share quantity on 12,215 position rows. Displayed top size
covered the target on 7,785 rows and fell short on 4,430. Long rows passed
6,606 of 9,485 checks; short rows passed 1,179 of 2,730. Before 2025-11-03,
Alpaca reported round-lot counts; the adapter retains those counts as a
conservative lower bound in shares, so some earlier size shortfalls may be
overstated. Top-of-book size does not model depth, replenishment, queue
priority, or impact.

The short-side spread samples are far larger than the 5–25 bp per-side flat
cost assumptions in earlier OHLC tests. The observed sample therefore rejects
the current candidate as a practical $100,000 discretionary slate without
additional spread and size gating. This is still a diagnostic rejection,
not a quote-complete return test: LULD and Rule 201 fields remain unresolved.

## Cap accounting

The replay's maximum target session entry was $99,999.9999999, with the cap
binding on 501 of 502 sessions. Because missing quote status prevents a
continuous account-return path, sizing used the $250,000 starting equity for
each session; it did not compound an assumed return through unknown fills.
The cap check is valid as a notional ceiling, while the resulting share-size
checks are a static sizing audit rather than a live account simulation.

## Reproduction

The credentials remain in the user's private environment file and are never
written to this repository. Raw quote data and detailed order rows remain in
ignored local `data/` files; only aggregate results and hashes belong in Git.

```bash
. ~/.config/stockfish-homonym/alpaca.env

stockfish-alpaca-market-calendar \
  --start 2024-12-24 --end 2026-12-24 \
  --output data/alpaca_market_calendar_2024-12-24_2026-12-24.json

stockfish-alpaca-sip-nbbo \
  --positions results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_positions.csv \
  --market-calendar data/alpaca_market_calendar_2024-12-24_2026-12-24.json \
  --max-quote-age-seconds 2 --symbols-per-request 200 \
  --output data/alpaca_sip_nbbo_quotes_2024-12-24_2026-12-24.csv

stockfish-nbbo-replay \
  --positions results/daytrade_sp500_nasdaq_listed_5y/range_reversal_proxy_lag_cost_20261228/fee5bp_proxy_on_lag1/test_positions.csv \
  --quotes data/alpaca_sip_nbbo_quotes_2024-12-24_2026-12-24.csv \
  --market-calendar data/alpaca_market_calendar_2024-12-24_2026-12-24.json \
  --starting-capital 250000 --max-gross-entry-notional-usd 100000 \
  --fee-bps-per-side 5 --borrow-apr 0.05 --max-quote-age-seconds 2 \
  --output data/alpaca_sip_nbbo_replay_cap100k_250k.json
```

The downloaded quote SHA-256 was
`5e2f541386c0f53bdb78dd9781edd50d74f24c07c7ec21cce114e4cff76d7fc7`; the
calendar SHA-256 was
`abf297d92c142a560fe9f840bf3d2c6097eeb3ad15b942bae52abf7d828298d4`. The
source position SHA-256 was
`6783db307ce909f295bccb4270a9dddb4747a972d8c88b4ded67b88a1a573d38`.

## What remains unresolved

The Alpaca historical quote endpoint does not carry LULD limit-state or
Rule 201 short-sale restriction state. NYSE's public LULD archive contains
pause intervals and bands, but not every quote-level limit-state update; the
available daily SSR trigger files are not a substitute for per-order broker
locate availability. This run also models NBBO touch prices and a single
displayed level, not confirmed broker fills, hidden liquidity, order impact,
short borrow recalls, or partial-fill sequencing. It is useful evidence about
spread and size sensitivity, but it does not pass the real-money execution
gate.
