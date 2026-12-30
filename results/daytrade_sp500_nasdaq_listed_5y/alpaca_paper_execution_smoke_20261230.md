# Alpaca paper order routing smoke check — 2026-12-30

## Result

The Alpaca paper account accepted and filled a one-share AAPL buy followed by
a one-share close during the regular session. The account was flat before the
check, had no open orders, and was flat with no open orders afterward. The
paper account started at $100,000; cash and equity were $99,999.98 after the
round trip.

| Leg | Submitted limit | Filled quantity | Average fill | Fill time (UTC) |
|---|---:|---:|---:|---|
| Buy | $339.35 | 1 | $339.35 | 2026-12-30 20:41:09.608699 |
| Sell | $339.31 | 1 | $339.33 | 2026-12-30 20:41:11.588696 |

The realized paper P&L was -$0.02, about -0.59 bp on the entry notional.
The $339.35 entry was 0.34% of the account's starting equity, with no
pre-existing positions or orders. The routing preflight used fresh,
regular-session IEX quotes and Alpaca's paper clock. No API keys, account
identifiers, or order identifiers are stored in this report.

## Scope

This verifies paper order submission, fill polling, and immediate position
cleanup. It is not a run of the research strategy and has no bearing on
strategy Sharpe or profitability. The current factor candidate is not cleared
for algorithm orders: its second frozen out-of-sample year had negative
Sharpe, while the latest local OHLC panel ends on 2026-12-24 and the quote
audit does not score returns because LULD and Rule 201 state are unavailable.
No strategy orders were sent.

Alpaca paper fills are simulated and do not model several live execution
effects, including market impact, latency slippage, queue position, and
regulatory fees. A one-share routing check therefore cannot stand in for a
prospective strategy paper run. The next strategy run needs a frozen signal
rule, current complete bars, and explicit quote/size and short-availability
gates; it must report every fill and flat-by-close result.
