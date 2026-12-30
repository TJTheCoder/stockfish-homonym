# Prospective Alpaca signal audit — 2026-12-31

## Data and frozen rule

This was a pre-trade data-quality check, not a strategy paper-trading session.
The signal was recomputed from one Yahoo auto-adjusted daily-bar window for
the 3,757-symbol roster dated 2026-12-24, from 2026-12-01 through the last
complete session, 2026-12-29. The local ignored file was
`data/yahoo_adjusted_daily_2026-12-01_2026-12-29.csv` (SHA-256
`3922730e2de18d263dffff5ab81aad0cd58160aaf2efbfa5c795a59ce9131573`). It
contained bars for 3,745 roster symbols; 3,728 had all 20 sessions needed for
the signal. The remaining symbols were excluded because of missing bars. A
separate Alpaca SIP refresh produced the same four names at each tail, but
the strategy calculation below uses the consistent Yahoo window only.

The frozen rule was `range_mean_20` reversal, four lowest-range long names and
four highest-range short names, with a $5 minimum price and $100 million
20-session dollar ADV threshold. It targeted 75% total gross exposure of the
$100,000 paper equity, or $9,375 per selected name before whole-share
rounding. The result is only a provisional ranking: the research candidate's
second held-out year was negative, and its Yahoo history is not on the same
price basis as these Alpaca bars.

The provisional names were:

| Side | Symbol | 20-session mean range | 20-session dollar ADV |
|---|---|---:|---:|
| Long | LIND | 0.269901% | $111,288,895 |
| Long | INSM | 0.271003% | $863,695,512 |
| Long | PTC | 0.298274% | $239,026,081 |
| Long | BRZE | 0.325324% | $124,844,317 |
| Short | JEM | 87.827311% | $110,632,831 |
| Short | USAR | 11.526056% | $296,865,981 |
| Short | QNT | 11.234657% | $232,349,330 |
| Short | CIFR | 11.022494% | $330,410,773 |

## Blocking data and execution checks

* Nasdaq announced a 1-for-20 JEM reverse split effective 2026-12-29. Yahoo's
  current history reports split factor 0.05 on that date, and the event has
  now been added to the dated reverse-split snapshot. The old five-year panel
  still ends before this event; the refreshed 20-session window is kept
  separate rather than spliced into that stale panel.
* Alpaca's current asset metadata reports JEM and USAR as not shortable and
  not easy to borrow. This is a live broker metadata snapshot, not a locate
  reservation or proof that borrow remains available at the order time.
* The one-share smoke check verified the order route only. The candidate's
  historical second out-of-sample year was negative, and this fresh 20-session
  signal refresh does not update the full five-year backtest or repair its
  independent execution-data gaps.
* Historical Alpaca quotes do not provide the per-update LULD and Rule 201
  state required by the existing execution gate. Short names also require
  order-time restriction and locate checks.

No strategy orders were submitted from this slate. The only orders in the
paper account were the separately documented one-share AAPL routing check.

## 1x exposure rule

Paper entry sizing is limited to the lower of current account equity and the
$100,000 daily gross cap. Absolute long and short position notional, open entry
orders, and proposed entries all count toward the same gross total. Alpaca's
reported 2x buying power is ignored; no entry plan may exceed 1x equity. The
shared guard is in `stockfish_homonym/train/paper_risk.py`, and the quote and
whole-share replay paths apply the same 1x equity ceiling.

The Nasdaq notice for JEM is available at
https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2026-988.
