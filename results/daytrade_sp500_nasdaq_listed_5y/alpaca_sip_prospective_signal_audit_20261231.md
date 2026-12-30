# Prospective Alpaca signal audit — 2026-12-31

## Data and frozen rule

This was a pre-trade data-quality check, not a strategy paper-trading session.
It used Alpaca historical SIP daily bars for the 3,757-symbol roster dated
2026-12-24, from 2026-12-01 through the last complete session, 2026-12-29.
The local ignored file was
`data/alpaca_sip_daily_bars_2026-12-01_2026-12-29.csv` (SHA-256
`0d658b6f73e1fe28ffa592ee0180817adc1b500f34351c4602c61cc7f3cd86b7`). It
contained bars for 3,752 symbols; 3,734 had all 20 sessions needed for the
signal. The remaining symbols were excluded from this diagnostic because of
missing bars.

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
| Long | LIND | 0.267925% | $110,968,023 |
| Long | INSM | 0.270650% | $858,567,198 |
| Long | PTC | 0.297740% | $238,821,561 |
| Long | BRZE | 0.325345% | $124,848,133 |
| Short | JEM | 87.825050% | $110,571,337 |
| Short | USAR | 11.525039% | $295,749,055 |
| Short | QNT | 11.235218% | $232,112,599 |
| Short | CIFR | 11.021823% | $330,195,838 |

## Blocking data and execution checks

* Nasdaq announced a 1-for-20 JEM reverse split effective 2026-12-29. This
  event was absent from the dated reverse-split snapshot and has now been
  added. The prior signal calculation is therefore not treated as a valid
  order slate.
* Alpaca's current asset metadata reports JEM and USAR as not shortable and
  not easy to borrow. This is a live broker metadata snapshot, not a locate
  reservation or proof that borrow remains available at the order time.
* The Alpaca IEX daily OHLC bars for AAPL and MSFT differed from the saved
  Yahoo-adjusted bars for 2026-12-24. Those sources were not spliced. SIP
  history gives consolidated volume for the refresh but still needs a
  validated corporate-action adjustment path before it can safely replace the
  existing adjusted panel.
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
