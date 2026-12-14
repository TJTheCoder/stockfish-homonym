# S&P 100 Dynamic-Universe AMAGO Experiment

**Universe status: SEC holdings-based S&P 100 proxy, not official point-in-time S&P 100 membership.** The source reconstructs quarterly membership from SEC-filed OEF holdings, omits two quarterly snapshots in this range, and does not certify exact constituent dates. Roster changes are only exposed after the source's `known_from` date and then at the next available market session. Price coverage is Yahoo adjusted daily closes and is incomplete for some historic names.

## Data provenance and protocol

- Membership source: [Symbology Data S&P 100 snapshots](https://symbologydata.com/index/sp100); retrieved 2026-12-14T01:09:08.161594+00:00; 59 snapshots from 2011-09-30 to 2026-09-30.
- Constituent roster count is 99–101 securities per snapshot; these are filing-derived holdings, not official constituent lists. Share classes are separate security IDs where the feed identifies them.
- Security keys: SHA-1 token of normalized issuer name and share class; ticker aliases remain separate in the security master. The encoder receives only IDs observed in the training period; later securities use the explicit UNKNOWN token.
- Price source: free Yahoo Finance adjusted close cache; 3,758 daily bars, 2012-01-03 through 2026-12-11. Average active-security price coverage: 94.9%.
- Chronological split: train through 2020-12-15, validation through 2023-12-12, test 2023-12-13 00:00:00 through 2026-12-11 00:00:00 (752 returns).
- AMAGO: 3.4.0; 20 epochs, 4 actors, 252 interaction steps per actor per epoch, 16 batches per epoch, seed 7; 5 bps trading cost.

- Previous M7 runs used a fixed seven-stock roster and a different price panel/split. Their results (AMAGO7 94.25%, AMAGO8 63.55% test return) are preserved in their original reports and are not directly comparable to this dynamic-universe proxy.

## Architecture

Observations are fixed-shape Dict tensors: stock features `[128, 11]`, identity IDs `[128]` (0 padding, 1 unknown, 2+ train-known identities), active/price-valid/trade-eligible masks `[128]`, and global features `[9]`. Global market indicators are z-scored using training-period data only; portfolio state fields use bounded semantic scales. Active capacity is checked and raises above 128.
The timestep encoder shares one numerical+identity MLP across stock tokens, then uses masked, permutation-invariant learned-query attention pooling to create a 64D market token for AMAGO's temporal Transformer. A shared per-stock action head combines each stock token with temporal state; a separate scalar cash head handles action coordinate 0. There are no slot-position embeddings. RL2 reward is retained; prior action coordinates are ignored because slot order can change, and current holdings are part of each security's observation token.
Metamon inspiration: its grouped timestep encoder uses shared per-entity processing, identity/role information, masked/grouped attention and a fixed-dimensional fusion representation. This experiment adapts those structural ideas to stocks and uses a custom shared allocation head; it does not copy Pokémon-specific tokenization or discrete action masking. See [Metamon AMAGO entity encoder](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/rl/metamon_to_amago.py) and [Metamon Perceiver model](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/il/model.py).

Actions are `Box(0, 1, shape=(129,))`: coordinate 0 is cash preference; 1–128 are stock preferences. For eligible stocks, equity exposure is `mean(stock_preferences)/(cash_preference + mean(stock_preferences))`, then exposure is distributed proportionally across eligible stock scores. This hierarchical decoder is invariant to the number of active stocks; masked names receive zero. Zero eligible scores or zero active securities produce 100% cash. We retain actual share values by stable security ID and charge fees on actual dollar buys/sells, including membership-driven exits. Missing next-close prices are conservatively written down to zero and logged.

Benchmark definitions: daily equal weight rebalances to all eligible securities; the fixed-share buy-and-hold equal-weights the initial roster once, liquidates names when membership ends, and does not buy later additions; the 70/30 benchmark rebalances daily to 70% equal-weight equities and 30% cash. OEF is the iShares S&P 100 ETF adjusted-price proxy, not the S&P 100 index itself.

## Results

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown | Annual turnover | Mean cash | Mean active count | Mean effective holdings | Costs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AMAGO | 28.76% | 8.84% | 7.65% | 1.15 | -8.87% | 3.36x | 41.95% | 101.0 | 99.9 | 0.0060 |
| S100EqualWeightDaily | 54.37% | 15.66% | 13.37% | 1.16 | -15.20% | 3.63x | 0.00% | 101.0 | 100.0 | 0.0073 |
| S100EqualWeightBuyHold | 54.84% | 15.78% | 12.86% | 1.20 | -15.75% | 0.43x | 4.96% | 101.0 | 85.4 | 0.0007 |
| S100EqualWeight70Cash | 36.28% | 10.93% | 9.36% | 1.16 | -10.82% | 2.56x | 29.99% | 101.0 | 100.0 | 0.0047 |
| OEF_S100_ETF_Proxy | 62.30% | 17.62% | 16.93% | 1.04 | -19.80% | 0.34x | nan% | nan | nan | 0.0005 |
| SPYBuyHold | 57.50% | 16.44% | 16.06% | 1.03 | -18.76% | 0.34x | nan% | nan | nan | 0.0005 |
| Cash | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% | 0.00x | 100.00% | 101.0 | 0.0 | 0.0000 |

### Behavior and validation

AMAGO test exposure (mean / std / min / max): 0.581 / 0.017 / 0.507 / 0.609; mean active names 101.0; mean eligible names 100.0.
Days below exposure thresholds: 25%: 0.0%, 50%: 0.0%, 75%: 100.0%, 99%: 100.0%.
Exposure action statistics (count, mean, standard deviation, minimum, maximum):

| Source | Count | Mean | Std. dev. | Min | Max |
|---|---:|---:|---:|---:|---:|
| Training Box actions (epsilon-greedy included) | 20160 | 0.488 | 0.184 | 0.000 | 1.000 |
| Validation raw tanh actions | 752 | -0.056 | 0.068 | -0.189 | 0.195 |
| Validation mapped Box actions | 752 | 0.472 | 0.034 | 0.406 | 0.597 |
| Test raw tanh actions | 752 | -0.073 | 0.069 | -0.181 | 0.209 |
| Test mapped Box actions | 752 | 0.464 | 0.035 | 0.409 | 0.604 |

Average and standard deviation of AMAGO test weights for the 12 highest-mean securities:

| Security ID | Latest ticker | Mean weight | Std. dev. |
|---|---|---:|---:|
| SEC-8456D9A76520 | DUK | 0.599% | 0.021% |
| SEC-F085BA34F96D | BKNG | 0.596% | 0.022% |
| SEC-8C5C6F2D4039 | PEP | 0.595% | 0.020% |
| SEC-1FD96F4C3DC7 | INTC | 0.594% | 0.032% |
| SEC-E18BE65D2959 | ABT | 0.594% | 0.019% |
| SEC-47D23B1B1AF3 | MSFT | 0.592% | 0.021% |
| SEC-19258A17CA8F | GILD | 0.592% | 0.020% |
| SEC-62CCC8BBD67F | VZ | 0.592% | 0.021% |
| SEC-23C9A3D1DDF9 | AMGN | 0.592% | 0.022% |
| SEC-6176BE57CE18 | V | 0.591% | 0.056% |
| SEC-FDC6716F3144 | EMR | 0.591% | 0.021% |
| SEC-552ECBD7623A | BMY | 0.589% | 0.021% |

AMAGO validation total return 21.75%, Sharpe 0.76, max drawdown -12.26%.
Training completed 80 episodes; mean episode return 4.15% (std. dev. 5.26%).
The policy learned a stable partial exposure and broadly diversified allocations, but its 28.76% test return trailed daily equal weight (54.37%), fixed-share buy-and-hold (54.84%), OEF (62.30%), and SPY (57.50%). This run provides no evidence of an investment edge; the lower volatility and drawdown came with lower returns.
Reloaded checkpoint temporal policy permutation test: PASS at absolute action tolerance 0.002, max action error 0.00143, hidden-state error 0.

### Runtime and memory

Training 1.4 minutes; validation and test 0.2 minutes; process peak RSS 3.52 GiB; policy parameters 2,232,140. Entity tensors are `[B,L,128,11]`; the learned-query attention is linear in stock count rather than full 128×128 attention.

### Outputs

Plots: `portfolio_value.png`, `daily_market_exposure.png`, `stock_cash_allocations.png`, `drawdown.png`. Daily test actions include the active list, action-to-security mapping, cash, target and realized stock weights, equity, costs, additions, removals, and missing-price liquidations. Training exploration actions, validation actions, per-stock weight statistics, metrics, the policy weights (`amago_policy.pt`), the security master, and plots are stored beside this report; raw cached membership and price panels are under `data/sp100_proxy/`. This test is a development comparison on the historical split, not an independent holdout.

## Limitations and problems

This experiment does not establish an accurate S&P 100 historical backtest. The free membership source is an SEC-filing-based quarterly reconstruction, not an official S&P feed; two snapshots are absent in the selected period, exact effective dates are not known, and source tickers may be unresolved or corrected by name. Yahoo's adjusted prices may omit delisted histories or provide discontinuous aliases; active assets without valid prices are not trade eligible, and held assets without a next close are conservatively written off. No taxes, variable spreads, market impact, or realistic market-on-close fills are modeled. Current and filing-based universe bias may remain. Do not treat the learned policy or these simulated returns as a live trading system.
