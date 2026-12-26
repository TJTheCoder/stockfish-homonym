# Research protocol for the stock-trading agent

## Current decision

The repository does not yet contain a real-money-ready strategy. The three
common-stock AMAGO seeds vary widely, factor results depend on reverse-split
handling and timing, and the historical panel uses today's roster with daily
adjusted OHLCV. Existing test dates have been examined across many policies,
factor grids, fees, delays, and universe screens; treat them as research data
from this point forward, not as a fresh final holdout.

The current workspace contains 381 JSON files and 231 daily-result CSV files
under `results/`. They use several schemas and include configs, summaries, and
derived artifacts, so those counts are not the number of independent strategy
trials. They do show why an exact Deflated Sharpe Ratio or backtest-overfitting
estimate cannot be honestly reported until the full candidate matrix and trial
history are normalized.

The highest-value next work is data and validation quality, not an open-ended
search for a larger Sharpe on those same dates:

1. Preserve every run, including failures, with a frozen config, source hashes,
   full return series, and policy-selection history. This supplies the trial
   count and return matrix needed to estimate selection bias.
2. Reconstruct the investable universe as of each date, including delisted
   common stocks and delisting returns; use contemporaneous corporate actions
   and point-in-time volume. Current membership applied backward is survivorship
   bias, and split-adjusted bars have already moved the results materially.
3. Use quote/trade or broker execution records to calibrate spread, opening
   auction participation, market impact, borrow availability, locate fees,
   halts, and rejected orders. A 5-bp fee assumption and daily OHLC are not a
   fill model. The capacity JSON is only an order/whole-day-ADV comparison.
4. Freeze the candidate and run a prospective paper account with timestamped
   signals and simulated/observed broker fills. Do not pick the best seed or
   revise the rule after seeing prospective returns; any revision starts a new
   trial and needs a new untouched evaluation period.
5. Before considering a real-money pilot, require a preregistered evidence
   gate: net Sharpe and a dependence-aware lower confidence bound, all frozen
   walk-forward folds, plausible cost and borrow stresses, max drawdown, and
   an auditable order-level replay must pass. A point estimate above 1.5 alone
   does not pass. This is an evidence gate, not a guarantee of future results.

## Why these controls matter

Bailey et al. show that testing more strategy configurations increases the
chance of selecting an overfit backtest; their probability-of-backtest-
overfitting framework uses the matrix of candidate return streams rather than
only the reported winner. Bailey and López de Prado's Deflated Sharpe Ratio
adjusts a selected Sharpe for multiple trials and non-normal returns. These
diagnostics are useful only when the tried configurations are recorded, and
they do not prove the market process will remain stationary:
[Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf),
[Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

Novy-Marx and Velikov find that transaction costs change which anomaly rules
remain attractive: lower-turnover strategies fare better after costs, while
many higher-turnover strategies do not. That supports making turnover and
execution feasibility part of selection rather than applying a small flat fee
after selecting a high-gross-return policy:
[A Taxonomy of Anomalies and Their Trading Costs](https://academic.oup.com/rfs/article-abstract/29/1/104/1844518).

Barber et al.'s Taiwan day-trader study reports meaningful persistence among a
small highly skilled group, but says fewer than 1% of day traders
predictably and reliably earned positive abnormal returns net of fees. This is
not a direct estimate for this U.S. strategy; it is a reason to demand
prospective net-of-cost evidence instead of treating training performance as
skill:
[The Cross-Section of Speculator Skill](https://www.sciencedirect.com/science/article/pii/S1386418113000190).

## GPU replication policy

The queue now allows two managed jobs at once, one job per physical GPU. Its
per-GPU utilization ceiling is 80%; a managed process pauses above 80% and
resumes once utilization is at or below 50%. Each training process has a 25%
PyTorch VRAM fraction, and this project's jobs request at least 8 GiB of free
VRAM. These controls allow independent seed replications on separate GPUs
while yielding to other workloads. Seed replications on the already inspected
2021–2026 panel estimate training-seed variation only; they do not create new
market out-of-sample evidence and must not be used to choose a winning seed.

## Operational and regulatory items

The current simulator has no broker connection, order-state reconciliation,
live borrow/locate check, or broker-specific intraday margin calculation. SEC
approved FINRA's Rule 4210 change replacing the day-trading margin provisions
with intraday margin standards; FINRA states an effective date of June 4,
2026, with a transition period for firms through October 20, 2027. Actual
broker implementation and house requirements can therefore differ during the
transition. The SEC investor bulletin points users to verify requirements with
their broker:
[SEC approval order](https://www.sec.gov/rule-release/34-105226),
[Investor.gov margin bulletin](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/margin).

The mathematical limit is unchanged: two possible future market processes can
agree on every observed price and return, then diverge after the sample ends.
One can preserve the measured edge; another can generate negative-mean
strategy returns. Since all finite-backtest statistics are identical under
both histories, no backtest can establish 100% confidence in future Sharpe
without unverified assumptions about future markets. The goal of the protocol
is to improve and measure evidence, not to convert historical Sharpe into a
certainty claim.
