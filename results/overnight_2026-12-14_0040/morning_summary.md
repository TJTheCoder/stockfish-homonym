# Morning summary — Stockfish Homonym learning investigation

## Answer

AMAGO learned the clear four-stock winner task and an observable synthetic market-regime exposure task. It did **not** establish reliable historical stock selection. After selecting checkpoints using validation only, pooled returned **45.21%** and attention **40.58%** on the previously examined 2023-12-13–2026-12-11 test period. Their exact daily exposure-matched equal-weight references returned **45.16%** and **40.30%**, respectively. Paired five-session block-bootstrap annualized stock-selection differences were **+0.012 pp** (95% CI −0.037 to +0.059) pooled and **+0.068 pp** (−0.029 to +0.168) attention. Both intervals include zero.

Pooled completed **1,000 epochs / 16,000 updates**; validation selected epoch 210. The 1,000-epoch endpoint had fallen to about +17% validation return. Attention’s best checkpoint was epoch 330, but the training process ended at saved epoch 440 (7,140 updates), before its planned 750 comparison checkpoint and 1,000 target. The saved AMAGO state can resume. The requested eight-hour envelope was exceeded while this run remained active; the experiment is reported incomplete rather than implying attention reached 750 or 1,000.

## What the synthetic tasks show

- **Learned:** fixed winner, four stocks (+13.3% pooled test vs −9.0% equal weight), and observable good/bad market regimes (23.3% test return vs −5.4% equal weight; exposure 86.8% favorable vs 10.8% unfavorable).
- **Cash preservation:** mostly learned in an all-declining market (2.0% exposure; −1.5% return vs −52.1% equal weight).
- **Not learned reliably:** rotating winners, changing identities/orders, and larger 16-name winner selection. Two no-signal seeds differ, with no repeated edge.
- Synthetic critic ranking is positive but moderate (Spearman about .24–.39 over 23 states). Historical exploration spans market exposure but produces diffuse allocations: mean max stock weight ~1.4%, and exploratory portfolio L1 distance from the actor only ~.02–.03.

## Historical comparison

Both selected historical policies stayed essentially equal weighted over ~100 active names. Pooled had higher raw return and exposure; attention had lower volatility, lower drawdown, and higher Sharpe. Neither beat the exact daily exposure-matched equal-weight strategy by a statistically supported amount. Daily equal weight (+54.37%), SPY (+57.50%), and OEF (+62.30%) exceeded both policies in total return on this period. At 25 bps, pooled fell to +32.28% and attention to +30.92%, showing substantial fee sensitivity.

Longer training did not improve validation consistently: pooled peaked at epoch 210, with repeated declines afterward. The 1,000-epoch pooled test checkpoint returned +36.2%, below its selected epoch-210 policy. Attention through epoch 330 remained below pooled validation; later attention milestones are not available.

## Next priority

Improve cross-sectional action exploration and the stock-ranking/credit-assignment mechanism. Then evaluate on a future period that has not already been used for development. Do not deploy this model with real capital based on these backtests.

Full results, limitations, plots, failures, and reproduction/resume commands: [`report.md`](report.md). Test suite: **42 passed**. No brokerage was connected and no trades were placed.
