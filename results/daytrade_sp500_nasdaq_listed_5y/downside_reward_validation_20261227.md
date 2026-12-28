# Downside-risk reward shaping screen

## Result

The downside penalty did not improve the two-seed validation screen. With the same matched universe, 25 bp turnover cost, 5% annual borrow charge, daily Rule 201 trigger proxy, portfolio limits, and train/validation dates, the mean selected validation Sharpe changed from **-2.851** at λ=0 to **-3.767** at λ=10. Both settings lost money in aggregate on validation; the penalty run also increased seed 97's drawdown and loss. The candidate is rejected and no test interval was evaluated.

| Seed | λ | Validation Sharpe | Return | Max drawdown | Selected checkpoint |
|---:|---:|---:|---:|---:|---|
| 96 | 0 | -5.636 | -61.4% | -61.6% | epoch 0 |
| 96 | 10 | -5.054 | -61.0% | -61.6% | epoch 16 |
| 97 | 0 | -0.065 | -5.7% | -28.2% | epoch 16 |
| 97 | 10 | -2.480 | -36.8% | -43.3% | epoch 16 |

The λ=10 reward is `100 * (log1p(daily_return) - 10 * min(daily_return, 0)^2)`. At a fixed action it leaves the economic return and transaction-cost calculation intact, while changing the reward fed back to the policy; learned actions and their resulting PnL can therefore change. Validation metrics use realized returns, not shaped rewards. For seed 96 the best score improved slightly but stayed deeply negative; for seed 97 it materially worsened. With two seeds and one validation year, this is a rejection screen, not statistical confirmation.

## Matched protocol

Both settings used seeds 96 and 97, 40% chronological training through 2023-12-26, and 20% validation through 2024-12-24. They used the same auto-adjusted daily OHLCV file (SHA-256 `65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`), 3,756 matched common-stock symbols plus the SPY benchmark, four names, 75% gross exposure, $5 minimum price, $10 million trailing 20-session dollar ADV, and the 10% daily-low Rule 201 proxy. Checkpoints were selected by realized validation Sharpe. Every saved checkpoint score is preserved in the JSON artifact.

The file is vendor-provided, auto-adjusted daily bars. It cannot establish open/close execution, NBBO availability, borrow locate, spreads, or intraday path. The current symbol roster also has survivorship and membership bias. The dataset and single validation year therefore cannot support a real-money claim. The later test interval was intentionally left unevaluated for this screen; it has also been inspected repeatedly in prior research and would not provide independent confirmation.

See [the machine-readable protocol and checkpoint results](downside_reward_validation_20261227.json).
