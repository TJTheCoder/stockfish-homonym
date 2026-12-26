# Statistical evidence for common-stock AMAGO seeds 70–84

This report adds dependence-aware resampling, non-normality diagnostics, and
selection-bias sensitivity to fifteen fixed AMAGO training seeds. All seeds
use the same repeatedly inspected two-year test window (502 sessions, ending
2026-12-24), current common-stock membership applied historically, daily
adjusted OHLCV, 5 bp per-side modeled fees, and 5% annualized short borrow.
Seed 73 terminates at session 346 because the simulated account reaches zero.
The return streams and reproducible calculations are in
`statistical_evidence_70_84.json`; regenerate them with
`python -m stockfish_homonym.train.strategy_evidence --seeds 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84`.

## Results

| Seed | Annual Sharpe | Terminal return | Max drawdown | IID PSR: Sharpe ≥ 1.5 | 5-session block-bootstrap Sharpe 95% interval | Bootstrap fraction ≥ 1.5 | HAC lag-20 Sharpe | Ruin |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 70 | 1.70 | +463.2% | -53.9% | 0.595 | [0.29, 3.51] | 0.638 | 1.80 | No |
| 71 | -1.12 | -41.4% | -43.6% | 0.0001 | [-2.26, 0.07] | 0.000 | -1.62 | No |
| 72 | 0.16 | -2.5% | -48.2% | 0.030 | [-1.05, 1.62] | 0.040 | 0.17 | No |
| 73 | 0.97 | -100.0% | -100.0% | 0.321 | [0.26, 4.55] | 0.804 | 0.93 | **Yes** |
| 74 | -0.21 | -36.6% | -56.1% | 0.008 | [-1.53, 1.32] | 0.015 | -0.25 | No |
| 75 | 3.53 | +8,721.6% | -36.7% | 0.996 | [2.29, 4.99] | 0.999 | 4.40 | No |
| 76 | 0.49 | +25.3% | -59.3% | 0.083 | [-0.66, 1.92] | 0.080 | 0.53 | No |

In the original seven-seed subset, 2 reach Sharpe 1.5, 3 finish profitable,
and 1 is ruined. The mean Sharpe is 0.791 and the median is 0.490. The Wilson
interval for that 2/7 hit fraction is 8.2%–64.1% if seed outcomes are treated
as independent Bernoulli draws; that assumption is optimistic because the
seeds share the same market dates and extensive strategy search history.

## Additional common-stock replications 77–82

| Seed | Annual Sharpe | Terminal return | Max drawdown | IID PSR: Sharpe ≥ 1.5 | 5-session block-bootstrap Sharpe 95% interval | Bootstrap fraction ≥ 1.5 | HAC lag-20 Sharpe | Ruin |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 77 | -0.48 | -51.1% | -66.3% | 0.002 | [-1.72, 0.87] | 0.002 | -0.50 | No |
| 78 | 1.67 | +452.9% | -45.6% | 0.590 | [0.32, 3.31] | 0.628 | 1.56 | No |
| 79 | 0.90 | +84.9% | -42.6% | 0.199 | [-0.28, 2.20] | 0.205 | 1.16 | No |
| 80 | 1.39 | +384.0% | -80.0% | 0.446 | [-0.20, 3.22] | 0.455 | 1.19 | No |
| 81 | 0.83 | +94.9% | -68.2% | 0.178 | [-0.54, 2.42] | 0.216 | 0.76 | No |
| 82 | 1.70 | +615.7% | -73.9% | 0.592 | [0.02, 3.96] | 0.591 | 1.30 | No |

## Final replications 83–84

| Seed | Annual Sharpe | Terminal return | Max drawdown | IID PSR: Sharpe ≥ 1.5 | 5-session block-bootstrap Sharpe 95% interval | Bootstrap fraction ≥ 1.5 | HAC lag-20 Sharpe | Ruin |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 83 | -0.28 | -29.5% | -52.5% | 0.005 | [-1.57, 1.18] | 0.005 | -0.25 | No |
| 84 | 0.12 | -39.8% | -81.9% | 0.027 | [-1.21, 1.64] | 0.038 | 0.11 | No |

Across all fifteen seeds, 4/15 reach Sharpe 1.5, 8/15 are profitable, and
one is ruined. Mean Sharpe is 0.760; median is 0.832. The naive Wilson 95%
interval for the hit fraction is 10.9%–52.0%, but it assumes independent seed
outcomes despite the shared market path. Among the additional seeds, seeds 78
and 82 exceed 1.5; seed 82 has a 73.9% maximum drawdown. Seed 80 is below the
1.5 threshold with an 80.0% drawdown, and seed 84 has an 81.9% drawdown. They
add seed-level outcomes, not independent market regimes or a new holdout.

Seed 75 is a large positive outlier: 88.2x terminal equity, 71.2% annualized
volatility, -36.7% maximum drawdown, a -25.8% worst day, and Pearson kurtosis
6.92. Its IID PSR and block-bootstrap estimates are strong conditional on this
sample, but no other seed approaches its 88.2x return and the test block has
been reused. Seeds 78 and 82 also clear 1.5, with much smaller returns and
drawdowns above 45%. Seed 73 shows why Sharpe bootstrap output cannot
stand in for survival: many resamples omit the one catastrophic squeeze, even
though the observed replay loses the entire account.

## Methods and limits

- **Probabilistic Sharpe Ratio (PSR):** Uses the observed daily Sharpe, sample
  skewness, Pearson kurtosis, and the 1.5 annual Sharpe threshold. These are
  IID-moment estimates; serial dependence and strategy selection are not
  corrected. A value near 1 is not a probability of future profitability.
- **Moving-block bootstrap:** 10,000 resamples, with 1-, 5-, and 20-session
  blocks; the table shows the 5-session percentile interval and fraction of
  resampled Sharpes at least 1.5. This preserves only short local dependence
  and assumes the reused sample is representative. It does not estimate
  solvency probability; the path for seed 73 already contains an observed
  100% loss.
- **HAC Sharpe:** Annualized Sharpe using a Newey–West/Bartlett long-run
  variance estimate through 20 daily lags. This is a dependence-adjusted point
  estimate, not a confidence interval, and can move either direction.
- **Selection sensitivity:** The machine-readable output includes Bonferroni
  PSR p-value and a DSR-style expected-null-maximum scenario under assumed
  trial counts 15, 100, and the current JSON artifact count. For seed 75, the
  scenario PSR against the expected null maximum is 0.972, 0.784, and 0.541;
  Bonferroni-adjusted PSR p-values for Sharpe 1.5 are 0.068, 0.453, and 1.000.
  These use 15 seeds, 100 hypothetical trials, and 409 JSON artifacts as the
  three assumed counts. The 100 and artifact-count assumptions are sensitivity
  probes, not measured independent trial counts; these values are not a formal
  DSR or PBO estimate.
  The complete candidate return matrix and search ledger are unavailable.

## Higher-cost stress for seed 75

The selected seed-75 checkpoint was replayed on the same test period at 50 and
100 bp per side. At 50 bp its Sharpe is 1.081, return +172.7%, and maximum
drawdown -53.4%; its 5-session block-bootstrap Sharpe interval is [-0.11,
2.53], with 32.0% of resamples at or above 1.5. At 100 bp its Sharpe is
-2.459, return -98.6%, and drawdown -98.7%; the 5-session interval is [-3.56,
-1.19], with 0% of resamples at or above 1.5. These fees are flat modeled
notional costs, not quote-based fills, and the 50/100 bp checks use a
previously selected checkpoint and reused test block. Numeric results are in
`seed75_cost_stress_50_100.json`.

The strategy was selected and evaluated on a market window inspected across
hundreds of experiments, so none of these seed replications is a fresh market
holdout. Current-universe survivorship, adjusted daily bars, non-point-in-time
membership, no quote-level spread or market impact, no broker latency, and no
short locate or buy-in records remain. See the [research validation
protocol](research_validation_protocol.md) and the full seed/capacity report
[`amago_short_seed_results.md`](amago_short_seed_results.md).

These diagnostics provide more ways to see the instability and the unusually
strong seed 75 outlier, but they do not establish a consistent net Sharpe above
1.5 or prove future gains. Finite historical observations cannot distinguish
between future market processes that agree on the full observed path and then
diverge after the test window; a claim of certainty would require assumptions
that this backtest cannot verify.
