# Statistical evidence for common-stock AMAGO seeds 70–76

This report adds dependence-aware resampling, non-normality diagnostics, and
selection-bias sensitivity to the seven fixed AMAGO training seeds. All seeds
use the same repeatedly inspected two-year test window (502 sessions, ending
2026-12-24), current common-stock membership applied historically, daily
adjusted OHLCV, 5 bp per-side modeled fees, and 5% annualized short borrow.
Seed 73 terminates at session 346 because the simulated account reaches zero.
The return streams and reproducible calculations are in
`statistical_evidence_70_76.json`; regenerate them with
`python -m stockfish_homonym.train.strategy_evidence --seeds 70 71 72 73 74 75 76`.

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

Only 2 of 7 seeds reach Sharpe 1.5, 3 of 7 finish profitable, and 1 of 7 is
ruined. The mean seed Sharpe is 0.791 and the median is 0.490. The Wilson
interval for the 2/7 hit fraction is 8.2%–64.1% if seed outcomes are treated
as independent Bernoulli draws; that assumption is optimistic here because
the seeds share the same market dates and extensive strategy search history.

Seed 75 is a large positive outlier: 88.2x terminal equity, 71.2% annualized
volatility, -36.7% maximum drawdown, a -25.8% worst day, and Pearson kurtosis
6.92. Its IID PSR and block-bootstrap estimates are strong conditional on this
sample, but the result is not replicated by the other training seeds and the
test block has been reused. Seed 73 shows why Sharpe bootstrap output cannot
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
  trial counts 7, 100, and the current JSON artifact count. For seed 75, the
  scenario PSR against the expected null maximum is 0.969, 0.368, and 0.118;
  Bonferroni-adjusted PSR p-values for Sharpe 1.5 are 0.032, 0.453, and 1.000.
  The 100 and artifact-count assumptions are sensitivity probes, not measured
  independent trial counts; these values are not a formal DSR or PBO estimate.
  The complete candidate return matrix and search ledger are unavailable.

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
