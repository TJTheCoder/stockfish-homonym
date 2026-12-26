# Saved candidate matrix and CSCV diagnostic

## Scope and result

The canonical listed-stock result directory contains 64 policy-like daily
return files. Forty-one share the same 502 sessions, 2024-12-24 through
2026-12-24; after collapsing one exact duplicate return stream, the saved
matrix has 40 unique candidates: 6 AMAGO, 17 factor, and 17 side-only runs.
The other 23 candidate files cover a different 251-session period and are not
mixed into this matrix. The input paths, stream hashes, per-candidate results,
and split diagnostics are recorded in
[`candidate_matrix_evidence.json`](candidate_matrix_evidence.json).

The combinatorially symmetric cross-validation (CSCV) diagnostic gave PBO 0.0
with 8, 12, and 16 contiguous blocks (70, 924, and 12,870 complementary
half-sample partitions). In every configuration, the median Sharpe of the
in-sample winner on its complementary blocks was between 3.75 and 3.89, and
the in-sample winner ranked above the out-of-sample median in every partition.
Within the same saved matrix, the first-half winner had Sharpe 5.03 on the
first 251 sessions and 4.00 on the next 251; the second-half winner had Sharpe
6.37 on the second half and 3.46 on the first.

The best full-panel stream is a factor strategy, with annualized Sharpe 4.69,
terminal return +4,134%, and maximum drawdown -28.1%. These are recorded
historical measurements from a repeatedly inspected window, not the expected
returns of a deployable RL agent. The best stream is not AMAGO, and the matrix
does not show that the AMAGO policy family consistently reaches 1.5.

## Why this does not pass the evidence gate

This is an exploratory CSCV result on the largest exact-date panel found in
one result directory. It is not a formal estimate for the entire research
search: files on other windows and runs absent from the saved directory are
not included, while the 40 columns mix strategy families, universes, costs,
and execution settings. The test dates and many candidate rules had already
been examined. CSCV does not repair that search history or create a new
forward holdout. The method is described in Bailey et al.'s
[Probability of Backtest Overfitting paper](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf);
the project-specific limits here are why the zero result should not be read as
a 0% chance of future failure.

The leading factor family also depends strongly on data treatment. In the
existing [execution stress report](factor_execution_stress_report.md),
excluding names with reverse splits observed later in the sample reduced the
5 bp result to Sharpe 0.41. Applying the available partial as-traded price and
volume proxy reduced the fixed-rule result to 0.70 and the validation-reselected
result to 1.13. That proxy is incomplete and retrospective; the source uses
adjusted daily bars and today's roster applied historically. The same report
shows the selected 5 bp rule at Sharpe -0.67 under 50 bp per-side costs. The
candidate-matrix PBO does not resolve any of these universe, corporate-action,
or fill-model issues.

The current records therefore contain evidence that a common signal appears
across many saved partitions of this historical panel, alongside evidence that
the headline edge is fragile to investable-universe and execution assumptions.
They do not establish a real-money strategy with a dependable Sharpe above
1.5. A prospective, frozen paper run with point-in-time securities,
corporate-action data, quotes, actual latency, and broker-specific borrow and
fills remains necessary. See the
[research validation protocol](research_validation_protocol.md).

## Reproduction

From the repository root:

```bash
python -m stockfish_homonym.train.candidate_matrix_evidence \
  --results-dir results/daytrade_sp500_nasdaq_listed_5y \
  --block-counts 8 12 16 \
  --output results/daytrade_sp500_nasdaq_listed_5y/candidate_matrix_evidence.json
```

The implementation is in
[`candidate_matrix_evidence.py`](../../stockfish_homonym/train/candidate_matrix_evidence.py).
