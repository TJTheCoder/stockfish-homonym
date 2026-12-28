# Frozen RL range-prior execution stress

## Decision

Reject this candidate for trading use. Its 2024 validation Sharpe is 4.95/5.24 at 5 bp costs, but its performance depends on volatile reverse-split-history names: excluding 889 such symbols makes both seeds negative. A $10 price floor and $50 million trailing ADV floor also reduce Sharpe to 0.62/0.71; a one-session signal delay leaves 2.14/2.28 but increases maximum drawdown to about 30%. These are validation-only sensitivities, not fresh market confirmation.

## Frozen checkpoint results

| Scenario | Seed 96 Sharpe | Seed 97 Sharpe | Seed 96 return | Seed 97 return | Seed 96 max drawdown | Seed 97 max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Base: 5 bp, $5 min, $10M ADV | 4.953 | 5.242 | +1280.3% | +1446.6% | -19.3% | -19.3% |
| 10 bp per side | 4.834 | 5.072 | +1218.0% | +1310.8% | -19.4% | -19.4% |
| 25 bp per side | 4.303 | 4.565 | +881.5% | +970.9% | -19.9% | -19.6% |
| $10 min, $50M ADV | 0.621 | 0.714 | +16.4% | +25.4% | -51.5% | -47.0% |
| One-session signal delay | 2.135 | 2.284 | +166.4% | +177.9% | -30.1% | -30.1% |
| Exclude 889 reverse-split names | -0.447 | -0.274 | -29.0% | -19.4% | -45.6% | -37.4% |
| 10% opening-gap short block | 4.785 | 5.079 | +1056.4% | +1179.9% | -23.4% | -23.4% |

The cost stresses are comparatively mild relative to the signal: at 25 bp per side the point Sharpes remain 4.30 and 4.57. That does not rescue the strategy because the high-ADV and reverse-split screens challenge which securities generate the return. The frozen policies select two to three names on most days, so this is not a broad, diversified portfolio.

The opening-gap replay blocked 28 entries in each seed: 4.9% of 569 selected entries for seed 96 and 5.6% of 502 for seed 97. The blocked set spans 25 symbols and 24–25 sessions. Despite that screen, Sharpe stays 4.78/5.08 and returns stay above 1,000%; this is still compatible with the same fragile, concentrated microcap short signal.

## Dependence-aware evidence and limitations

The 5-session bootstrap on the base stream is conditional on one repeatedly used validation year and does not correct for feature selection, strategy selection, survivorship, corporate-action adjustment, or unmodeled fills. Seed 96 and 97 are two fits on the same dates, not two independent market periods. The later test block was deliberately not used for this screen.

The reverse-split exclusion is retrospective: it removes any symbol with a split action anywhere in 2021–2026, including information that would not have been known at the start of the validation period. It is a stress test, not an investable point-in-time universe. Its large performance collapse is evidence of dependence on that class of names, not proof that a live pre-screen would reproduce the result.

Daily adjusted OHLCV does not provide NBBO, executable borrow/locate availability, short-sale restriction state, auction fills, halts, intraday path, or market impact at the target account size. The opening-gap and prior-low Rule 201 screens are proxies, not exchange-level execution replay. The current roster applied to historical bars has survivorship bias. No result here establishes a profitable live strategy.

## Reproducibility artifacts

The machine-readable summary is [`rl_range_prior_execution_stress_20261227.json`](rl_range_prior_execution_stress_20261227.json). Each seed directory contains the six frozen stress configurations, 251-session daily return streams, selected actions, per-checkpoint scores, and statistical evidence under `rl_gate_range_prior_seed96/stress/` and `rl_gate_range_prior_seed97/stress/`. Base metrics and trace files are in [`rl_gate_range_prior_seed96`](rl_gate_range_prior_seed96/) and [`rl_gate_range_prior_seed97`](rl_gate_range_prior_seed97/). No model checkpoint payloads are copied into the repository.
