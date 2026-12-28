# Split-aware range-prior replay and short-stop stress

## Protocol

This validation-only study retrained the Stockfish range-reversal prior with a
$5 as-traded price floor, $25M trailing 20-session dollar ADV floor, 5 bp
turnover cost, 5% annualized borrow, 75% maximum exposure, four-name target,
and a daily OHLC Rule 201 trigger proxy. Eligibility prices were reconstructed
with the dated reverse-split file. The bar file covers 2021-12-27 through
2026-12-24 and has SHA-256
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`.
Training used the first 40% of sessions and checkpoint selection used the next
20% (251 validation sessions, ending 2024-12-24); the later block was not
evaluated.

Seeds 211 and 212 selected the checkpoint with the highest validation Sharpe
from the five epoch checkpoints plus the final in-memory checkpoint. The
selected checkpoint was then replayed with one extra session of signal delay,
first without stops and then
with a 10% per-position stop and 100 bp adverse stop slippage. The lag and stop
replays did not retrain or select a different checkpoint.

## Results

| Frozen policy | Seed | Validation Sharpe | Return | Max drawdown | Worst day | HAC Sharpe | 5-day bootstrap 95% Sharpe interval | Bootstrap P(Sharpe ≥ 1.5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base, no extra lag, no stop | 211 | 0.029 | -19.42% | -52.03% | -30.49% | 0.034 | [-1.520, 2.467] | 11.1% |
| Base, no extra lag, no stop | 212 | -0.320 | -27.80% | -48.33% | -30.13% | -0.333 | [-1.945, 2.170] | 7.1% |
| One-session lag, no stop | 211 | -0.095 | -20.09% | -47.34% | -36.46% | -0.111 | [-1.624, 2.408] | 11.9% |
| One-session lag, no stop | 212 | -0.144 | -15.53% | -38.14% | -30.13% | -0.165 | [-1.650, 2.516] | 13.1% |
| One-session lag, 10% stop + 100 bp slippage | 211 | 0.131 | -2.21% | -28.72% | -6.31% | 0.179 | [-1.555, 1.943] | 7.0% |
| One-session lag, 10% stop + 100 bp slippage | 212 | -0.050 | -5.40% | -26.29% | -4.21% | -0.061 | [-1.784, 1.838] | 5.9% |

The stop proxy materially reduced the largest daily losses and drawdowns, but
it did not produce a profitable or 1.5-Sharpe policy. It triggered 105 and 75
position stops in the two validation streams. The 5-session moving-block
bootstrap intervals remain wide and include negative Sharpe; the bootstrap
probability of Sharpe at least 1.5 was below 8% for both stop replays. The
one-session-lag, no-stop policies remained clearly negative.

The largest base loss was 2024-12-18. Seed 211 held ARQQ, QMCO, and XCUR;
QMCO rose from $22.48 to $60.02 from open to close. A short stop can reduce
that tail in this OHLC simulation, but the bar data does not reveal the
intraday path, halts, queue position, or executable stop fill. The configured
100 bp slippage is an explicit assumption, not proof that a real stop would
fill there.

## Stop-aware training and strict-screen replay

The same two seeds were retrained with the 10% stop and 100 bp adverse stop
slippage active during both collection and validation. Checkpoints were still
selected on validation Sharpe only. Training did not remove the negative
result:

| Stop-aware retrain | Seed | Validation Sharpe | Return | Max drawdown | Worst day | 5-day bootstrap P(Sharpe ≥ 1.5) | Stopped positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| No extra signal lag | 211 | 0.009 | -9.69% | -39.58% | -6.31% | 4.1% | 164 |
| No extra signal lag | 212 | -0.191 | -12.23% | -34.44% | -4.21% | 3.1% | 119 |
| One-session signal lag | 211 | -0.444 | -21.29% | -40.77% | -6.31% | 2.4% | 112 |
| One-session signal lag | 212 | -0.050 | -5.40% | -26.29% | -4.21% | 5.9% | 75 |

A second frozen replay used the earlier downside-penalized ($20 price,
$100M ADV, downside-risk-aversion 10, and 10% Rule 201 open-gap proxy)
checkpoints with the same one-session lag and stop. Its Sharpes were -0.310
and 0.106, returns -13.09% and -1.32%,
and maximum drawdowns -25.71% and -22.07%; the 5-day bootstrap probabilities
of Sharpe at least 1.5 were 2.4% and 6.9%. The stricter screen plus stop
contained daily loss tails, but still did not provide a positive validation
edge.

## Interpretation and limits

This result rejects the range-prior configuration under this stronger
liquidity screen. The stop improves loss containment but does not establish an
edge. It is not an untouched test result: the validation interval has been
used in earlier research, the current common-stock roster is applied
historically, and the Yahoo daily bars are not exchange-grade quotes. The
model also does not have point-in-time borrow availability, locate fees,
variable borrow rates, market impact, or order-book fills. These figures do
not support a claim of future profitability.

Training and replay artifacts are under `base/`, `frozen_lag1_no_stop/`, and
`frozen_lag1_stop10/`; `frozen_stress_manifest.json` records archived file
hashes. The exact selected weights for seeds 211 and 212 are in
`base/seed211/policy.pt` and `base/seed212/policy.pt`.

The matched stop-aware training outputs, latency replays, exact selected
weights, and their hashes are archived under `stopaware_train/`,
`stopaware_lag1/`, and `strict_downside10_lag1_stop10/`. All evaluations above
are on the previously inspected validation interval; the later block remains
untouched by these runs. After verifying archived checkpoint and return hashes,
356 temporary replay and training files totaling 2,986,298,564 bytes were
removed; `cleanup_manifest.json` records the cleanup.
