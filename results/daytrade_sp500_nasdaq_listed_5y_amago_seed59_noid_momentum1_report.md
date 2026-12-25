# Identity-free AMAGO with a causal momentum prior

## Result

This matched follow-up used the full current NASDAQ-listed plus S&P 500 panel,
AMAGO seed 59, no learned identity embeddings, and a 1.0-scale causal
120-session momentum prior added to stock logits. The run trained for 30 epochs
under the cooperative GPU queue with a 25% VRAM cap, batch size 1, sequence
length 32, top-eight selection, 75% exposure, and 5 bp all-in turnover cost.

Validation selected the final checkpoint at -0.980 Sharpe, -50.2% return, and
-56.7% maximum drawdown. On the 251-session final-year test block (2025-12-26
through 2026-12-24), the policy returned -52.3% with -1.158 annualized Sharpe
and -63.6% maximum drawdown. Annualized turnover was 377.0. The five-session
block-bootstrap 95% Sharpe interval was [-3.27, 0.91]. Only 1 of 189 rolling
63-session windows reached 1.5 Sharpe; the rolling median was -1.66.

The policy did better than the saved 60-session momentum top-eight reference
(-1.90 Sharpe), the random top-eight reference (-1.54), and the 75%-exposure
daily equal-weight reference (-2.91), but all lost money. At 10 bp cost the
policy scored -1.52 Sharpe; at 25 bp it scored -2.59. Three forced-flatten
orders were unfilled in the simulator. This ablation did not reach the 1.5
target and does not establish a repeatable edge.

## Reproduction details

The data has 5,911 source symbols and 5,035,907 daily rows from 2021-12-27
through 2026-12-24; preparation retained 5,910 assets. The CSV SHA256 is
`65a55e64ca7f35ff7662fb5708814510a7d2542627a4d5895eb5099a54a4f66f`. The
chronological split ended training on 2024-12-24 and validation on 2025-12-26.
Bars are Yahoo Finance auto-adjusted daily OHLCV. Signals use prior completed
data, entries are modeled at the next open, and exits at that session's close.
The current symbol roster is applied historically, so survivorship and
delisting bias remain; daily bars are not quote-level execution data.

The exact run arguments are in `run_config.json`, complete metrics and the
data manifest are in `metrics.json`, and the queue job specification and log
are in `results/full_nasdaq_amago_replication_logs/` with the
`full-nasdaq-noid-momentum1-seed59-seq32` prefix. The held-out daily returns,
orders, selection trace, selection frequencies, and validation checkpoint
scores are saved beside those files. The 15 MB trained checkpoint is kept out
of Git.
