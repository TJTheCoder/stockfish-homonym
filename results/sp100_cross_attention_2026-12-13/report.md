# Cross-sectional self-attention experiment

## Findings

The new encoder implements genuine two-layer, four-head attention between securities at each observation timestep. The loaded temporal policy passes slot-permutation checks, cross-security feature changes propagate to other stock representations, and the attention layers receive gradients. Padding is masked and cannot affect active securities. There is no evidence that this architecture learned economically useful stock selection in this experiment: attention maps stayed close to uniform, allocations stayed close to equal weight, and stock-selection return against exact daily exposure-matched equal weight was negligible. Across five matched seeds, the paired improvement in that stock-selection delta was just **0.020 percentage points** (SD 0.071 pp).

## Architecture and implementation

Before this change, `EntitySetEncoder` projected each stock independently, then used learned-query attention pooling to produce a market summary. Its `n_heads` and `n_layers` arguments did not create per-security self-attention layers. The actor and timestep encoder used separate encoder instances; the entity-aware critic had its own independent encoder. Those sharing semantics remain unchanged. AMAGO target networks keep their normal target-copy/update behavior.

The new configurable encoder keeps the existing token projection and market-summary pooling, while adding two pre-normalized residual multi-head attention and feedforward blocks over individual securities. Its comparison configuration is `d_model=64`, four heads, two layers, feedforward width 128, and zero dropout. There are no stock-slot embeddings. `nn.MultiheadAttention` uses PyTorch's scaled-dot-product implementation when attention maps are not requested. The design follows useful patterns from [Metamon's attention model](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/il/model.py) and [AMAGO integration](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/rl/metamon_to_amago.py), while preserving Stockfish Homonym's encoder and action interfaces.

For a temporal input `[batch, time, securities, features]`, the cross-sectional blocks process each `(batch, time)` row independently. AMAGO's global temporal Transformer remains responsible for temporal history; no stock-specific memory was added. The actor retains its 129-dimensional continuous action interface and hierarchical cash/equity decoder. It emits a preference per security and is permutation equivariant. The entity-aware critic still receives the decoded portfolio action, shares its pairwise action network across securities, and uses symmetric mean/max pooling, so its value is permutation invariant.

The attention mask is based on active universe membership, not trade eligibility. An active security with an invalid price or temporarily disabled trading can still provide contextual features; price-valid and trade-eligible masks remain explicit token inputs. Padded slots are excluded as keys and their query outputs are zeroed. Empty rows receive one harmless zero key to avoid all-masked softmax NaNs, then all token outputs are zeroed. Unknown identities use the existing unknown-ID embedding. These choices support padding, changing membership, and empty or single-name universes without positional stock slots.

The actor, timestep encoder, and critic each own independent entity encoder parameters; they do not share weights. This matches the prior implementation. The full attention policy has 2,265,356 parameters (1,160,192 trainable), versus 1,863,692 total (959,360 trainable) for the pooled entity baseline, about 21.5% more total parameters. The training objectives, replay, ensemble/target critic handling, optimizer, reward, data, action decoder, exploration, and temporal model were unchanged.

## Controlled experiment

The primary run used AMAGO 3.4.0, seed 7, 20 epochs, four actors, 252 environment steps per actor per epoch, and 16 training batches per epoch. It used the same cached SEC OEF holdings-derived S&P 100 proxy, feature panel, chronological splits, 5 bps base transaction cost, reward, decoder, and exploration setup as the pooled entity-aware critic baseline. The 752-session development-test interval is **2023-12-13 through 2026-12-11**; it had already been examined in earlier experiments and is not a fresh holdout.

### Primary performance

| Strategy | Total return | CAGR | Ann. vol. | Sharpe | Sortino | Max DD | Calmar | Turnover/year | Costs* | Mean exposure | Effective holdings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross-sectional attention actor + critic | 25.74% | 7.98% | 6.81% | 1.16 | 1.70 | -7.75% | 1.03 | 4.02x | 0.0070 | 51.99% | 99.83 |
| Previous entity-aware critic AMAGO | 31.32% | 9.56% | 8.49% | 1.12 | 1.65 | -9.94% | 0.96 | 9.06x | 0.0162 | 61.22% | 99.93 |
| Original entity actor + AMAGO critic | 28.76% | 8.84% | 7.65% | 1.15 | 1.67 | -8.87% | 1.00 | 3.36x | 0.0060 | 58.05% | 99.94 |
| S&P 100 proxy daily equal weight | 54.37% | 15.66% | 13.37% | 1.16 | 1.69 | -15.20% | 1.03 | 3.63x | 0.0073 | 100.00% | — |
| S&P 100 proxy equal-weight buy-and-hold | 54.84% | 15.78% | 12.86% | 1.20 | 1.76 | -15.75% | 1.00 | 0.43x | 0.0007 | 95.04% | — |
| S&P 100 proxy 70/30 | 36.28% | 10.93% | 9.36% | 1.16 | 1.69 | -10.82% | 1.01 | 2.56x | 0.0047 | 70.01% | — |
| OEF buy-and-hold | 62.30% | 17.62% | 16.93% | 1.04 | 1.52 | -19.80% | 0.89 | 0.34x | 0.0005 | — | — |
| SPY buy-and-hold | 57.50% | 16.44% | 16.06% | 1.03 | 1.50 | -18.76% | 0.88 | 0.34x | 0.0005 | — | — |
| Cash | 0.00% | 0.00% | 0.00% | 0.00 | 0.00 | 0.00% | 0.00 | 0.0000 | 0.00% | — |
| Equal weight, exact daily target exposure | 25.61% | 7.94% | 6.82% | 1.15 | 1.68 | -7.75% | 1.02 | 4.16x | 0.0073 | 51.99% | — |
| Equal weight, constant exposure matched ex post | 26.15% | 8.09% | 6.95% | 1.16 | 1.69 | -8.11% | 1.00 | 1.93x | 0.0034 | 51.99% | — |

\* Costs are the cumulative transaction-cost fraction of initial capital in the backtest records. The exact daily benchmark uses the policy's decision-date target exposure each day and applies the same environment and cost rules. The constant-exposure equal-weight benchmark uses the test-period average exposure, so it is explicitly ex post. Those two benchmarks isolate stock allocation from exposure timing.

Attention's cumulative return exceeded exact daily exposure-matched equal weight by **0.127 percentage points** in seed 7. Paired daily arithmetic return difference was 0.0133 bp/day (HAC 95% interval -0.0126 to +0.0393 bp; t=1.01). A 20-session moving-block bootstrap gave cumulative relative return +0.101% with 95% interval -0.099% to +0.299%. This is indistinguishable from no stock-selection effect. Against constant exposure-matched equal weight, attention trailed by 0.325 percentage points; the 95% bootstrap interval was -1.50% to +0.73%.

### Five matched seeds

Seeds 7–11 used the same 20-epoch protocol for the pooled entity critic and full attention model. Seed 7 is the primary comparison; seeds 8–11 were additional development replications. Summary (mean ± sample SD):

| Model | Return | Sharpe | Return over its own exact-exposure equal weight | Mean exposure | Annual turnover |
|---|---:|---:|---:|---:|---:|
| Pooled entity critic | 25.60% ± 4.64 pp | 1.118 ± 0.017 | +0.0145 ± 0.0390 pp | 52.22% | 6.02x |
| Cross-sectional attention | 26.61% ± 4.74 pp | 1.142 ± 0.020 | +0.0349 ± 0.0699 pp | 55.00% | 4.94x |

The paired difference between models in their stock-selection deltas was +0.0204 percentage points on average (SD 0.0708 pp across five seeds; approximate 95% t interval -0.067 to +0.108 pp). Attention's mean total return was 1.01 pp higher, but average exposure also differed by 2.78 pp and the attention runs' exact-exposure equal-weight returns differed accordingly. The paired selection comparison is the relevant measure, and it shows no detectable benefit. Seed-level outcomes and daily returns are in `matched_seed_sweep/seed_metrics.csv` and `matched_seed_sweep/paired_seed_daily_returns.csv`.

### Exposure and allocation behavior

In the primary attention run, mean market exposure was **51.99%** (SD 2.69 percentage points), ranging from 43.84% to 60.42%. Exposure was below 25% on 0% of days, below 50% on 19.02% of days, and below 75% and 99% on 100% of days. Mean cash was 48.01%. Mean HHI was 0.01002 and the effective number of positions was 99.83, consistent with almost equal weights across the roughly 100 active stocks. Per-security mean and standard deviation of weights are recorded for every identity in `stock_weight_statistics.csv`.

The untrained policy's test return was 27.84% (diagnostic only); the trained primary policy returned 25.74%. Validation return was 18.68% with Sharpe 0.74, versus test Sharpe 1.16. Training and evaluation records include the initial, validation, and deterministic-test actions. `raw_exposure_actions.json` preserves the raw AMAGO exposure coordinate mapped into [0,1] during training exploration, validation, and deterministic test evaluation. Those actions should not be interpreted independently of the decoder and evolving state.

At 5, 10, and 25 bps transaction costs, total return was 25.74%, 24.99%, and 22.77%, respectively; the 25 bps Sharpe was 1.04. Costs matter, and this strategy's small selection delta is not robust enough to offset the simulator's other sources of uncertainty.

## Does attention learn useful relationships?

The loaded temporal policy preserved economic allocations under a simultaneous permutation of security slots and corresponding actions: maximum stock-weight absolute error was 4.6e-10 and cash-weight error was 1.0e-8. The architecture test also changes one active token and verifies another token can change, while changing padded features leaves active tokens unchanged. This confirms that cross-security interaction exists in the forward path.

Observed attention, however, remained nearly uniform across 21 sampled test states: normalized entropy 0.985, average top-five mass 9.64%, and average self-attention mass 1.00%. Pairwise Jensen–Shannon divergence among heads was only 0.0348 nats. Post-hoc same-sector non-self attention mass was 2.078%, essentially the 2.068% uniform expectation. Sector labels were used only for this analysis, not as training features. These weights are descriptive; they do not establish causal reasoning or investment knowledge.

The critic scenario diagnostic evaluated seven portfolios on each of 25 states. Within-state Spearman correlation between Q and next-session reward averaged -0.06 (median -0.036), indicating weak near-term ranking in this probe. The actor and all-cash candidates received the highest mean Q values, while the concentrated momentum portfolio had the highest realized next-session reward but the lowest mean Q. The short probe is noisy, but it does not support the claim that attention made the critic more discriminating.

Disabling attention only at inference on the trained checkpoint changed return from 25.74% to 24.74%. This is a sensitivity diagnostic, not a retrained no-attention control; the altered representations can be out of distribution. It cannot establish the causal contribution of attention.

## Computation

The attention model trained for 141 seconds and completed training plus evaluation in 177 seconds on an NVIDIA RTX 5070. It processed 20,160 environment interactions (142.8 interactions/second) and 320 optimizer updates (2.27 updates/second). Peak allocated GPU memory was 5.20 GB; peak process RSS was 3.73 GB. The prior pooled entity run reported 126.6 seconds for training plus initial/final evaluation, so this attention run took about 11% longer in this environment.

The standalone encoder microbenchmark measured 0.61–0.63 ms for the pooled encoder and 1.32–1.56 ms for cross-sectional attention at 32–128 securities, rising to 1.35 ms at 512 securities. Peak allocated encoder memory at 512 securities was 29.2 MB for attention versus 20.1 MB for pooling. These small-batch timings are launch-overhead dominated and did not resolve quadratic latency growth; the attention operation itself still has quadratic pairwise interactions in security count. Full results are in `encoder_scaling.csv`. A 60-call deterministic-policy latency sample had median 12.2 ms and p95 24.7 ms.

## Verification and artifacts

The implementation tests cover actor permutation equivariance, critic and market-summary invariance, padding and mask handling, empty/single/variable universes, active-but-untradeable tokens, cross-security interaction, temporal isolation, and finite gradients. The complete loaded policy's allocation permutation check passed. The legacy pooled encoder remains the default when `cross_attention=False`; its prior entity-critic checkpoint loaded strictly. See the final test output summarized alongside the repository change.

The first primary training process used AMAGO's base experiment class and therefore did not persist per-update diagnostics. A logging-only seed-7 reproduction enabled a thin hook that records metrics returned by the same AMAGO `train_step`; it produced 320 rows in `critic_training_diagnostics.csv`. Its test return was 25.728%, 0.009 percentage points below the original primary run (25.737%). The primary checkpoint and primary daily actions remain unchanged. The reproduction metadata is in `diagnostic_reproduction.json`. AMAGO only returned some ensemble and gradient fields at its logging intervals; absent values in those columns are not imputed.

The experiment directory contains the policy checkpoint and state dict, daily portfolio and raw action files, initial and validation behavior, fee sensitivity, per-stock weights, paired uncertainty estimates, training diagnostics, attention maps and summaries, critic scenarios, compute measurements, benchmarks, and plots: `cumulative_value.png`, `daily_exposure.png`, `stock_cash_allocations.png`, `concentration.png`, `drawdown.png`, and `attention_patterns.png`. Configuration is in `model_config.json`.

## Limits and conclusion

The historical roster is reconstructed from quarterly SEC OEF holdings rather than official point-in-time S&P 100 constituents. The price panel has incomplete coverage; missing-price liquidations/writeoffs may distort results. Holdings publication timing, survivorship, corporate-action adjustments, and idealized same-close execution remain limitations. Cash earns no interest. These findings use a previously examined development interval and only five seeds. No brokerage connection, live trading, or deployment was performed.

**Conclusion:** Cross-sectional attention is implemented correctly and lets active securities condition one another. In this controlled comparison, it did not move the policy beyond near-equal weighting or produce a measurable net stock-selection advantage after costs. The five-seed paired stock-selection difference is effectively zero, while attention adds about 21.5% parameters and measured training cost. This result does not justify the extra complexity on financial grounds. A parameter-matched control or actor-only attention variant could isolate capacity and actor-versus-critic contributions in future work, but the current evidence does not show an economic gain from full attention.
