"""Controlled original-vs-entity-aware critic experiment on the cached S&P 100 proxy."""
from __future__ import annotations

import json
import random
import resource
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from stockfish_homonym.backtest import chronological_split, performance_metrics
from stockfish_homonym.data_sp100 import load_membership_proxy
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.train.sp100_experiment import (
    OBS_KEYS, SECURITY_CAPACITY, PolicyRunner, TrainingTraceEnv,
    CriticDiagnosticExperiment, _make_experiment, _external_buyhold,
    _benchmark_run, make_security_token_ids, metrics_with_behavior,
    run_policy, weight_statistics,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/sp100_cross_attention_2026-12-13"
ARTIFACTS = ROOT / "artifacts/sp100_cross_attention_2026-12-13"


def _get_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--membership-cache", default="data/sp100_proxy/membership_quarterly.csv")
    p.add_argument("--price-panel", default="data/sp100_proxy/security_price_panel.csv")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--output", default=str(ARTIFACTS))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=252)
    p.add_argument("--batches-per-epoch", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=252)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--critic-kind", choices=("entity", "entity_attention"), default="entity_attention")
    return p.parse_args()


def _exposure_benchmark(prices, membership, token_ids, start, stop, args, exposure_by_date):
    env = DynamicSP100Env(prices, membership, train_end=chronological_split(len(prices)).train_end,
                          capacity=SECURITY_CAPACITY, start_index=start, stop_index=stop,
                          episode_steps=stop-start, fee_bps=args.fee_bps,
                          security_token_ids=token_ids, seed=args.seed)
    obs, _ = env.reset(seed=args.seed, options={"start_index": start})
    rows, done = [], False
    while not done:
        eligible = obs["trade_eligible_mask"].astype(bool)
        date = pd.Timestamp(prices.index[env._index])
        exposure = float(np.clip(exposure_by_date(date), 0.0, 1.0))
        action = np.zeros(SECURITY_CAPACITY + 1, np.float32)
        action[0] = 1.0 - exposure
        action[1:][eligible] = exposure
        obs, _, terminal, truncated, info = env.step(action)
        rows.append(info); done = terminal or truncated
    env.close()
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame


def _extended_metrics(frame):
    m = metrics_with_behavior(frame)
    rets = frame.daily_return.astype(float)
    downside = np.sqrt(np.mean(np.minimum(rets.to_numpy(), 0.0) ** 2)) * np.sqrt(252)
    m["sortino"] = float(rets.mean() * 252 / downside) if downside > 0 else 0.0
    m["calmar"] = float(m["cagr_pct"] / abs(m["max_drawdown_pct"])) if m["max_drawdown_pct"] < 0 else 0.0
    m["worst_day_pct"] = float(rets.min() * 100.0)
    monthly = (1.0 + rets).resample("ME").prod() - 1.0
    m["worst_month_pct"] = float(monthly.min() * 100.0)
    m["exposure_mean"] = float(frame.exposure.mean()) if "exposure" in frame else np.nan
    m["exposure_std"] = float(frame.exposure.std(ddof=1)) if "exposure" in frame else np.nan
    m["turnover_annual"] = float(m.get("annual_turnover", np.nan))
    return m


def _paired_daily_inference(policy, benchmark, *, label, seed=611, block_len=20, draws=3000):
    """Paired daily arithmetic HAC and moving-block-bootstrap relative return."""
    pair = pd.concat((policy.daily_return.rename("policy"), benchmark.daily_return.rename("benchmark")), axis=1).dropna()
    diff = pair.policy.to_numpy(dtype=float) - pair.benchmark.to_numpy(dtype=float)
    log_diff = np.log1p(pair.policy.to_numpy(dtype=float)) - np.log1p(pair.benchmark.to_numpy(dtype=float))
    n = len(diff)
    centered = diff - diff.mean()
    lag_max = min(block_len, n - 1)
    long_run = float(np.dot(centered, centered) / n)
    for lag in range(1, lag_max + 1):
        gamma = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run += 2.0 * (1.0 - lag / (lag_max + 1)) * gamma
    se = np.sqrt(max(0.0, long_run) / n)
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block_len))
    boot = np.empty(draws, dtype=float)
    for i in range(draws):
        starts = rng.integers(0, n - block_len + 1, size=nblocks)
        sampled = np.concatenate([log_diff[s:s+block_len] for s in starts])[:n]
        boot[i] = np.expm1(sampled.sum()) * 100.0
    return {
        "benchmark": label, "paired_days": n, "block_length_sessions": block_len,
        "mean_daily_arithmetic_return_difference_bp": float(diff.mean() * 10_000),
        "hac_95pct_ci_mean_daily_difference_bp": [float((diff.mean()-1.96*se)*10_000), float((diff.mean()+1.96*se)*10_000)],
        "hac_t_statistic_mean_daily_difference": float(diff.mean()/se) if se > 0 else None,
        "cumulative_relative_return_pct": float(np.expm1(log_diff.sum())*100),
        "moving_block_bootstrap_95pct_ci_cumulative_relative_pct": [float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))],
        "bootstrap_probability_relative_return_positive": float((boot>0).mean()),
    }, pair.assign(arithmetic_return_difference=diff, log_relative_return=log_diff).rename_axis("date")


def _plots(frames, agent, out):
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, frame in frames.items(): ax.plot(frame.index, frame.equity, label=name)
    ax.set(title="S&P 100 proxy: critic comparison", ylabel="Equity (initial=1)"); ax.grid(alpha=.25); ax.legend(ncol=2)
    fig.tight_layout(); fig.savefig(out / "cumulative_value.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(agent.index, agent.exposure)
    ax.set(title="Daily market exposure", ylim=(0,1), ylabel="Equity fraction"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out / "daily_exposure.png", dpi=150); plt.close(fig)
    holdings=[json.loads(x) for x in agent.realized_weights_json]
    mean_weights={}
    for h in holdings:
        for sid,w in h.items(): mean_weights[sid]=mean_weights.get(sid,0.0)+float(w)/len(holdings)
    selected=[sid for sid,_ in sorted(mean_weights.items(),key=lambda z:z[1],reverse=True)[:10]]
    allocation=np.zeros((len(agent),len(selected)+2),dtype=float)
    for i,h in enumerate(holdings):
        for j,sid in enumerate(selected): allocation[i,j]=float(h.get(sid,0.0))
        allocation[i,-2]=max(0.0,sum(map(float,h.values()))-allocation[i,:-2].sum())
        allocation[i,-1]=float(agent.cash_weight.iloc[i])
    fig, ax = plt.subplots(figsize=(12, 5))
    labels=[f"Security {sid[:8]}" for sid in selected]+["Other equities","Cash"]
    ax.stackplot(agent.index, allocation.T, labels=labels, alpha=.85)
    ax.set(title="Cross-sectional attention model portfolio allocations", ylim=(0,1), ylabel="Portfolio fraction"); ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=7)
    fig.tight_layout(); fig.savefig(out / "stock_cash_allocations.png", dpi=150); plt.close(fig)
    hhi=[]; effective=[]
    for h in holdings:
        x=np.asarray(list(h.values()),dtype=float); total=x.sum()
        x=x/total if total>0 else x
        concentration=float(np.square(x).sum()) if total>0 else 0.0
        hhi.append(concentration); effective.append(1.0/concentration if concentration>0 else 0.0)
    fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(agent.index,hhi,label="Stock HHI",color="tab:purple")
    ax2=ax.twinx(); ax2.plot(agent.index,effective,label="Effective stocks",color="tab:green",alpha=.8)
    ax.set(title="Portfolio stock concentration",ylabel="HHI"); ax2.set_ylabel("Effective number of holdings")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/"concentration.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, frame in frames.items(): ax.plot(frame.index, frame.drawdown, label=name)
    ax.set(title="Drawdown", ylabel="Drawdown"); ax.grid(alpha=.25); ax.legend(ncol=2)
    fig.tight_layout(); fig.savefig(out / "drawdown.png", dpi=150); plt.close(fig)


def main():
    args = _get_args()
    configure_torch_gpu_budget()
    out, artifacts = Path(args.results), Path(args.output)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"Refusing to overwrite {out}")
    if artifacts.exists() and any(artifacts.iterdir()): raise FileExistsError(f"Refusing to overwrite {artifacts}")
    out.mkdir(parents=True, exist_ok=True); artifacts.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    prices = pd.read_csv(args.price_panel, index_col=0, parse_dates=True)
    membership, manifest = load_membership_proxy(args.membership_cache)
    split = chronological_split(len(prices))
    token_ids = make_security_token_ids(membership, prices.index, split.train_end)
    args.start, args.end = str(prices.index[0].date()), str((prices.index[-1] + pd.Timedelta(days=1)).date())
    args.refresh_membership = args.refresh_prices = False
    manifest["price_source"] = "Previously cached Yahoo adjusted daily close panel, reused without refresh"
    manifest.update({"price_rows": len(prices), "first_date": str(prices.index[0].date()), "last_date": str(prices.index[-1].date()),
                     "comparison_seed": args.seed, "critic": args.critic_kind})
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    test_start, test_stop = split.validation_end - 1, split.test_end - 1
    print(f"Cached panel {prices.index[0].date()}–{prices.index[-1].date()} ({len(prices):,} bars); test {prices.index[split.validation_end].date()}–{prices.index[-1].date()}")

    TrainingTraceEnv.episode_rows.clear(); TrainingTraceEnv.action_rows.clear()
    CriticDiagnosticExperiment.diagnostic_rows.clear()
    exp = _make_experiment(args, prices, membership, split, token_ids, artifacts, critic_kind=args.critic_kind)
    start_t = time.perf_counter(); started = False
    train_seconds = 0.0
    gpu_peak_bytes = None
    try:
        exp.start(); started = True
        initial_val = run_policy(exp, prices, membership, token_ids, split.train_end-1, split.validation_end-1, args)
        initial_test = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args)
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(exp.DEVICE)
        train_started = time.perf_counter()
        exp.learn()
        train_seconds = time.perf_counter() - train_started
        if torch.cuda.is_available(): gpu_peak_bytes = int(torch.cuda.max_memory_allocated(exp.DEVICE))
        ckpt = artifacts / "rl_sp100_entity" / "ckpts/latest/policy.pt"
        exp.load_checkpoint_from_path(str(ckpt), is_accelerate_state=False)
        import shutil
        shutil.copy2(ckpt, out / "rl_policy.pt")
        validation = run_policy(exp, prices, membership, token_ids, split.train_end-1, split.validation_end-1, args)
        agent = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args)
        torch.save(exp.accelerator.unwrap_model(exp.policy).state_dict(), out / "policy_state_dict.pt")
    finally:
        if started and hasattr(exp.accelerator, "end_training"): exp.accelerator.end_training()
    elapsed = time.perf_counter()-start_t

    # Reuse original-run daily frames as direct same-split reference.
    previous_dir = ROOT / "results/sp100_entity_critic_2026-12-13"
    original = pd.read_csv(previous_dir / "test_daily_actions.csv", index_col=0, parse_dates=True)
    original = original.loc[agent.index]
    orig_metrics_df = pd.read_csv(previous_dir / "metrics.csv", index_col=0)
    original_actor_dir = ROOT / "results/sp100_entity_rl_2026-12-13"
    original_actor = pd.read_csv(original_actor_dir / "test_daily_actions.csv",
                                 index_col=0, parse_dates=True).loc[agent.index]
    policy_label = "Cross-sectional attention actor + critic" if args.critic_kind == "entity_attention" else "Entity-aware critic Stockfish RL"
    frames = {policy_label: agent, "Previous Stockfish RL critic": original,
              "Original entity actor and Stockfish RL critic": original_actor}
    benchmarks = {}
    for name, policy in (("S100EqualWeightDaily", "S100EqualWeightDaily"),
                         ("S100EqualWeightBuyHold", "S100EqualWeightBuyHold"),
                         ("S100EqualWeight70Cash", "S100EqualWeight70Cash"), ("Cash", "Cash")):
        benchmarks[name] = _benchmark_run(prices, membership, token_ids, test_start, test_stop, args, policy)
    benchmarks["OEF_S100_ETF_Proxy"] = _external_buyhold(prices.OEF, agent.index[0], agent.index[-1], args.fee_bps)
    benchmarks["SPYBuyHold"] = _external_buyhold(prices.SPY, agent.index[0], agent.index[-1], args.fee_bps)
    matched = float(agent.target_exposure.mean())
    benchmarks["EqualWeight_ConstantExposureMatched_ExPost"] = _exposure_benchmark(
        prices, membership, token_ids, test_start, test_stop, args, lambda date: matched)
    # The benchmark decision is made on the current session, matching the
    # agent's target exposure indexed by its decision_date (not later realized
    # exposure after that session's price move).
    exposure_map = dict(zip(pd.to_datetime(agent.decision_date), agent.target_exposure))
    benchmarks["EqualWeight_ExactDailyExposure"] = _exposure_benchmark(
        prices, membership, token_ids, test_start, test_stop, args, lambda date: exposure_map.get(date, matched))
    frames.update(benchmarks)
    for name, frame in frames.items(): frame.to_csv(out / f"{name.lower()}_daily.csv")
    agent.to_csv(out / "test_daily_actions.csv"); validation.to_csv(out / "validation_daily_actions.csv")
    initial_test.to_csv(out / "initial_policy_test_daily_actions.csv")
    pd.DataFrame(TrainingTraceEnv.episode_rows).to_csv(out / "training_episode_performance.csv", index=False)
    pd.DataFrame(TrainingTraceEnv.action_rows).to_csv(out / "training_exploration_actions.csv", index=False)
    pd.DataFrame(CriticDiagnosticExperiment.diagnostic_rows).to_csv(out / "critic_training_diagnostics.csv", index=False)
    weight_statistics(agent, membership).to_csv(out / "stock_weight_statistics.csv", index=False)

    metrics = {name: _extended_metrics(frame) for name, frame in frames.items()}
    metrics["Previous Stockfish RL critic"] = orig_metrics_df.iloc[0].to_dict() | metrics["Previous Stockfish RL critic"]
    original_actor_metrics = pd.read_csv(original_actor_dir / "test_metrics.csv", index_col=0)
    metrics["Original entity actor and Stockfish RL critic"] = original_actor_metrics.iloc[0].to_dict() | metrics["Original entity actor and Stockfish RL critic"]
    pd.DataFrame(metrics).T.to_csv(out / "metrics.csv")
    paired_results = {}
    paired_daily = {}
    for label in ("EqualWeight_ExactDailyExposure", "EqualWeight_ConstantExposureMatched_ExPost", "Previous Stockfish RL critic"):
        paired_results[label], paired_daily[label] = _paired_daily_inference(agent, frames[label], label=label)
        paired_daily[label].to_csv(out / f"paired_daily_difference_{label.lower()}.csv")
    (out / "paired_return_uncertainty.json").write_text(json.dumps(paired_results,indent=2)+"\n")
    # Fee sensitivity evaluates the same deterministic actor and actions under alternative costs.
    cost_rows = []
    for bps in (5.0, 10.0, 25.0):
        args.fee_bps = bps
        f = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args)
        cost_rows.append({"fee_bps": bps, **_extended_metrics(f)})
        f.to_csv(out / f"test_daily_actions_{int(bps)}bps.csv")
    args.fee_bps = 5.0
    pd.DataFrame(cost_rows).to_csv(out / "fee_sensitivity.csv", index=False)
    val_summary = {"initial_test": _extended_metrics(initial_test), "validation": _extended_metrics(validation),
                   "final_test": metrics[policy_label], "train_episode_count": len(TrainingTraceEnv.episode_rows),
                   "elapsed_seconds_including_evaluation": elapsed}
    (out / "behavior_summary.json").write_text(json.dumps(val_summary, indent=2, default=float)+"\n")
    model = exp.accelerator.unwrap_model(exp.policy)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    trainable_parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    peak_cpu_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    compute = {
        "total_parameters": parameter_count,
        "trainable_parameters": trainable_parameter_count,
        "training_seconds": train_seconds,
        "total_elapsed_including_evaluation_seconds": elapsed,
        "environment_interactions": int(args.epochs * args.actors * args.steps_per_epoch),
        "environment_interactions_per_training_second": (args.epochs * args.actors * args.steps_per_epoch) / train_seconds if train_seconds else None,
        "training_updates": int(args.epochs * args.batches_per_epoch),
        "training_updates_per_second": (args.epochs * args.batches_per_epoch) / train_seconds if train_seconds else None,
        "peak_cuda_allocated_bytes_during_training": gpu_peak_bytes,
        "peak_process_rss_bytes": peak_cpu_bytes,
        "device": torch.cuda.get_device_name(exp.DEVICE) if torch.cuda.is_available() else "CPU",
    }
    (out / "compute_performance.json").write_text(json.dumps(compute, indent=2)+"\n")
    action_summary = {
        "train_exploration_box_exposure": np.asarray([r["raw_exposure_action_box"] for r in TrainingTraceEnv.action_rows]).tolist(),
        "validation_box_exposure": ((np.asarray([json.loads(x)[0] for x in validation.raw_rl_action_json])+1)/2).tolist(),
        "test_box_exposure": ((np.asarray([json.loads(x)[0] for x in agent.raw_rl_action_json])+1)/2).tolist(),
    }
    (out / "raw_exposure_actions.json").write_text(json.dumps(action_summary)+"\n")
    _plots(frames, agent, out)

    results = pd.DataFrame(metrics).T
    def pct(n): return f"{n:.2f}%"
    report = [("# Cross-sectional attention Stockfish RL experiment" if args.critic_kind == "entity_attention" else "# Entity-aware Stockfish RL critic comparison"), "",
        "## Protocol and implementation", "",
        f"Stockfish RL 3.4.0, {args.epochs} epochs, {args.actors} actors, {args.steps_per_epoch} interaction steps/epoch, {args.batches_per_epoch} batches/epoch, seed {args.seed}; same cached SEC OEF holdings-derived S&P 100 proxy, price panel, chronological train/validation/test boundaries, entity actor, transformer, reward, hierarchical decoder, and 5 bps base fee as the prior run. The test interval was previously examined and is development data, not an independent holdout.", "",
        "Stockfish RL's default continuous `NCritics` consumes temporal state, gamma encoding, and a fixed-coordinate action vector. It does not receive per-security features or IDs; coordinate-specific MLP weights assign action meaning by slot. Simultaneous security/action permutations therefore have no architectural invariance guarantee, and critic action gradients can favor slot coordinates. Stockfish RL's update uses replay actions for TD loss, sampled actor actions for the actor objective, target actor/critics for bootstrapping, REDQ-style ensemble reduction, PopArt, multiple gammas and the same replay masks.", "",
        "The replacement critic decodes policy actions differentiably into actual cash and stock weights using the existing hierarchical cash/equity semantics. It encodes each security from numeric features, identity and masks, shares an action-conditioned pair network across securities, then masked mean/max pools the whole portfolio. It combines those pooled entities with cash, current portfolio state, exposure, turnover, concentration, global features, temporal state and gamma. The custom Agent only extends Stockfish RL's critic call signature to pass aligned observations; replay, losses, targets, discounts, ensemble, PopArt and optimization remain the Stockfish RL 3.4.0 path. Target critic parameters are frozen during actor gradient evaluation.", "",
        "## Performance", "",
        "| Strategy | Return | CAGR | Volatility | Sharpe | Sortino | Max DD | Calmar | Annual turnover | Costs | Mean exposure |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        report.append(f"| {name} | {pct(m.get('total_return_pct', np.nan))} | {pct(m.get('cagr_pct', np.nan))} | {pct(m.get('annual_volatility_pct', np.nan))} | {m.get('sharpe', np.nan):.2f} | {m.get('sortino', np.nan):.2f} | {pct(m.get('max_drawdown_pct', np.nan))} | {m.get('calmar', np.nan):.2f} | {m.get('annual_turnover', np.nan):.2f}x | {m.get('total_transaction_cost', np.nan):.4f} | {pct(m.get('mean_exposure', np.nan)*100)} |")
    report += ["", "## Learning diagnostics", "",
        f"The untrained policy's test-period simulation returned {val_summary['initial_test']['total_return_pct']:.2f}% (diagnostic only); final returned {metrics[policy_label]['total_return_pct']:.2f}%. Validation return was {val_summary['validation']['total_return_pct']:.2f}%. Training produced {len(TrainingTraceEnv.episode_rows)} episodes and {len(CriticDiagnosticExperiment.diagnostic_rows)} logged update rows. See `critic_training_diagnostics.csv` for actor/critic losses, Q distributions, TD errors, critic disagreement and gradient norms where Stockfish RL reports them.", "",
        f"The exposure-matched equal-weight benchmark uses constant {matched:.2%} equity exposure estimated from this same test interval, so it is explicitly ex-post. Exact daily exposure equal weight reproduces the agent's daily target exposure under the same environment and fee model. These isolate security selection from exposure timing.", "",
        "## Risk, cost, and interpretation", "",
        "`fee_sensitivity.csv` reruns the deterministic actor at 5, 10, and 25 bps. Missing next prices liquidate/write off the affected position; aggregate writeoff amounts are present in daily records. The historical roster is an SEC OEF holdings reconstruction, not verified official S&P 100 membership. Daily Yahoo adjusted prices, stale/missing observations, holdings publication timing, survivorship, corporate action adjustments, and simple close-to-close execution are material limitations. This backtest is simulated and does not establish live trading readiness.", "",
        "This is one seed and one already-inspected test interval; five-seed replication was not run in this primary controlled comparison. Larger action gradients or higher turnover alone are not improvements. The comparison is informative only if results are interpreted alongside costs, risk, exposure-matched benchmarks, validation and critic diagnostics.", "",
        "## Artifacts", "",
        "Daily policy and benchmark actions, validation and initial actions, raw exposure actions, per-stock weights, training episode summaries, per-update diagnostics, fee sensitivity, plots, and checkpoint weights are saved in this directory. Plots: `cumulative_value.png`, `daily_exposure.png`, `stock_cash_allocations.png`, and `drawdown.png`.", ""]
    (out / "report.md").write_text("\n".join(report))
    print(results[["total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "annual_turnover"]].to_string())
    print(f"Training+evaluation finished in {elapsed/60:.1f} minutes; report: {out/'report.md'}")


if __name__ == "__main__": main()
