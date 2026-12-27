"""Post-training financial comparison for an overnight historical checkpoint."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from stockfish_homonym.backtest import chronological_split
from stockfish_homonym.train.overnight_research import _load_cached_data
from stockfish_homonym.train.sp100_experiment import (
    _benchmark_run, _external_buyhold, _make_experiment, make_security_token_ids,
    metrics_with_behavior, run_policy,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


def _exposure_equal_policy(schedule, *, constant=None):
    values = np.asarray(schedule, dtype=np.float32) if constant is None else None
    cursor = [0]

    def action(obs):
        eligible = np.asarray(obs["trade_eligible_mask"], dtype=bool)
        exposure = float(np.clip(constant, 0.0, 1.0)) if constant is not None else float(
            np.clip(values[min(cursor[0], len(values) - 1)], 0.0, 1.0)
        )
        cursor[0] += 1
        box = np.zeros(129, dtype=np.float32)
        box[0] = 1.0 - exposure
        box[1:][eligible] = exposure
        return 2.0 * box - 1.0

    return action


def _risk_metrics(frame: pd.DataFrame) -> dict:
    r = frame.daily_return.to_numpy(dtype=float)
    downside = np.minimum(r, 0.0)
    downside_sd = float(np.sqrt(np.mean(np.square(downside))))
    base = metrics_with_behavior(frame)
    base["sortino"] = float(np.mean(r) / downside_sd * np.sqrt(252)) if downside_sd > 0 else 0.0
    base["calmar"] = (base["cagr_pct"] / abs(base["max_drawdown_pct"])
                      if base["max_drawdown_pct"] < 0 else 0.0)
    return base


def _paired_block_bootstrap(agent, benchmark, *, seed=20261214, block=5, reps=5000):
    common = agent.index.intersection(benchmark.index)
    diff = (agent.loc[common, "daily_return"].to_numpy(dtype=float)
            - benchmark.loc[common, "daily_return"].to_numpy(dtype=float))
    if not len(diff):
        raise ValueError("No paired daily returns")
    rng = np.random.default_rng(seed)
    n = len(diff)
    n_blocks = int(np.ceil(n / block))
    means = np.empty(reps, dtype=float)
    for i in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        indexes = np.concatenate([(start + np.arange(block)) % n for start in starts])[:n]
        means[i] = diff[indexes].mean() * 252.0 * 100.0
    return {"paired_observations": int(n), "mean_daily_difference_pct": float(diff.mean() * 100.0),
            "annualized_mean_difference_pct": float(diff.mean() * 252.0 * 100.0),
            "circular_block_sessions": block, "bootstrap_replicates": reps,
            "annualized_difference_95pct_block_bootstrap_pct": [
                float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
            ]}


def evaluate(run_dir: Path, output_dir: Path, architecture: str, epochs: int, seed: int = 7):
    configure_torch_gpu_budget()
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prices, membership, split, token_ids = _load_cached_data()
    args = SimpleNamespace(episode_steps=252, actors=4, fee_bps=5.0, seed=seed, epochs=epochs,
                           steps_per_epoch=252, batches_per_epoch=16, fixed_exploration_steps=5040,
                           exploration_strategy="stockfish_seeded_egreedy", val_interval=10,
                           checkpoint_interval=10, log_interval=16)
    exp = _make_experiment(args, prices, membership, split, token_ids, tempfile.mkdtemp(
        prefix="stockfish_historical_eval_"),
        critic_kind="entity_attention" if architecture == "attention" else "entity")
    started = False
    try:
        exp.start(); started = True
        model = exp.accelerator.unwrap_model(exp.policy)
        checkpoint = run_dir / "checkpoints" / "best_validation_policy.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=exp.DEVICE, weights_only=True), strict=True)
        model.eval()
        test_start, test_stop = split.validation_end - 1, split.test_end - 1
        val_daily = pd.read_csv(run_dir / "validation" / "best_validation_daily.csv.gz", index_col=0)
        constant_validation_exposure = float(val_daily.target_exposure.mean())
        base_daily = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args)
        agent_daily = {}
        metrics = {}
        for fee in (5.0, 10.0, 25.0):
            fee_args = SimpleNamespace(**vars(args)); fee_args.fee_bps = fee
            agent = base_daily if fee == 5.0 else run_policy(
                exp, prices, membership, token_ids, test_start, test_stop, fee_args
            )
            agent_daily[f"Agent_{int(fee)}bps"] = agent
            metrics[f"Agent_{int(fee)}bps"] = _risk_metrics(agent)
            agent.to_csv(output_dir / f"agent_{int(fee)}bps_daily.csv.gz", compression="gzip")
            schedule = agent.target_exposure.to_numpy(dtype=float)
            exact_eq = run_policy(exp, prices, membership, token_ids, test_start, test_stop,
                                  fee_args, action_fn=_exposure_equal_policy(schedule))
            agent_daily[f"ExactExposureEqual_{int(fee)}bps"] = exact_eq
            metrics[f"ExactExposureEqual_{int(fee)}bps"] = _risk_metrics(exact_eq)
            exact_eq.to_csv(output_dir / f"exact_exposure_equal_{int(fee)}bps_daily.csv.gz", compression="gzip")
        val_eq = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args,
                            action_fn=_exposure_equal_policy([], constant=constant_validation_exposure))
        agent_daily["ValidationExposureEqual_5bps"] = val_eq
        metrics["ValidationExposureEqual_5bps"] = _risk_metrics(val_eq)
        val_eq.to_csv(output_dir / "validation_selected_constant_exposure_equal_5bps_daily.csv.gz",
                      compression="gzip")
        # This test-period mean exposure is deliberately ex post and is shown
        # only as a diagnostic reference, never for policy selection.
        ex_post_exposure = float(base_daily.target_exposure.mean())
        ex_post_eq = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args,
                                action_fn=_exposure_equal_policy([], constant=ex_post_exposure))
        agent_daily["ExPostConstantExposureEqual_5bps"] = ex_post_eq
        metrics["ExPostConstantExposureEqual_5bps"] = _risk_metrics(ex_post_eq)
        ex_post_eq.to_csv(output_dir / "ex_post_constant_exposure_equal_5bps_daily.csv.gz",
                          compression="gzip")
        start_date = pd.Timestamp(base_daily.index[0])
        stop_date = pd.Timestamp(base_daily.index[-1])
        for name in ("S100EqualWeightDaily", "S100EqualWeightBuyHold", "S100EqualWeight70Cash", "Cash"):
            frame = _benchmark_run(prices, membership, token_ids, test_start, test_stop, args, name)
            metrics[name] = _risk_metrics(frame); agent_daily[name] = frame
            frame.to_csv(output_dir / f"{name.lower()}_5bps_daily.csv.gz", compression="gzip")
        for name, column in (("OEFBuyHold", "OEF"), ("SPYBuyHold", "SPY")):
            frame = _external_buyhold(prices[column], start_date, stop_date, 5.0)
            frame.index = pd.to_datetime(frame.index)
            metrics[name] = _risk_metrics(frame); agent_daily[name] = frame
            frame.to_csv(output_dir / f"{name.lower()}_5bps_daily.csv.gz", compression="gzip")
        paired = {
            "agent_vs_exact_daily_exposure_equal": _paired_block_bootstrap(
                agent_daily["Agent_5bps"], agent_daily["ExactExposureEqual_5bps"]
            ),
            "agent_vs_validation_exposure_equal": _paired_block_bootstrap(
                agent_daily["Agent_5bps"], agent_daily["ValidationExposureEqual_5bps"]
            ),
            "agent_vs_ex_post_constant_exposure_equal": _paired_block_bootstrap(
                agent_daily["Agent_5bps"], agent_daily["ExPostConstantExposureEqual_5bps"]
            ),
        }
        # Daily rebalanced S&P100 equal-weight contributions are a diagnostic
        # approximation to net stock-selection value at matched exposure.
        paired["net_stock_selection_vs_exact_daily_exposure_equal"] = paired[
            "agent_vs_exact_daily_exposure_equal"
        ]
        pd.DataFrame(metrics).T.to_csv(output_dir / "financial_metrics.csv")
        (output_dir / "paired_block_bootstrap.json").write_text(json.dumps(paired, indent=2) + "\n")
        # Compare stock selection at the predefined training durations while
        # holding each checkpoint's daily exposure path exactly fixed.
        # These development-test diagnostics are descriptive and are never
        # used to select a checkpoint.
        milestone_rows = []
        milestone_dir = output_dir / "training_duration_milestones"
        milestone_dir.mkdir(exist_ok=True)
        selected_epoch = int(json.loads((run_dir / "selected_checkpoint.json").read_text())[
            "selected_completed_epochs"])
        candidates = [(epoch, run_dir / "checkpoints" / f"milestone_epoch_{epoch}.pt")
                      for epoch in (20, 50, 100, 200, 300, 500, 750, 1000)]
        if selected_epoch not in [epoch for epoch, _ in candidates]:
            candidates.append((selected_epoch, checkpoint))
        for epoch, milestone_checkpoint in candidates:
            if not milestone_checkpoint.exists():
                continue
            model.load_state_dict(torch.load(milestone_checkpoint, map_location=exp.DEVICE,
                                             weights_only=True), strict=True)
            policy_daily = run_policy(exp, prices, membership, token_ids, test_start, test_stop, args)
            matched_daily = run_policy(
                exp, prices, membership, token_ids, test_start, test_stop, args,
                action_fn=_exposure_equal_policy(policy_daily.target_exposure.to_numpy(dtype=float)),
            )
            label = f"epoch_{epoch}"
            policy_daily.to_csv(milestone_dir / f"agent_{label}_daily.csv.gz", compression="gzip")
            matched_daily.to_csv(milestone_dir / f"exact_exposure_equal_{label}_daily.csv.gz",
                                 compression="gzip")
            pair = _paired_block_bootstrap(policy_daily, matched_daily)
            milestone_rows.append({"epochs": epoch, "optimizer_updates": epoch * 16,
                                   **{f"agent_{key}": value for key, value in _risk_metrics(policy_daily).items()},
                                   **{f"matched_equal_{key}": value for key, value in _risk_metrics(matched_daily).items()},
                                   "paired_annualized_return_difference_pct": pair["annualized_mean_difference_pct"],
                                   "paired_annualized_difference_95pct_low_pct": pair[
                                       "annualized_difference_95pct_block_bootstrap_pct"][0],
                                   "paired_annualized_difference_95pct_high_pct": pair[
                                       "annualized_difference_95pct_block_bootstrap_pct"][1]})
        pd.DataFrame(milestone_rows).to_csv(milestone_dir / "financial_metrics.csv", index=False)
        summary = {"selected_checkpoint": str(checkpoint), "selection_basis": "validation net log growth",
                   "test_split_is_previously_examined_development_period": True,
                   "constant_exposure_benchmark_mean_from_validation": constant_validation_exposure,
                   "ex_post_constant_exposure_benchmark_mean": ex_post_exposure,
                   "benchmark_fee_bps": 5.0, "fee_sensitivity_bps": [5, 10, 25],
                   "paired_uncertainty": "circular 5-session block bootstrap of paired daily return differences",
                   "metrics": metrics, "paired_block_bootstrap": paired,
                   "training_duration_milestones": str(milestone_dir / "financial_metrics.csv")}
        (output_dir / "financial_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        if started and hasattr(exp.accelerator, "end_training"):
            exp.accelerator.end_training()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--architecture", choices=("pooled", "attention"), required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    evaluate(a.run_dir, a.output_dir, a.architecture, a.epochs, a.seed)


if __name__ == "__main__":
    main()
