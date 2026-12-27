"""Controlled seven-action versus eight-action M7 Stockfish RL comparison."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gin
import numpy as np
import pandas as pd
import torch

from stockfish_homonym.backtest import (
    benchmark_spy, buy_and_hold, chronological_split, performance_metrics,
    run_target_exposures, spy_trend_filter,
)
from stockfish_homonym.data import DEFAULT_SYMBOLS, MAGNIFICENT_7, load_prices
from stockfish_homonym.env.baseline_7d import BaselineSevenActionEnv
from stockfish_homonym.train import market
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/daily_adjusted_close.csv")
    parser.add_argument("--output", default="artifacts/magnificent7_exposure8_2026-12-13")
    parser.add_argument("--results", default="results/magnificent7_exposure8_2026-12-13")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--steps-per-epoch", type=int, default=252)
    parser.add_argument("--batches-per-epoch", type=int, default=16)
    parser.add_argument("--episode-steps", type=int, default=252)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--finalize-only", action="store_true", help="Build report and plots from an already completed run without retraining.")
    return parser.parse_args()


def _frame_summary(frame):
    stats = performance_metrics(frame)
    if "reward" in frame:
        stats["mean_daily_reward"] = float(frame.reward.mean())
        stats["summed_reward"] = float(frame.reward.sum())
    return stats


def _draw_plots(frames, learned, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 6))
    for name, frame in frames.items():
        equity = np.r_[1.0, frame.equity.to_numpy()]
        dates = pd.to_datetime(frame.index)
        dates = [dates[0] - pd.Timedelta(days=1), *dates]
        plt.plot(dates, equity, label=name, linewidth=1.6 if name in ("RL8", "RL7Baseline") else 1.0)
    plt.title("M7 portfolio value on the shared test period")
    plt.ylabel("Portfolio value (initial = 1)")
    plt.xlabel("Date")
    plt.grid(alpha=0.25)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(results_dir / "cumulative_portfolio_value.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(learned.index, learned.exposure, color="#2155a3", linewidth=0.8)
    ax.set(title="Daily realized market exposure", ylabel="Stock allocation (%)", xlabel="Date")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "daily_market_exposure.png", dpi=160)
    plt.close(fig)

    cols = [*(f"weight_{s}" for s in MAGNIFICENT_7), "cash_weight"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(learned.index, *(learned[c].clip(lower=0).to_numpy() for c in cols), labels=[*MAGNIFICENT_7, "Cash"], alpha=0.9)
    ax.set(title="Realized stock and cash allocations", ylabel="Portfolio weight", xlabel="Date", ylim=(0, 1.02))
    ax.legend(loc="upper left", ncol=4)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "stock_and_cash_allocations.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    for name, frame in frames.items():
        ax.plot(frame.index, frame.drawdown, label=name, linewidth=1.3 if name.startswith("Stockfish RL") else 0.9)
    ax.set(title="Test-period drawdown", ylabel="Drawdown", xlabel="Date")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(results_dir / "drawdown.png", dpi=160)
    plt.close(fig)


def _baseline_eval(args, prices, split, symbols):
    # The saved seven-action checkpoint keeps its original on-disk location.
    old_output = Path("artifacts/magnificent7_amago")
    checkpoint = old_output / "rl_daily_stocks" / "ckpts" / "latest" / "policy.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Existing seven-dimensional baseline checkpoint missing: {checkpoint}")
    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.output = str(old_output)
    gin.clear_config()
    experiment = market._make_experiment(
        baseline_args, prices, split, symbols, output=old_output,
        action_env_cls=BaselineSevenActionEnv,
    )
    started = False
    try:
        experiment.start()
        started = True
        experiment.load_checkpoint_from_path(str(checkpoint), is_accelerate_state=False)
        val = market.policy_test_backtest(
            experiment, prices, symbols, split.train_end, split.validation_end - 1,
            args.fee_bps, action_env_cls=BaselineSevenActionEnv,
        )
        test = market.policy_test_backtest(
            experiment, prices, symbols, split.validation_end, split.test_end - 1,
            args.fee_bps, action_env_cls=BaselineSevenActionEnv,
        )
        return val, test
    finally:
        if started and hasattr(experiment.accelerator, "end_training"):
            experiment.accelerator.end_training()


def main():
    args = parse_args()
    configure_torch_gpu_budget()
    warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core", message=r".*env\.env_name.*deprecated.*")
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    output = Path(args.output)
    results_dir = Path(args.results)
    if not args.finalize_only and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment artifacts: {output}")
    if not args.finalize_only and results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing results: {results_dir}")
    output.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    prices = load_prices(args.data, DEFAULT_SYMBOLS, args.start, args.end, args.refresh_data)
    split = chronological_split(len(prices))
    symbols = MAGNIFICENT_7
    print(f"Data: {len(prices):,} daily bars, {prices.index[0].date()} through {prices.index[-1].date()}")
    print(f"Split: train through {prices.index[split.train_end - 1].date()}, validation through {prices.index[split.validation_end - 1].date()}, test returns through {prices.index[-1].date()}")

    if args.finalize_only:
        def read_frame(filename, legacy_filename):
            path = results_dir / filename
            if not path.exists():
                path = results_dir / legacy_filename
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
            frame.index.name = "date"
            return frame
        test8 = read_frame("rl8_test_daily_actions.csv", "amago8_test_daily_actions.csv")
        test7 = read_frame("rl7_baseline_test_daily_actions.csv", "amago7_baseline_test_daily_actions.csv")
        val8 = read_frame("rl8_validation_daily_actions.csv", "amago8_validation_daily_actions.csv")
        val7 = read_frame("rl7_baseline_validation_daily_actions.csv", "amago7_baseline_validation_daily_actions.csv")
    else:
        market.AuditEpsilonGreedy.trace_rows.clear()
        market.AuditEpsilonGreedy.next_actor_id = 0
        market.TrainingAuditStockEnv.episode_rows.clear()
        market.TrainingAuditStockEnv.step_rows.clear()
        experiment = market._make_experiment(args, prices, split, symbols,
                                             action_env_cls=market.TrainingAuditStockEnv,
                                             run_name="rl_m7_exposure8")
        started = False
        try:
            experiment.start()
            started = True
            experiment.learn()
            val8 = market.policy_test_backtest(experiment, prices, symbols, split.train_end,
                                               split.validation_end - 1, args.fee_bps)
            test8 = market.policy_test_backtest(experiment, prices, symbols, split.validation_end,
                                                split.test_end - 1, args.fee_bps)
        finally:
            if started and hasattr(experiment.accelerator, "end_training"):
                experiment.accelerator.end_training()
        val7, test7 = _baseline_eval(args, prices, split, symbols)
    start, stop = split.validation_end, split.test_end - 1
    benchmarks = {
        "RL8": test8,
        "RL7Baseline": test7,
        "EqualWeightBuyHold": buy_and_hold(prices, symbols, start, stop, args.fee_bps),
        "DailyRebalancedEqualWeight": run_target_exposures(prices, symbols, start, stop, np.ones(stop - start), args.fee_bps),
        "SPYBuyHold": benchmark_spy(prices, start, stop, args.fee_bps),
        "SPY200DayTrend": spy_trend_filter(prices, symbols, start, stop, args.fee_bps),
        "Cash": pd.DataFrame({"equity": 1.0, "daily_return": 0.0, "turnover": 0.0, "drawdown": 0.0}, index=test8.index),
    }
    if not args.finalize_only:
        test8.to_csv(results_dir / "rl8_test_daily_actions.csv")
        test7.to_csv(results_dir / "rl7_baseline_test_daily_actions.csv")
        val8.to_csv(results_dir / "rl8_validation_daily_actions.csv")
        val7.to_csv(results_dir / "rl7_baseline_validation_daily_actions.csv")
        pd.DataFrame(market.AuditEpsilonGreedy.trace_rows).to_csv(results_dir / "training_policy_and_exploration_actions.csv", index=False)
        pd.DataFrame(market.TrainingAuditStockEnv.step_rows).to_csv(results_dir / "training_exploration_daily_steps.csv", index=False)
        pd.DataFrame(market.TrainingAuditStockEnv.episode_rows).to_csv(results_dir / "training_episode_performance.csv", index=False)

    metrics = {name: performance_metrics(frame) for name, frame in benchmarks.items()}
    val_metrics = {"RL8": _frame_summary(val8), "RL7Baseline": _frame_summary(val7)}
    pd.DataFrame(metrics).T.to_csv(results_dir / "test_metrics.csv")
    pd.DataFrame(val_metrics).T.to_csv(results_dir / "validation_metrics.csv")
    exposure = test8.exposure.astype(float)
    exposure_stats = {
        "mean": float(exposure.mean()), "std": float(exposure.std(ddof=1)),
        "min": float(exposure.min()), "max": float(exposure.max()),
        **{f"days_below_{int(level * 100)}pct": float((exposure < level).mean() * 100.0) for level in (0.25, 0.50, 0.75, 0.99)},
    }
    stock_stats = {s: {"mean_weight_pct": float(test8[f"weight_{s}"].mean() * 100),
                       "std_weight_pct": float(test8[f"weight_{s}"].std(ddof=1) * 100)} for s in symbols}
    train_action_trace = pd.read_csv(results_dir / "training_policy_and_exploration_actions.csv")
    raw_exposure_stats = {
        "training_policy_output_box": {k: float(getattr(train_action_trace.policy_exposure_box, k)()) for k in ("mean", "std", "min", "max")},
        "training_exploration_output_box": {k: float(getattr(train_action_trace.explored_exposure_box, k)()) for k in ("mean", "std", "min", "max")},
        "validation_policy_output_box": {k: float(getattr(val8.agent_action_0_box, k)()) for k in ("mean", "std", "min", "max")},
        "test_policy_output_box": {k: float(getattr(test8.agent_action_0_box, k)()) for k in ("mean", "std", "min", "max")},
        "test_policy_output_normalized": {k: float(getattr(test8.agent_action_0_raw_normalized, k)()) for k in ("mean", "std", "min", "max")},
    }
    train_eps = pd.read_csv(results_dir / "training_episode_performance.csv") if args.finalize_only else pd.DataFrame(market.TrainingAuditStockEnv.episode_rows)
    training_metrics = {
        "completed_episodes": int(len(train_eps)),
        "total_return_pct_mean": float(train_eps.total_return_pct.mean()) if len(train_eps) else None,
        "total_return_pct_std": float(train_eps.total_return_pct.std(ddof=1)) if len(train_eps) > 1 else 0.0,
        "total_return_pct_min": float(train_eps.total_return_pct.min()) if len(train_eps) else None,
        "total_return_pct_max": float(train_eps.total_return_pct.max()) if len(train_eps) else None,
        "summed_log_reward_mean": float(train_eps.summed_log_reward.mean()) if len(train_eps) else None,
    }
    (results_dir / "exposure_and_weight_statistics.json").write_text(json.dumps({"market_exposure": exposure_stats, "stock_weights": stock_stats}, indent=2) + "\n")
    (results_dir / "raw_exposure_action_statistics.json").write_text(json.dumps(raw_exposure_stats, indent=2) + "\n")
    (results_dir / "train_validation_metrics.json").write_text(json.dumps({"training_episodes": training_metrics, "validation": val_metrics}, indent=2) + "\n")
    _draw_plots(benchmarks, test8, results_dir)

    report = [
        "# Controlled Stockfish RL market-exposure experiment", "",
        "**Status:** Eight-dimensional Stockfish RL was trained from scratch and evaluated on the same historical test period used by the seven-dimensional baseline. This is a development comparison, not an independent held-out test.", "",
        "## Protocol", "",
        f"- Data: {len(prices):,} synchronized daily bars, {prices.index[0].date()} through {prices.index[-1].date()}; M7 plus SPY.",
        f"- Split: train through {prices.index[split.train_end - 1].date()}, validation through {prices.index[split.validation_end - 1].date()}, shared test returns {test8.index[0]} through {test8.index[-1]} ({len(test8):,} days).",
        f"- Stockfish RL budget and seed: {args.epochs} epochs, {args.actors} actors, {args.steps_per_epoch} steps per actor per epoch, {args.batches_per_epoch} batches per epoch, seed {args.seed}; 5 bps transaction cost.",
        "- Action: `Box(0, 1, shape=(8,))`; first coordinate is exposure, next seven are relative stock preferences. Stockfish RL's continuous wrapper was verified to map actor `[-1, 1]` outputs back into the environment `[0, 1]` Box.", "",
        "## Shared test-period comparison", "",
        "| Strategy | Total return | CAGR | Annual volatility | Sharpe | Max drawdown | Annual turnover |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in metrics.items():
        report.append(f"| {name} | {values['total_return_pct']:.2f}% | {values['cagr_pct']:.2f}% | {values['annual_volatility_pct']:.2f}% | {values['sharpe']:.2f} | {values['max_drawdown_pct']:.2f}% | {values['annual_turnover']:.2f}x |")
    report += ["", "## Exposure and allocation behavior", "",
               f"Realized exposure mean {exposure_stats['mean']:.3f}, standard deviation {exposure_stats['std']:.3f}, minimum {exposure_stats['min']:.3f}, maximum {exposure_stats['max']:.3f}.",
               "Share of test days below each exposure cutoff: " + ", ".join(f"{level}%: {exposure_stats[f'days_below_{level}pct']:.1f}%" for level in (25, 50, 75, 99)) + ".", "",
               "Exposure action summary (mean / standard deviation / min / max; Box scale [0, 1]):",
               f"- Training policy before exploration: {raw_exposure_stats['training_policy_output_box']['mean']:.3f} / {raw_exposure_stats['training_policy_output_box']['std']:.3f} / {raw_exposure_stats['training_policy_output_box']['min']:.3f} / {raw_exposure_stats['training_policy_output_box']['max']:.3f}.",
               f"- Training after epsilon-greedy exploration: {raw_exposure_stats['training_exploration_output_box']['mean']:.3f} / {raw_exposure_stats['training_exploration_output_box']['std']:.3f} / {raw_exposure_stats['training_exploration_output_box']['min']:.3f} / {raw_exposure_stats['training_exploration_output_box']['max']:.3f}.",
               f"- Deterministic test policy: {raw_exposure_stats['test_policy_output_box']['mean']:.3f} / {raw_exposure_stats['test_policy_output_box']['std']:.3f} / {raw_exposure_stats['test_policy_output_box']['min']:.3f} / {raw_exposure_stats['test_policy_output_box']['max']:.3f} (raw normalized mean {raw_exposure_stats['test_policy_output_normalized']['mean']:.3f}).", "",
               "| Stock | Mean portfolio weight | Standard deviation |", "|---|---:|---:|"]
    for ticker, stats in stock_stats.items():
        report.append(f"| {ticker} | {stats['mean_weight_pct']:.2f}% | {stats['std_weight_pct']:.2f}% |")
    report += ["", "## Training and validation", "",
               f"Training completed {training_metrics['completed_episodes']} episodes; episode total return mean/std/min/max: {training_metrics['total_return_pct_mean']:.2f}% / {training_metrics['total_return_pct_std']:.2f}% / {training_metrics['total_return_pct_min']:.2f}% / {training_metrics['total_return_pct_max']:.2f}%.",
               f"Validation RL8: {val_metrics['RL8']['total_return_pct']:.2f}% total return, Sharpe {val_metrics['RL8']['sharpe']:.2f}, max drawdown {val_metrics['RL8']['max_drawdown_pct']:.2f}%; baseline RL7: {val_metrics['RL7Baseline']['total_return_pct']:.2f}%, Sharpe {val_metrics['RL7Baseline']['sharpe']:.2f}, max drawdown {val_metrics['RL7Baseline']['max_drawdown_pct']:.2f}%.", "",
               "Raw normalized policy and exploration-perturbed actions are recorded by training step. Deterministic validation and test raw outputs and mapped Box actions are in the corresponding daily action CSVs. The Stockfish RL exploration wrapper uses the same epsilon-greedy schedule as the prior run.", "",
               "## Plots", "",
               "- `cumulative_portfolio_value.png`", "- `daily_market_exposure.png`", "- `stock_and_cash_allocations.png`", "- `drawdown.png`", "",
               "## Files", "",
               "All outputs are in this run's isolated results directory; previous experiments were left unchanged. Raw trace files include `training_policy_and_exploration_actions.csv`, `training_exploration_daily_steps.csv`, and deterministic validation/test action CSVs.", "",
               "## Limitations", "",
               "The test range has already been used for the previous 7D experiment and this is a controlled development comparison. Current M7 constituents are applied historically (survivorship bias); the experiment uses adjusted daily prices and omits taxes, spreads beyond the fixed 5 bps fee, market impact, and brokerage fills. It is not a live-trading system."]
    (results_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nArtifacts: {output.resolve()}\nResults: {results_dir.resolve()}")


if __name__ == "__main__":
    main()
