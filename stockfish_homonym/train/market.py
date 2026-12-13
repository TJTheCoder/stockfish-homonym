"""Train and evaluate an AMAGO sequence policy on real daily stock history."""

from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path

import amago
import numpy as np
import pandas as pd
import torch
from amago import cli_utils
from amago.nets.transformer import VanillaAttention
from amago.envs import AMAGOEnv
from amago.loading import DiskTrajDataset

from stockfish_homonym.backtest import (
    benchmark_spy,
    buy_and_hold,
    chronological_split,
    performance_metrics,
    run_target_exposures,
    spy_trend_filter,
)
from stockfish_homonym.data import DEFAULT_SYMBOLS, load_prices
from stockfish_homonym.env.market_env import DailyStockEnv


def parse_args():
    p = argparse.ArgumentParser(description="Train AMAGO on daily stock history and run an out-of-sample backtest.")
    p.add_argument("--data", default="data/daily_adjusted_close.csv")
    p.add_argument("--output", default="artifacts/market_amago_costed")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--refresh-data", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=252)
    p.add_argument("--batches-per-epoch", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=252)
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--evaluate-only", action="store_true", help="Backtest the latest saved AMAGO policy without training it again.")
    return p.parse_args()


class PolicyRunner:
    """Run a loaded AMAGO policy through AMAGO's official environment adapter."""

    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.hidden = policy.init_hidden_state(1, device)
        self.last_action = np.zeros((1, 5), dtype=np.uint8)
        self.last_reward = 0.0
        self.time_idx = 0

    def reset(self):
        self.hidden = self.policy.init_hidden_state(1, self.device)
        self.last_action.fill(0)
        self.last_reward = 0.0
        self.time_idx = 0

    @torch.no_grad()
    def __call__(self, observation: np.ndarray) -> int:
        obs = {"observation": torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, 1, -1)}
        rl2 = np.concatenate([[self.last_reward], self.last_action[0].astype(np.float32)])[None, None, :]
        rl2_t = torch.as_tensor(rl2, dtype=torch.float32, device=self.device)
        times = torch.tensor([[[self.time_idx]]], dtype=torch.long, device=self.device)
        action, self.hidden = self.policy.get_actions(obs, rl2_t, times, self.hidden, sample=False)
        self.time_idx += 1
        return int(action.squeeze().item())

    def record(self, action: int, reward: float):
        self.last_action.fill(0)
        self.last_action[0, action] = 1
        self.last_reward = float(reward)


def policy_test_backtest(experiment, prices, symbols, start, stop, fee_bps):
    model = experiment.accelerator.unwrap_model(experiment.policy)
    model.eval()
    runner = PolicyRunner(model, experiment.DEVICE)
    env = AMAGOEnv(
        DailyStockEnv(prices, symbols=symbols, start_index=start, stop_index=stop,
                      episode_steps=stop - start, fee_bps=fee_bps),
        env_name="DailyStocksTest",
    )
    timestep, _ = env.reset(seed=7, options={"start_index": start})
    runner.reset()
    rows = []
    done = False
    while not done:
        obs = timestep.obs["observation"][0]
        action = runner(obs)
        timestep, reward, terminated, truncated, info = env.step(np.asarray([action], dtype=np.int64))
        runner.record(action, float(np.asarray(reward).reshape(-1)[0]))
        rows.append(info)
        done = bool(np.asarray(terminated).reshape(-1)[0] or np.asarray(truncated).reshape(-1)[0])
    env.close()
    return pd.DataFrame(rows).set_index("date")


def _make_experiment(args, prices, split, symbols):
    train_env = [
        lambda i=i: AMAGOEnv(
            DailyStockEnv(prices, symbols=symbols, start_index=0,
                          stop_index=split.train_end, episode_steps=args.episode_steps,
                          fee_bps=args.fee_bps, seed=args.seed + i),
            env_name="DailyStocksTrain",
        )
        for i in range(args.actors)
    ]
    val_env = [
        lambda i=i: AMAGOEnv(
            DailyStockEnv(prices, symbols=symbols, start_index=split.train_end,
                          stop_index=split.validation_end,
                          episode_steps=min(args.episode_steps, split.validation_end - split.train_end),
                          fee_bps=args.fee_bps, seed=args.seed + 10_000 + i),
            env_name="DailyStocksValidation",
        )
        for i in range(args.actors)
    ]
    gin_config = {}
    tstep = cli_utils.switch_tstep_encoder(gin_config, "ff", n_layers=2, d_hidden=128, d_output=64, normalize_inputs=False)
    traj = cli_utils.switch_traj_encoder(gin_config, "transformer", memory_size=128, layers=2, pos_emb="rope")
    # FlashAttention is an optional CUDA extension; AMAGO's native PyTorch path keeps
    # this workflow installable and runnable on a free CPU-only setup.
    gin_config["amago.nets.traj_encoders.TformerTrajEncoder.attention_type"] = VanillaAttention
    agent = cli_utils.switch_agent(gin_config, "agent", reward_multiplier=1.0, gamma=0.99, tau=0.005)
    exploration = cli_utils.switch_exploration(gin_config, "egreedy", eps_start=0.5, eps_end=0.05, steps_anneal=max(1000, args.epochs * args.steps_per_epoch))
    cli_utils.use_config(gin_config)
    output = Path(args.output)
    dataset = DiskTrajDataset(str(output), "amago_daily_stocks", dset_max_size=1000, dset_min_size=0)
    return amago.Experiment(
        run_name="amago_daily_stocks",
        ckpt_base_dir=str(output),
        max_seq_len=min(128, args.episode_steps),
        traj_save_len=args.episode_steps,
        dataset=dataset,
        tstep_encoder_type=tstep,
        traj_encoder_type=traj,
        agent_type=agent,
        make_train_env=train_env,
        make_val_env=val_env,
        parallel_actors=args.actors,
        env_mode="sync",
        exploration_wrapper_type=exploration,
        sample_actions_train=True,
        sample_actions_val=False,
        log_to_wandb=False,
        epochs=args.epochs,
        train_timesteps_per_epoch=args.steps_per_epoch,
        train_batches_per_epoch=args.batches_per_epoch,
        batch_size=4,
        dloader_workers=0,
        val_interval=None,
        ckpt_interval=max(1, args.epochs),
        val_timesteps_per_epoch=args.episode_steps,
        mixed_precision="no",
        verbose=True,
    )


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core", message=r".*env\.env_name.*deprecated.*")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    prices = load_prices(args.data, DEFAULT_SYMBOLS, args.start, args.end, args.refresh_data)
    split = chronological_split(len(prices))
    symbols = tuple(s for s in DEFAULT_SYMBOLS if s != "SPY")
    print(f"Data: {len(prices):,} daily bars, {prices.index[0].date()} to {prices.index[-1].date()}, {', '.join(symbols)} + SPY")
    print(f"Chronological split: train through {prices.index[split.train_end - 1].date()}, validation through {prices.index[split.validation_end - 1].date()}, final test {prices.index[split.validation_end].date()} to {prices.index[-1].date()}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    experiment = _make_experiment(args, prices, split, symbols)
    started = False
    try:
        experiment.start()
        started = True
        if args.evaluate_only:
            checkpoint = output / "amago_daily_stocks" / "ckpts" / "latest" / "policy.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(f"No latest AMAGO policy at {checkpoint}; run training first.")
            experiment.load_checkpoint_from_path(str(checkpoint), is_accelerate_state=False)
        else:
            experiment.learn()
        learned = policy_test_backtest(experiment, prices, symbols, split.validation_end, split.test_end - 1, args.fee_bps)
    finally:
        if started:
            if hasattr(experiment.accelerator, "end_training"):
                experiment.accelerator.end_training()
    start = split.validation_end
    stop = split.test_end - 1
    benchmarks = {
        "AMAGO": learned,
        "EqualWeightBuyHold": buy_and_hold(prices, symbols, start, stop, args.fee_bps),
        "DailyRebalancedEqualWeight": run_target_exposures(
            prices, symbols, start, stop, np.ones(stop - start), args.fee_bps
        ),
        "SPYBuyHold": benchmark_spy(prices, start, stop, args.fee_bps),
        "SPY200DayTrend": spy_trend_filter(prices, symbols, start, stop, args.fee_bps),
        "Cash": pd.DataFrame({"equity": 1.0, "daily_return": 0.0, "turnover": 0.0, "drawdown": 0.0}, index=learned.index),
    }
    learned.to_csv(output / "amago_test_equity.csv")
    metrics = {name: performance_metrics(frame) for name, frame in benchmarks.items()}
    pd.DataFrame(metrics).T.to_csv(output / "metrics.csv")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report = ["# Daily stock backtest", "", f"Test period: {learned.index[0]} through {learned.index[-1]} ({len(learned):,} daily returns).", "", "| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown | Annual turnover |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, values in metrics.items():
        report.append(f"| {name} | {values['total_return_pct']:.2f}% | {values['cagr_pct']:.2f}% | {values['annual_volatility_pct']:.2f}% | {values['sharpe']:.2f} | {values['max_drawdown_pct']:.2f}% | {values['annual_turnover']:.2f}x |")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"Artifacts: {output.resolve()}")


if __name__ == "__main__":
    main()
