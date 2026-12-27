"""Train and evaluate an Stockfish RL sequence policy on real daily stock history."""

from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path

from stockfish_homonym import rl
import gin
import numpy as np
import pandas as pd
import torch
from stockfish_homonym.rl import cli_utils
from stockfish_homonym.rl.nets.transformer import VanillaAttention
from stockfish_homonym.rl.envs import MarketRLWrapper
from stockfish_homonym.rl.loading import DiskTrajDataset
from stockfish_homonym.rl.envs.exploration import EpsilonGreedy, register_exploration

from stockfish_homonym.backtest import (
    benchmark_spy,
    buy_and_hold,
    chronological_split,
    performance_metrics,
    run_target_exposures,
    spy_trend_filter,
)
from stockfish_homonym.data import DEFAULT_SYMBOLS, MAGNIFICENT_7, load_prices
from stockfish_homonym.env.market_env import DailyStockEnv
from stockfish_homonym.env.baseline_7d import BaselineSevenActionEnv


@register_exploration("audit_egreedy")
@gin.configurable
class AuditEpsilonGreedy(EpsilonGreedy):
    """Same epsilon-greedy exploration as Stockfish RL, with action trace collection."""

    trace_rows: list[dict] = []
    next_actor_id = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_actor_id = type(self).next_actor_id
        type(self).next_actor_id += 1

    def action(self, action: np.ndarray) -> np.ndarray:
        raw = np.asarray(action, dtype=np.float32)
        explored = super().action(action)
        explored_batch = np.asarray(explored, dtype=np.float32)
        raw_batch = raw[np.newaxis, :] if raw.ndim == 1 else raw
        out_batch = explored_batch[np.newaxis, :] if explored_batch.ndim == 1 else explored_batch
        for actor, (policy_action, noisy_action) in enumerate(zip(raw_batch, out_batch)):
            self.trace_rows.append({
                "global_step": int(self.global_step),
                "actor": int(self.audit_actor_id + actor),
                "policy_exposure_normalized": float(policy_action[0]),
                "policy_exposure_box": float(np.clip((policy_action[0] + 1.0) / 2.0, 0.0, 1.0)),
                "explored_exposure_normalized": float(noisy_action[0]),
                "explored_exposure_box": float(np.clip((noisy_action[0] + 1.0) / 2.0, 0.0, 1.0)),
                **{f"policy_action_{i}_normalized": float(v) for i, v in enumerate(policy_action)},
                **{f"explored_action_{i}_normalized": float(v) for i, v in enumerate(noisy_action)},
                **{f"explored_action_{i}_box": float(np.clip((v + 1.0) / 2.0, 0.0, 1.0)) for i, v in enumerate(noisy_action)},
            })
        return explored


class TrainingAuditStockEnv(DailyStockEnv):
    """8D training environment that records realized training episode results."""

    episode_rows: list[dict] = []
    step_rows: list[dict] = []

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._audit_start = info["date"]
        self._audit_reward = 0.0
        self._audit_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._audit_reward += float(reward)
        self._audit_steps += 1
        row = dict(info)
        row["reward"] = float(reward)
        row["step"] = self._audit_steps
        type(self).step_rows.append(row)
        if terminated or truncated:
            type(self).episode_rows.append({
                "start_date": self._audit_start,
                "end_date": info["date"],
                "steps": self._audit_steps,
                "summed_log_reward": self._audit_reward,
                "total_return_pct": (float(info["equity"]) - 1.0) * 100.0,
                "final_equity": float(info["equity"]),
            })
        return obs, reward, terminated, truncated, info


def parse_args():
    p = argparse.ArgumentParser(description="Train Stockfish RL on daily stock history and run an out-of-sample backtest.")
    p.add_argument("--data", default="data/daily_adjusted_close.csv")
    p.add_argument("--output", default="artifacts/magnificent7_rl")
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
    p.add_argument("--evaluate-only", action="store_true", help="Backtest the latest saved Stockfish RL policy without training it again.")
    return p.parse_args()


class PolicyRunner:
    """Run a loaded Stockfish RL policy through Stockfish RL's official environment adapter."""

    def __init__(self, policy, device, action_dim: int = 8):
        self.policy = policy
        self.device = device
        self.hidden = policy.init_hidden_state(1, device)
        self.last_action = np.zeros((1, action_dim), dtype=np.float32)
        self.last_reward = 0.0
        self.time_idx = 0

    def reset(self):
        self.hidden = self.policy.init_hidden_state(1, self.device)
        self.last_action.fill(0)
        self.last_reward = 0.0
        self.time_idx = 0

    @torch.no_grad()
    def __call__(self, observation: np.ndarray) -> np.ndarray:
        obs = {"observation": torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, 1, -1)}
        rl2 = np.concatenate([[self.last_reward], self.last_action[0].astype(np.float32)])[None, None, :]
        rl2_t = torch.as_tensor(rl2, dtype=torch.float32, device=self.device)
        times = torch.tensor([[[self.time_idx]]], dtype=torch.long, device=self.device)
        action, self.hidden = self.policy.get_actions(obs, rl2_t, times, self.hidden, sample=False)
        self.time_idx += 1
        return action.squeeze().cpu().numpy().astype(np.float32)

    def record(self, action: np.ndarray, reward: float):
        self.last_action[0] = action
        self.last_reward = float(reward)


def policy_test_backtest(experiment, prices, symbols, start, stop, fee_bps, action_env_cls=DailyStockEnv):
    model = experiment.accelerator.unwrap_model(experiment.policy)
    model.eval()
    action_dim = 8 if issubclass(action_env_cls, DailyStockEnv) else 7
    runner = PolicyRunner(model, experiment.DEVICE, action_dim=action_dim)
    env = MarketRLWrapper(
        action_env_cls(prices, symbols=symbols, start_index=start, stop_index=stop,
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
        timestep, reward, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
        runner.record(action, float(np.asarray(reward).reshape(-1)[0]))
        row = dict(info)
        for i, raw_value in enumerate(np.asarray(action).reshape(-1)):
            row[f"agent_action_{i}_raw_normalized"] = float(raw_value)
            row[f"agent_action_{i}_box"] = float(np.clip((raw_value + 1.0) / 2.0, 0.0, 1.0))
        rows.append(row)
        done = bool(np.asarray(terminated).reshape(-1)[0] or np.asarray(truncated).reshape(-1)[0])
    env.close()
    return pd.DataFrame(rows).set_index("date")


def _make_experiment(args, prices, split, symbols, *, output=None, action_env_cls=DailyStockEnv, run_name="rl_daily_stocks"):
    output = Path(output or args.output)
    train_env = [
        lambda i=i: MarketRLWrapper(
            action_env_cls(prices, symbols=symbols, start_index=0,
                          stop_index=split.train_end, episode_steps=args.episode_steps,
                          fee_bps=args.fee_bps, seed=args.seed + i),
            env_name="DailyStocksTrain",
        )
        for i in range(args.actors)
    ]
    val_env = [
        lambda i=i: MarketRLWrapper(
            action_env_cls(prices, symbols=symbols, start_index=split.train_end,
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
    # FlashAttention is an optional CUDA extension; Stockfish RL's native PyTorch path keeps
    # this workflow installable and runnable on a free CPU-only setup.
    gin_config["stockfish_homonym.rl.nets.traj_encoders.TformerTrajEncoder.attention_type"] = VanillaAttention
    agent = cli_utils.switch_agent(gin_config, "agent", reward_multiplier=1.0, gamma=0.99, tau=0.005)
    exploration_name = "audit_egreedy" if issubclass(action_env_cls, DailyStockEnv) else "egreedy"
    exploration = cli_utils.switch_exploration(gin_config, exploration_name, eps_start=0.5, eps_end=0.05, steps_anneal=max(1000, args.epochs * args.steps_per_epoch))
    cli_utils.use_config(gin_config)
    dataset = DiskTrajDataset(str(output), "rl_daily_stocks", dset_max_size=1000, dset_min_size=0)
    return rl.Experiment(
        run_name=run_name,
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
    from stockfish_homonym.train.exposure_comparison import main as controlled_experiment_main
    controlled_experiment_main()


if __name__ == "__main__":
    main()
