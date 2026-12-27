"""End-to-end Stockfish RL 3.4.0 native MultiBinary support smoke test.

Runs small, known-optimal tasks at 4 and 16 binary dimensions. Stockfish RL itself
collects trajectories, writes replay, performs critic/actor updates, validates,
and saves checkpoints. It is intentionally small enough to run on CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stockfish_homonym import rl
import gin
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stockfish_homonym.rl import cli_utils
from stockfish_homonym.rl.envs import MarketRLWrapper
from stockfish_homonym.rl.loading import DiskTrajDataset
from stockfish_homonym.rl.nets.actor_critic import Actor
from stockfish_homonym.rl.nets.policy_dists import Multibinary
from stockfish_homonym.rl.nets.transformer import VanillaAttention

from stockfish_homonym.env.hierarchy import RLBinaryExploration
from stockfish_homonym.env.manager_agent import DeterministicMultiBinaryAgent
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


class KnownOptimalBinaryEnv(gym.Env):
    """Constant all-ones target; each correct bit increases the reward."""

    metadata = {"render_modes": []}

    def __init__(self, n: int, horizon: int = 8):
        super().__init__()
        self.n, self.horizon = int(n), int(horizon)
        self.target = np.ones(self.n, dtype=np.int8)
        self.action_space = spaces.MultiBinary(self.n)
        self.observation_space = spaces.Box(0.0, 1.0, (self.n,), dtype=np.float32)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.target.astype(np.float32), {"optimal_action": self.target.tolist()}

    def step(self, action):
        self.steps += 1
        action = np.asarray(action, dtype=np.int8).reshape(self.n)
        reward = float(np.mean(action == self.target))
        return self.target.astype(np.float32), reward, self.steps >= self.horizon, False, {
            "selected_count": int(action.sum()),
        }


class BernoulliActor(Actor):
    def __init__(self, *args, **kwargs):
        kwargs["continuous_dist_type"] = Multibinary
        super().__init__(*args, **kwargs)


def _actor_probabilities(model, n: int, device):
    obs = {"observation": torch.ones((1, 1, n), dtype=torch.float32, device=device)}
    rl2 = torch.zeros((1, 1, n + 1), dtype=torch.float32, device=device)
    times = torch.zeros((1, 1, 1), dtype=torch.long, device=device)
    with torch.no_grad():
        embedded, _ = model.get_state_embedding(obs, rl2, times, None)
        probs = model.actor(embedded).probs[0, 0, -1]
        hard, _ = model.get_actions(obs, rl2, times, None, sample=False)
    return probs.detach().cpu().numpy(), hard[0, -1].detach().cpu().numpy()


def run_dimension(n: int, out: Path, *, epochs: int, seed: int):
    gin.clear_config()
    run = out / f"dim_{n}"
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed + n)
    np.random.seed(seed + n)
    config = {}
    tstep = cli_utils.switch_tstep_encoder(
        config, "ff", n_layers=1, d_hidden=64, d_output=64, normalize_inputs=False,
    )
    traj = cli_utils.switch_traj_encoder(
        config, "transformer", memory_size=64, layers=1, pos_emb="rope",
    )
    config[f"{traj.__module__}.{traj.__name__}.attention_type"] = VanillaAttention
    agent = cli_utils.switch_agent(
        config, "multibinary", actor_type=BernoulliActor,
        online_coeff=0.0, offline_coeff=1.0, use_multigamma=False,
        gamma=0.9, num_critics=2, num_critics_td=1,
        num_actions_for_value_in_actor_loss=2, reward_multiplier=1.0,
    )
    cli_utils.use_config(config)
    train_envs = [lambda n=n: MarketRLWrapper(KnownOptimalBinaryEnv(n), env_name=f"Binary{n}Train") for _ in range(2)]
    val_envs = [lambda n=n: MarketRLWrapper(KnownOptimalBinaryEnv(n), env_name=f"Binary{n}Val") for _ in range(2)]
    exp = rl.Experiment(
        run_name=f"multibinary_{n}", ckpt_base_dir=str(run),
        max_seq_len=8, traj_save_len=8,
        dataset=DiskTrajDataset(str(run), f"multibinary_{n}", dset_max_size=100, dset_min_size=0),
        tstep_encoder_type=tstep, traj_encoder_type=traj, agent_type=agent,
        make_train_env=train_envs, make_val_env=val_envs, parallel_actors=2,
        env_mode="sync", exploration_wrapper_type=RLBinaryExploration,
        sample_actions_train=True, sample_actions_val=False, log_to_wandb=False,
        epochs=epochs, train_timesteps_per_epoch=32, train_batches_per_epoch=4,
        batch_size=2, dloader_workers=0, val_interval=max(1, epochs // 5),
        ckpt_interval=max(1, epochs // 5), log_interval=200,
        val_timesteps_per_epoch=8, mixed_precision="no", verbose=False,
    )
    exp.start()
    model = exp.accelerator.unwrap_model(exp.policy)
    p_before, action_before = _actor_probabilities(model, n, exp.DEVICE)
    exp.learn()
    model = exp.accelerator.unwrap_model(exp.policy)
    p_after, action_after = _actor_probabilities(model, n, exp.DEVICE)
    checkpoint = run / f"multibinary_{n}" / "ckpts" / "latest" / "policy.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"Stockfish RL did not save a latest policy checkpoint: {checkpoint}")
    roundtrip_path = run / "policy_roundtrip.pt"
    torch.save(model.state_dict(), roundtrip_path)
    before_reload = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(torch.load(roundtrip_path, map_location=exp.DEVICE, weights_only=True))
    restored = all(torch.equal(value, model.state_dict()[key]) for key, value in before_reload.items())
    replay_dir = run / f"multibinary_{n}" / "buffer"
    replay_count = sum(1 for p in replay_dir.rglob("*.npz")) if replay_dir.exists() else 0
    result = {
        "n_binary_actions": n,
        "epochs": int(exp.epoch + 1),
        "optimizer_updates": int(exp.grad_update_counter),
        "deterministic_action_before": action_before.astype(int).tolist(),
        "deterministic_action_after": action_after.astype(int).tolist(),
        "mean_bernoulli_probability_before": float(p_before.mean()),
        "mean_bernoulli_probability_after": float(p_after.mean()),
        "mean_reward_before": float(p_before.mean()),
        "mean_reward_after": float(p_after.mean()),
        "replay_trajectory_files": replay_count,
        "state_dict_roundtrip_identical": bool(restored),
        "rl_policy_checkpoint_exists": checkpoint.is_file(),
        "checkpoint_path": str(checkpoint),
    }
    (run / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n")
    if hasattr(exp.accelerator, "end_training"):
        exp.accelerator.end_training()
    if replay_count == 0 or exp.grad_update_counter == 0 or not restored or not checkpoint.is_file():
        raise RuntimeError(f"MultiBinary smoke test failed an Stockfish RL integration check: {result}")
    if result["mean_reward_after"] <= result["mean_reward_before"]:
        raise RuntimeError(f"Bernoulli actor did not improve toward the known optimum: {result}")
    return result


def main():
    configure_torch_gpu_budget()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/hrl_2026-12-14/native_multibinary_smoke"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = [run_dimension(n, args.out, epochs=args.epochs, seed=args.seed) for n in (4, 16)]
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
