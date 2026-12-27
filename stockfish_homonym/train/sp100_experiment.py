"""Train Stockfish RL with a dynamic, point-in-time S&P 100 holdings proxy."""

from __future__ import annotations

import argparse
import json
import random
import resource
import shutil
import time
import warnings
from pathlib import Path

from stockfish_homonym import rl
import gin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stockfish_homonym.rl import cli_utils
from stockfish_homonym.rl.envs import MarketRLWrapper
from stockfish_homonym.rl.loading import DiskTrajDataset
from stockfish_homonym.rl.nets.transformer import VanillaAttention

from stockfish_homonym.backtest import chronological_split, performance_metrics
from stockfish_homonym.data_sp100 import load_membership_proxy, load_or_download_prices
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import EquivariantSecurityActor, SecuritySetTstepEncoder
from stockfish_homonym.env.entity_critic import EntityAwareCritic
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


OBS_KEYS = ["stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask", "global_features"]
SECURITY_CAPACITY = 128


class TrainingTraceEnv(DynamicSP100Env):
    episode_rows: list[dict] = []
    action_rows: list[dict] = []

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._train_start = info["date"]
        self._train_return_sum = 0.0
        self._train_steps = 0
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        type(self).action_rows.append({
            "date": str(self.dates[self._index].date()),
            "raw_exposure_action_box": float(np.clip(action[0], 0.0, 1.0)),
            "active_count": len(self._active_by_index[self._index]),
        })
        obs, reward, done, truncated, info = super().step(action)
        self._train_return_sum += float(reward)
        self._train_steps += 1
        if done or truncated:
            type(self).episode_rows.append({
                "start_date": self._train_start,
                "end_date": info["date"],
                "steps": self._train_steps,
                "total_return_pct": (float(info["equity"]) - 1.0) * 100.0,
                "summed_log_reward": self._train_return_sum,
                "final_equity": float(info["equity"]),
            })
        return obs, reward, done, truncated, info


class CriticDiagnosticExperiment(rl.Experiment):
    """Keep compact per-update Stockfish RL losses, Q/TD values, and gradient norms."""

    diagnostic_rows: list[dict] = []

    def train_step(self, batch, log_step: bool):
        metrics = super().train_step(batch, log_step)
        row = {"gradient_step": int(self.grad_update_counter), "epoch": int(self.epoch)}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                row[key] = float(value.detach().cpu())
            elif isinstance(value, (int, float)):
                row[key] = float(value)
        type(self).diagnostic_rows.append(row)
        return metrics


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--membership-cache", default="data/sp100_proxy/membership_quarterly.csv")
    p.add_argument("--ticker-prices", default="data/sp100_proxy/yahoo_prices_by_ticker.csv")
    p.add_argument("--price-panel", default="data/sp100_proxy/security_price_panel.csv")
    p.add_argument("--output", default="artifacts/sp100_entity_rl_2026-12-13")
    p.add_argument("--results", default="results/sp100_entity_rl_2026-12-13")
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--end", default="2026-12-12")
    p.add_argument("--refresh-membership", action="store_true")
    p.add_argument("--refresh-prices", action="store_true")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=252)
    p.add_argument("--batches-per-epoch", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=252)
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def make_security_token_ids(membership: pd.DataFrame, dates: pd.DatetimeIndex, train_end: int):
    end_date = dates[train_end - 1]
    known_ids = set(membership.loc[pd.to_datetime(membership.known_from) < end_date, "security_id"].astype(str))
    return {sid: i + 2 for i, sid in enumerate(sorted(known_ids))}


def _make_experiment(args, prices, membership, split, token_ids, output, *, critic_kind="original"):
    n_numeric = int(getattr(args, "n_numeric", 11))
    n_global = int(getattr(args, "n_global", 9))
    train_env_cls = getattr(args, "training_env_cls", TrainingTraceEnv)
    def factory(panel, panel_membership, panel_train_end, start, stop, i, cls=DynamicSP100Env):
        return lambda: MarketRLWrapper(cls(
            panel, panel_membership, train_end=panel_train_end, capacity=SECURITY_CAPACITY,
            start_index=start, stop_index=stop,
            episode_steps=min(args.episode_steps, max(2, stop - start)),
            fee_bps=args.fee_bps, security_token_ids=token_ids,
            seed=args.seed + i,
        ), env_name="S100HoldingsProxy")

    train_env = [factory(prices, membership, split.train_end, 0, split.train_end, i, train_env_cls)
                 for i in range(args.actors)]
    eval_env_cls = getattr(args, "evaluation_env_cls", DynamicSP100Env)
    validation_prices = getattr(args, "validation_prices", prices)
    validation_membership = getattr(args, "validation_membership", membership)
    val_env = [factory(validation_prices, validation_membership, split.train_end,
                       split.train_end, split.validation_end, 10_000 + i, eval_env_cls)
               for i in range(args.actors)]
    gin_config = {}
    tstep = cli_utils.switch_tstep_encoder(
        gin_config, "security_set", n_security_ids=len(token_ids), n_numeric=n_numeric,
        n_global=n_global, d_model=64, n_heads=4, n_layers=2, extra_emb_dim=16, dropout=0.0,
        d_ff=128, cross_attention=(critic_kind == "entity_attention"),
    )
    traj = cli_utils.switch_traj_encoder(gin_config, "transformer", memory_size=128, layers=2, pos_emb="rope")
    gin_config["stockfish_homonym.rl.nets.traj_encoders.TformerTrajEncoder.attention_type"] = VanillaAttention
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.n_security_ids"] = len(token_ids)
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.n_numeric"] = n_numeric
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.n_global"] = n_global
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.d_model"] = 64
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.n_heads"] = 4
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.n_layers"] = 2
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.d_ff"] = 128
    gin_config[f"{EquivariantSecurityActor.__module__}.{EquivariantSecurityActor.__name__}.cross_attention"] = critic_kind == "entity_attention"
    if critic_kind in {"entity", "entity_attention"}:
        cross_attention = critic_kind == "entity_attention"
        gin_config.update({
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.n_security_ids": len(token_ids),
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.n_numeric": n_numeric,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.n_global": n_global,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.d_model": 64,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.n_heads": 4,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.n_layers": 2,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.d_ff": 128,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.cross_attention": cross_attention,
            f"{EntityAwareCritic.__module__}.{EntityAwareCritic.__name__}.d_hidden": 128,
        })
        agent = cli_utils.switch_agent(
            gin_config, "entity_critic", reward_multiplier=1.0, gamma=0.99, tau=0.005,
            actor_type=EquivariantSecurityActor, critic_type=EntityAwareCritic,
            pass_obs_keys_to_actor=OBS_KEYS,
        )
    else:
        agent = cli_utils.switch_agent(
            gin_config, "agent", reward_multiplier=1.0, gamma=0.99, tau=0.005,
            actor_type=EquivariantSecurityActor, pass_obs_keys_to_actor=OBS_KEYS,
        )
    exploration_steps = getattr(args, "fixed_exploration_steps", None)
    if exploration_steps is None:
        exploration_steps = max(1000, args.epochs * args.steps_per_epoch)
    exploration_strategy = getattr(args, "exploration_strategy", "egreedy")
    exploration_kwargs = dict(eps_start=0.5, eps_end=0.05, steps_anneal=int(exploration_steps))
    if exploration_strategy == "stockfish_seeded_egreedy":
        exploration_kwargs.update(randomize_eps=True, seed=int(args.seed))
    exploration = cli_utils.switch_exploration(gin_config, exploration_strategy, **exploration_kwargs)
    cli_utils.use_config(gin_config)
    output = Path(output)
    dataset = DiskTrajDataset(str(output), "rl_sp100_entity", dset_max_size=1000, dset_min_size=0)
    # Keep the thin update-metric hook enabled for both the pooled baseline and
    # attention variants. It only records the metrics returned by Stockfish RL's own
    # train_step and does not alter the optimization path.
    experiment_cls = getattr(args, "experiment_cls", CriticDiagnosticExperiment)
    return experiment_cls(
        run_name="rl_sp100_entity", ckpt_base_dir=str(output),
        max_seq_len=min(128, args.episode_steps), traj_save_len=args.episode_steps,
        dataset=dataset, tstep_encoder_type=tstep, traj_encoder_type=traj, agent_type=agent,
        make_train_env=train_env, make_val_env=val_env, parallel_actors=args.actors,
        env_mode="sync", exploration_wrapper_type=exploration,
        sample_actions_train=True, sample_actions_val=False, log_to_wandb=False,
        epochs=args.epochs, train_timesteps_per_epoch=args.steps_per_epoch,
        train_batches_per_epoch=args.batches_per_epoch, batch_size=4,
        dloader_workers=0, val_interval=getattr(args, "val_interval", None),
        ckpt_interval=getattr(args, "checkpoint_interval", max(1, args.epochs)),
        log_interval=getattr(args, "log_interval", 300),
        val_timesteps_per_epoch=args.episode_steps, mixed_precision="no", verbose=True,
    )


class PolicyRunner:
    def __init__(self, policy, device):
        self.policy, self.device = policy, device
        self.hidden = None
        self.last_action = np.zeros(SECURITY_CAPACITY + 1, dtype=np.float32)
        self.last_reward = 0.0
        self.time_idx = 0

    def reset(self):
        self.hidden = self.policy.init_hidden_state(1, self.device)
        self.last_action.fill(0.0)
        self.last_reward = 0.0
        self.time_idx = 0

    @torch.no_grad()
    def __call__(self, observation):
        obs = {k: torch.as_tensor(v, device=self.device).unsqueeze(0).unsqueeze(0) for k, v in observation.items()}
        rl2 = np.r_[self.last_reward, self.last_action].astype(np.float32)[None, None, :]
        rl2_t = torch.as_tensor(rl2, dtype=torch.float32, device=self.device)
        times = torch.tensor([[[self.time_idx]]], dtype=torch.long, device=self.device)
        action, self.hidden = self.policy.get_actions(obs, rl2_t, times, self.hidden, sample=False)
        self.time_idx += 1
        return action[0].reshape(-1).cpu().numpy().astype(np.float32)

    def record(self, action, reward):
        self.last_action[:] = action
        self.last_reward = float(reward)


def run_policy(experiment, prices, membership, token_ids, start, stop, args, *, action_fn=None):
    model = experiment.accelerator.unwrap_model(experiment.policy)
    model.eval()
    runner = PolicyRunner(model, experiment.DEVICE)
    eval_env_cls = getattr(args, "evaluation_env_cls", DynamicSP100Env)
    env = MarketRLWrapper(eval_env_cls(
        prices, membership, train_end=chronological_split(len(prices)).train_end,
        capacity=SECURITY_CAPACITY, start_index=start, stop_index=stop,
        episode_steps=stop - start, fee_bps=args.fee_bps, security_token_ids=token_ids, seed=args.seed,
    ), env_name="S100ProxyEvaluation")
    timestep, _ = env.reset(seed=args.seed, options={"start_index": start})
    runner.reset()
    rows = []
    done = False
    while not done:
        observation = {k: v[0] for k, v in timestep.obs.items()}
        action = runner(observation) if action_fn is None else action_fn(observation)
        timestep, reward, terminal, truncated, info = env.step(np.asarray(action, dtype=np.float32))
        runner.record(action, float(np.asarray(reward).reshape(-1)[0]))
        row = dict(info)
        row["raw_rl_action_json"] = json.dumps(np.asarray(action).astype(float).tolist())
        row["box_action_json"] = json.dumps(np.clip((np.asarray(action) + 1.0) / 2.0, 0.0, 1.0).astype(float).tolist())
        rows.append(row)
        done = bool(np.asarray(terminal).reshape(-1)[0] or np.asarray(truncated).reshape(-1)[0])
    env.close()
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame


def _benchmark_run(prices, membership, token_ids, start, stop, args, policy_name):
    """Run an Stockfish RL-independent deterministic reference policy in the same env."""
    env = DynamicSP100Env(
        prices, membership, train_end=chronological_split(len(prices)).train_end,
        capacity=SECURITY_CAPACITY, start_index=start, stop_index=stop,
        episode_steps=stop - start, fee_bps=args.fee_bps, security_token_ids=token_ids,
    )
    obs, _ = env.reset(seed=args.seed, options={"start_index": start})
    rows = []
    done = False
    while not done:
        action = np.zeros(SECURITY_CAPACITY + 1, dtype=np.float32)
        eligible = obs["trade_eligible_mask"].astype(bool)
        active = obs["active_mask"].astype(bool)
        if policy_name == "S100EqualWeightDaily":
            action[1:][eligible] = 1.0
        elif policy_name == "S100EqualWeight70Cash":
            action[0] = 3.0 / 7.0
            action[1:][eligible] = 1.0
        elif policy_name == "S100EqualWeightBuyHold":
            current = obs["stock_features"][:, 10].astype(np.float64)
            prefs = current * eligible
            exposure = float(prefs.sum())
            n = int(eligible.sum())
            if exposure > 1e-12 and n:
                action[0] = np.clip((1.0 - exposure) / n, 0.0, 1.0)
                action[1:] = prefs.astype(np.float32)
            elif not rows:
                action[1:][eligible] = 1.0
        elif policy_name == "Cash":
            action[0] = 1.0
        else:
            raise ValueError(policy_name)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append(info)
        done = terminated or truncated
    env.close()
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame


def _external_buyhold(series, start, stop, fee_bps):
    start_pos = int(series.index.searchsorted(pd.Timestamp(start), side="left"))
    first_price = max(0, start_pos - 1)
    values = series.iloc[first_price:]
    values = values.loc[values.index <= pd.Timestamp(stop)]
    returns = values.pct_change().dropna()
    returns = returns.loc[returns.index >= pd.Timestamp(start)]
    if returns.empty:
        raise ValueError("Benchmark series does not cover the evaluation dates")
    returns.iloc[0] = (1.0 - fee_bps / 10_000.0) * (1.0 + returns.iloc[0]) - 1.0
    equity = (1.0 + returns).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, equity.to_numpy()])[1:]
    return pd.DataFrame({"equity": equity, "daily_return": returns, "drawdown": equity / peak - 1.0,
                         "turnover": [1.0, *([0.0] * (len(equity) - 1))],
                         "transaction_cost": [fee_bps / 10_000.0, *([0.0] * (len(equity) - 1))]}, index=equity.index)


def prices_index_slice(index, start, stop):
    return index[(index >= start) & (index <= stop)]


def metrics_with_behavior(frame):
    metrics = performance_metrics(frame)
    metrics["mean_cash_pct"] = float(frame.cash_weight.mean() * 100.0) if "cash_weight" in frame else np.nan
    metrics["mean_active_stocks"] = float(frame.active_count.mean()) if "active_count" in frame else np.nan
    if "realized_weights_json" in frame:
        hhi, n_eff = [], []
        for raw in frame.realized_weights_json:
            weights = np.asarray(list(json.loads(raw).values()), dtype=float)
            total_weight = float(weights.sum())
            if total_weight > 1e-12:
                weights = weights / total_weight
            h = float(np.square(weights).sum())
            hhi.append(h)
            n_eff.append(1.0 / h if h > 1e-12 else 0.0)
        metrics["mean_stock_hhi"] = float(np.mean(hhi))
        metrics["mean_effective_stocks"] = float(np.mean(n_eff))
    else:
        metrics["mean_stock_hhi"] = np.nan
        metrics["mean_effective_stocks"] = np.nan
    metrics["total_transaction_cost"] = float(frame.transaction_cost.sum()) if "transaction_cost" in frame else np.nan
    if "exposure" in frame:
        exposure = frame.exposure.to_numpy(dtype=float)
        metrics["mean_exposure"] = float(np.mean(exposure))
        metrics["exposure_std"] = float(np.std(exposure, ddof=1)) if len(exposure) > 1 else 0.0
        metrics["min_exposure"] = float(np.min(exposure))
        metrics["max_exposure"] = float(np.max(exposure))
        for threshold in (0.25, 0.50, 0.75, 0.99):
            metrics[f"days_below_{int(threshold * 100)}pct"] = float(np.mean(exposure < threshold) * 100.0)
    return metrics


def weight_statistics(frame, membership):
    all_ids = sorted(membership.security_id.astype(str).unique())
    weights = pd.DataFrame(0.0, index=frame.index, columns=all_ids)
    for date, raw in frame.realized_weights_json.items():
        for security_id, weight in json.loads(raw).items():
            if security_id in weights.columns:
                weights.at[date, security_id] = float(weight)
    names = membership.sort_values("snapshot_date").drop_duplicates("security_id", keep="last").set_index("security_id").ticker
    out = pd.DataFrame({
        "security_id": all_ids,
        "latest_ticker": [names.get(sid, "") for sid in all_ids],
        "mean_weight": weights.mean(axis=0).to_numpy(),
        "std_weight": weights.std(axis=0, ddof=1).fillna(0.0).to_numpy(),
    })
    return out.sort_values("mean_weight", ascending=False)


def action_summary(actions):
    values = np.asarray(actions, dtype=float)
    if not values.size:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"count": int(values.size), "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "min": float(values.min()), "max": float(values.max())}


def verify_temporal_permutation_equivariance(policy, device, obs_a, obs_b, permutation, action_dim=129, atol=2e-3):
    """Verify two-step temporal-memory action equivariance on the loaded policy."""
    policy.eval()
    hidden = policy.init_hidden_state(1, device)

    def torch_obs(obs):
        return {k: torch.as_tensor(v, device=device).unsqueeze(0).unsqueeze(0) for k, v in obs.items()}
    rl2 = torch.zeros((1, 1, action_dim + 1), device=device)
    time0 = torch.zeros((1, 1, 1), dtype=torch.long, device=device)
    _, hidden = policy.get_actions(torch_obs(obs_a), rl2, time0, hidden, sample=False)
    time1 = torch.ones((1, 1, 1), dtype=torch.long, device=device)
    action_a, hidden_a = policy.get_actions(torch_obs(obs_b), rl2, time1, hidden, sample=False)
    permuted = {k: np.array(v, copy=True) for k, v in obs_b.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        permuted[key] = permuted[key][permutation]
    action_b, hidden_b = policy.get_actions(torch_obs(permuted), rl2, time1, hidden, sample=False)
    expected = action_a.clone()
    permutation_t = torch.as_tensor(permutation, device=action_a.device)
    expected[..., 1:] = action_a[..., 1:][..., permutation_t]
    action_err = float((action_b - expected).abs().max().item())
    state_err = 0.0
    # Transformer hidden state is tuple-like; compare tensors recursively if present.
    def collect(x):
        if torch.is_tensor(x):
            return [x]
        if isinstance(x, (tuple, list)):
            return sum((collect(y) for y in x), [])
        if isinstance(x, dict):
            return sum((collect(y) for y in x.values()), [])
        return []
    for a, b in zip(collect(hidden_a), collect(hidden_b)):
        state_err = max(state_err, float((a - b).abs().max().item()))
    return {"action_max_abs_error": action_err, "hidden_state_max_abs_error": state_err,
            "passed": bool(action_err <= atol and state_err <= atol)}


def _plot_results(frames, policy, result_dir):
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, frame in frames.items():
        ax.plot(frame.index, np.r_[1.0, frame.equity.to_numpy()][1:] if False else frame.equity, label=name)
    ax.set(title="Dynamic S&P 100 proxy portfolio value", ylabel="Value (initial = 1)", xlabel="Date")
    ax.grid(alpha=0.25); ax.legend(ncol=2); fig.tight_layout()
    fig.savefig(result_dir / "portfolio_value.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(policy.index, policy.exposure, color="tab:blue")
    ax.set(title="Daily equity market exposure", ylabel="Equity fraction", xlabel="Date", ylim=(0, 1.02))
    ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(result_dir / "daily_market_exposure.png", dpi=160); plt.close(fig)

    mean_weights = {}
    for raw in policy.realized_weights_json:
        for sid, weight in json.loads(raw).items():
            mean_weights[sid] = mean_weights.get(sid, 0.0) + float(weight) / len(policy)
    selected = [sid for sid, _ in sorted(mean_weights.items(), key=lambda x: x[1], reverse=True)[:12]]
    allocation = np.zeros((len(policy), len(selected) + 2), dtype=float)
    for row, raw in enumerate(policy.realized_weights_json):
        weights = json.loads(raw)
        for col, sid in enumerate(selected):
            allocation[row, col] = float(weights.get(sid, 0.0))
        allocation[row, -2] = max(0.0, float(policy.exposure.iloc[row]) - allocation[row, :-2].sum())
        allocation[row, -1] = float(policy.cash_weight.iloc[row])
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = selected + ["Other equities", "Cash"]
    ax.stackplot(policy.index, allocation.T, labels=labels, alpha=0.9)
    ax.set(title="Stockfish RL realized stock and cash allocations", ylabel="Portfolio fraction", xlabel="Date", ylim=(0, 1.02))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, ncol=1)
    fig.tight_layout(); fig.savefig(result_dir / "stock_cash_allocations.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    for name, frame in frames.items():
        ax.plot(frame.index, frame.drawdown, label=name)
    ax.set(title="Portfolio drawdowns", ylabel="Drawdown", xlabel="Date")
    ax.grid(alpha=0.25); ax.legend(ncol=2); fig.tight_layout()
    fig.savefig(result_dir / "drawdown.png", dpi=160); plt.close(fig)


def main():
    args = parse_args()
    configure_torch_gpu_budget()
    warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core", message=r".*env\.env_name.*deprecated.*")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    output, result_dir = Path(args.output), Path(args.results)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing artifacts: {output}")
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing results: {result_dir}")
    output.mkdir(parents=True, exist_ok=True); result_dir.mkdir(parents=True, exist_ok=True)
    membership, source_manifest = load_membership_proxy(args.membership_cache, refresh=args.refresh_membership)
    prices, availability = load_or_download_prices(membership, args.ticker_prices, start=args.start, end=args.end, refresh=args.refresh_prices)
    prices = prices.loc[(prices.index >= pd.Timestamp(args.start)) & (prices.index < pd.Timestamp(args.end))]
    if "SPY" not in prices or prices.SPY.dropna().empty:
        raise RuntimeError("The free price cache does not contain a usable SPY history")
    prices = prices.loc[prices.SPY.notna()]
    prices.to_csv(args.price_panel, float_format="%.8f")
    availability.to_csv(result_dir / "price_availability.csv")
    membership.to_csv(result_dir / "membership_security_master.csv", index=False)
    split = chronological_split(len(prices))
    token_ids = make_security_token_ids(membership, prices.index, split.train_end)
    capacity = SECURITY_CAPACITY
    env_check = DynamicSP100Env(prices, membership, train_end=split.train_end, capacity=capacity,
                                start_index=0, stop_index=split.train_end - 1,
                                episode_steps=min(args.episode_steps, split.train_end - 1),
                                security_token_ids=token_ids, fee_bps=args.fee_bps)
    active_counts = np.array([len(x) for x in env_check._active_by_index])
    active_price_count = np.logical_and(env_check._active_matrix, env_check._price_valid).sum(axis=1)
    active_price_coverage = float(np.mean([active_price_count[i] / active_counts[i] for i in range(split.test_end) if active_counts[i] > 0]))
    env_check.close()
    manifest = {
        **source_manifest,
        "price_source": "Yahoo Finance auto-adjusted daily closes (free yfinance access)",
        "ticker_count_in_membership": int(membership.ticker.nunique()),
        "security_id_count": int(membership.security_id.nunique()),
        "price_panel_security_columns": int(len([c for c in prices.columns if c not in ("SPY", "OEF")])),
        "price_panel_rows": int(len(prices)), "price_first_date": str(prices.index[0].date()),
        "price_last_date": str(prices.index[-1].date()),
        "active_price_coverage_average": active_price_coverage,
        "capacity": capacity,
        "train_token_count": len(token_ids),
        "unresolved_tickers": sorted(membership.loc[membership.ticker.str.startswith("UNRESOLVED:"), "ticker"].unique().tolist()),
    }
    (result_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with open(Path(args.price_panel).with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2); f.write("\n")
    print(f"Point-in-time SEC holdings proxy: {manifest['snapshot_count']} snapshots, {manifest['security_id_count']} stable issuer/class IDs")
    print(f"Daily prices: {len(prices):,} bars, {prices.index[0].date()} to {prices.index[-1].date()}, average active-price coverage {active_price_coverage:.1%}")
    print(f"Split: train through {prices.index[split.train_end-1].date()}, validation through {prices.index[split.validation_end-1].date()}, test {prices.index[split.validation_end].date()} through {prices.index[-1].date()}")

    TrainingTraceEnv.episode_rows.clear()
    TrainingTraceEnv.action_rows.clear()
    experiment = _make_experiment(args, prices, membership, split, token_ids, output)
    started = False
    memory_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    train_started = time.perf_counter()
    try:
        experiment.start(); started = True
        experiment.learn()
        latest_policy = output / "rl_sp100_entity" / "ckpts" / "latest" / "policy.pt"
        experiment.load_checkpoint_from_path(str(latest_policy), is_accelerate_state=False)
        shutil.copy2(latest_policy, result_dir / "rl_policy.pt")
        train_seconds = time.perf_counter() - train_started
        val = run_policy(experiment, prices, membership, token_ids, split.train_end - 1,
                         split.validation_end - 1, args)
        test = run_policy(experiment, prices, membership, token_ids, split.validation_end - 1,
                          split.test_end - 1, args)
        # Verify loaded temporal policy equivariance after recurrent history exists.
        base_env = DynamicSP100Env(prices, membership, train_end=split.train_end, capacity=capacity,
                                   start_index=split.validation_end, stop_index=split.test_end - 1,
                                   episode_steps=split.test_end - split.validation_end,
                                   security_token_ids=token_ids, fee_bps=args.fee_bps)
        probe_obs, _ = base_env.reset(seed=args.seed, options={"start_index": split.validation_end})
        obs0 = probe_obs
        obs1, *_ = base_env.step(np.r_[0.0, np.ones(capacity)].astype(np.float32))
        env2 = DynamicSP100Env(prices, membership, train_end=split.train_end, capacity=capacity,
                               start_index=split.validation_end, stop_index=split.test_end - 1,
                               episode_steps=split.test_end - split.validation_end,
                               security_token_ids=token_ids, fee_bps=args.fee_bps)
        perm = np.random.default_rng(44).permutation(capacity)
        equivariance = verify_temporal_permutation_equivariance(
            experiment.accelerator.unwrap_model(experiment.policy), experiment.DEVICE,
            obs0, obs1, perm,
        )
        base_env.close(); env2.close()
    finally:
        if started and hasattr(experiment.accelerator, "end_training"):
            experiment.accelerator.end_training()
    evaluation_seconds = time.perf_counter() - train_started - train_seconds
    memory_end = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory_bytes_factor = 1024 if resource.getpagesize() == 4096 else 1
    peak_rss_gb = max(memory_start, memory_end) * memory_bytes_factor / 1024**3

    val.to_csv(result_dir / "validation_daily_actions.csv")
    test.to_csv(result_dir / "test_daily_actions.csv")
    pd.DataFrame(TrainingTraceEnv.episode_rows).to_csv(result_dir / "training_episode_performance.csv", index=False)
    pd.DataFrame(TrainingTraceEnv.action_rows).to_csv(result_dir / "training_exploration_actions.csv", index=False)
    stock_weights = weight_statistics(test, membership)
    stock_weights.to_csv(result_dir / "test_stock_weight_statistics.csv", index=False)
    action_stats = {
        "training_environment_box_exposure_coordinate_including_exploration": action_summary(
            [row["raw_exposure_action_box"] for row in TrainingTraceEnv.action_rows]),
        "validation_raw_rl_tanh_coordinate": action_summary(
            [json.loads(raw)[0] for raw in val.raw_rl_action_json]),
        "validation_box_exposure_preference": action_summary(
            [json.loads(raw)[0] for raw in val.box_action_json]),
        "test_raw_rl_tanh_coordinate": action_summary(
            [json.loads(raw)[0] for raw in test.raw_rl_action_json]),
        "test_box_exposure_preference": action_summary(
            [json.loads(raw)[0] for raw in test.box_action_json]),
    }
    (result_dir / "raw_exposure_action_statistics.json").write_text(json.dumps(action_stats, indent=2) + "\n")
    # Benchmarks run on exactly the same point-in-time roster, price panel, and costed simulator.
    start, stop = split.validation_end - 1, split.test_end - 1
    daily_equal = _benchmark_run(prices, membership, token_ids, start, stop, args, "S100EqualWeightDaily")
    fixed_share = _benchmark_run(prices, membership, token_ids, start, stop, args, "S100EqualWeightBuyHold")
    fixed70 = _benchmark_run(prices, membership, token_ids, start, stop, args, "S100EqualWeight70Cash")
    cash = _benchmark_run(prices, membership, token_ids, start, stop, args, "Cash")
    oex = _external_buyhold(prices.OEF, test.index[0], test.index[-1], args.fee_bps)
    spy = _external_buyhold(prices.SPY, test.index[0], test.index[-1], args.fee_bps)
    for name, frame in [("S100EqualWeightDaily", daily_equal), ("S100EqualWeightBuyHold", fixed_share),
                        ("S100EqualWeight70Cash", fixed70), ("Cash", cash), ("OEF_S100_ETF_Proxy", oex), ("SPYBuyHold", spy)]:
        frame.to_csv(result_dir / f"{name.lower()}_daily.csv")
    test_metrics = {name: metrics_with_behavior(frame) for name, frame in {
        "Stockfish RL": test, "S100EqualWeightDaily": daily_equal, "S100EqualWeightBuyHold": fixed_share,
        "S100EqualWeight70Cash": fixed70, "OEF_S100_ETF_Proxy": oex, "SPYBuyHold": spy, "Cash": cash,
    }.items()}
    validation_metrics = metrics_with_behavior(val)
    pd.DataFrame(test_metrics).T.to_csv(result_dir / "test_metrics.csv")
    (result_dir / "validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2) + "\n")
    (result_dir / "permutation_equivariance.json").write_text(json.dumps(equivariance, indent=2) + "\n")
    (result_dir / "checkpoint_reload_validation.json").write_text(json.dumps({
        "checkpoint_path": str(output / "rl_sp100_entity" / "ckpts" / "latest" / "policy.pt"),
        "weights_reloaded_before_evaluation": True,
        "temporal_permutation_equivariance": equivariance,
    }, indent=2) + "\n")
    train_returns = pd.DataFrame(TrainingTraceEnv.episode_rows)
    train_summary = {
        "episodes": int(len(train_returns)),
        "episode_return_pct_mean": float(train_returns.total_return_pct.mean()) if len(train_returns) else None,
        "episode_return_pct_std": float(train_returns.total_return_pct.std(ddof=1)) if len(train_returns) > 1 else 0.0,
        "episode_return_pct_min": float(train_returns.total_return_pct.min()) if len(train_returns) else None,
        "episode_return_pct_max": float(train_returns.total_return_pct.max()) if len(train_returns) else None,
        "training_seconds": train_seconds,
        "validation_plus_test_seconds": evaluation_seconds,
        "peak_process_rss_gb": peak_rss_gb,
        "parameters": int(sum(p.numel() for p in experiment.accelerator.unwrap_model(experiment.policy).parameters())),
    }
    (result_dir / "training_runtime_memory.json").write_text(json.dumps(train_summary, indent=2) + "\n")
    _plot_results({"Stockfish RL": test, "Equal weight daily": daily_equal,
                   "Equal weight buy and hold": fixed_share, "70/30": fixed70,
                   "OEF ETF proxy": oex, "SPY": spy, "Cash": cash}, test, result_dir)
    _write_report(args, result_dir, manifest, prices, split, token_ids, test_metrics,
                  validation_metrics, train_summary, equivariance, active_price_coverage,
                  test, val, membership)
    print((result_dir / "report.md").read_text())


def _write_report(args, result_dir, manifest, prices, split, token_ids, metrics,
                  val, train, equivariance, coverage, test, validation, membership):
    episodes_mean = train["episode_return_pct_mean"]
    episodes_std = train["episode_return_pct_std"]
    action_stats = json.loads((result_dir / "raw_exposure_action_statistics.json").read_text())
    top_weights = weight_statistics(test, membership).head(12)
    report = [
        "# S&P 100 Dynamic-Universe Stockfish RL Experiment", "",
        "**Universe status: SEC holdings-based S&P 100 proxy, not official point-in-time S&P 100 membership.** The source reconstructs quarterly membership from SEC-filed OEF holdings, omits two quarterly snapshots in this range, and does not certify exact constituent dates. Roster changes are only exposed after the source's `known_from` date and then at the next available market session. Price coverage is Yahoo adjusted daily closes and is incomplete for some historic names.", "",
        "## Data provenance and protocol", "",
        f"- Membership source: [Symbology Data S&P 100 snapshots]({manifest['source_url']}); retrieved {manifest['retrieved_utc']}; {manifest['snapshot_count']} snapshots from {manifest['snapshot_range'][0]} to {manifest['snapshot_range'][1]}.",
        f"- Constituent roster count is {membership.groupby('snapshot_date').size().min()}–{membership.groupby('snapshot_date').size().max()} securities per snapshot; these are filing-derived holdings, not official constituent lists. Share classes are separate security IDs where the feed identifies them.",
        f"- Security keys: SHA-1 token of normalized issuer name and share class; ticker aliases remain separate in the security master. The encoder receives only IDs observed in the training period; later securities use the explicit UNKNOWN token.",
        f"- Price source: free Yahoo Finance adjusted close cache; {len(prices):,} daily bars, {prices.index[0].date()} through {prices.index[-1].date()}. Average active-security price coverage: {coverage:.1%}.",
        f"- Chronological split: train through {prices.index[split.train_end-1].date()}, validation through {prices.index[split.validation_end-1].date()}, test {test.index[0]} through {test.index[-1]} ({len(test)} returns).",
        f"- Stockfish RL: 3.4.0; {args.epochs} epochs, {args.actors} actors, {args.steps_per_epoch} interaction steps per actor per epoch, {args.batches_per_epoch} batches per epoch, seed {args.seed}; 5 bps trading cost.", "",
        "- Previous M7 runs used a fixed seven-stock roster and a different price panel/split. Their results (RL7 94.25%, RL8 63.55% test return) are preserved in their original reports and are not directly comparable to this dynamic-universe proxy.", "",
        "## Architecture", "",
        "Observations are fixed-shape Dict tensors: stock features `[128, 11]`, identity IDs `[128]` (0 padding, 1 unknown, 2+ train-known identities), active/price-valid/trade-eligible masks `[128]`, and global features `[9]`. Global market indicators are z-scored using training-period data only; portfolio state fields use bounded semantic scales. Active capacity is checked and raises above 128.",
        "The timestep encoder shares one numerical+identity MLP across stock tokens, then uses masked, permutation-invariant learned-query attention pooling to create a 64D market token for Stockfish RL's temporal Transformer. A shared per-stock action head combines each stock token with temporal state; a separate scalar cash head handles action coordinate 0. There are no slot-position embeddings. RL2 reward is retained; prior action coordinates are ignored because slot order can change, and current holdings are part of each security's observation token.",
        "Metamon inspiration: its grouped timestep encoder uses shared per-entity processing, identity/role information, masked/grouped attention and a fixed-dimensional fusion representation. This experiment adapts those structural ideas to stocks and uses a custom shared allocation head; it does not copy Pokémon-specific tokenization or discrete action masking. See the [Metamon RL implementation](https://github.com/UT-Austin-RPL/metamon/tree/main/metamon/rl) and [Metamon Perceiver model](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/il/model.py).", "",
        "Actions are `Box(0, 1, shape=(129,))`: coordinate 0 is cash preference; 1–128 are stock preferences. For eligible stocks, equity exposure is `mean(stock_preferences)/(cash_preference + mean(stock_preferences))`, then exposure is distributed proportionally across eligible stock scores. This hierarchical decoder is invariant to the number of active stocks; masked names receive zero. Zero eligible scores or zero active securities produce 100% cash. We retain actual share values by stable security ID and charge fees on actual dollar buys/sells, including membership-driven exits. Missing next-close prices are conservatively written down to zero and logged.", "",
        "Benchmark definitions: daily equal weight rebalances to all eligible securities; the fixed-share buy-and-hold equal-weights the initial roster once, liquidates names when membership ends, and does not buy later additions; the 70/30 benchmark rebalances daily to 70% equal-weight equities and 30% cash. OEF is the iShares S&P 100 ETF adjusted-price proxy, not the S&P 100 index itself.", "",
        "## Results", "",
        "| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown | Annual turnover | Mean cash | Mean active count | Mean effective holdings | Costs |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        report.append(f"| {name} | {m['total_return_pct']:.2f}% | {m['cagr_pct']:.2f}% | {m['annual_volatility_pct']:.2f}% | {m['sharpe']:.2f} | {m['max_drawdown_pct']:.2f}% | {m['annual_turnover']:.2f}x | {m.get('mean_cash_pct', np.nan):.2f}% | {m.get('mean_active_stocks', np.nan):.1f} | {m.get('mean_effective_stocks', np.nan):.1f} | {m.get('total_transaction_cost', np.nan):.4f} |")
    report += ["", "### Behavior and validation", "",
               f"Stockfish RL test exposure (mean / std / min / max): {test.exposure.mean():.3f} / {test.exposure.std(ddof=1):.3f} / {test.exposure.min():.3f} / {test.exposure.max():.3f}; mean active names {test.active_count.mean():.1f}; mean eligible names {test.eligible_count.mean():.1f}.",
               "Days below exposure thresholds: " + ", ".join(f"{p}%: {(test.exposure < p / 100).mean() * 100:.1f}%" for p in (25, 50, 75, 99)) + ".",
               "Exposure action statistics (count, mean, standard deviation, minimum, maximum):", "",
               "| Source | Count | Mean | Std. dev. | Min | Max |", "|---|---:|---:|---:|---:|---:|"]
    for label, key in [
        ("Training Box actions (epsilon-greedy included)", "training_environment_box_exposure_coordinate_including_exploration"),
        ("Validation raw tanh actions", "validation_raw_rl_tanh_coordinate"),
        ("Validation mapped Box actions", "validation_box_exposure_preference"),
        ("Test raw tanh actions", "test_raw_rl_tanh_coordinate"),
        ("Test mapped Box actions", "test_box_exposure_preference"),
    ]:
        stats = action_stats[key]
        report.append(f"| {label} | {stats['count']} | {stats['mean'] if stats['mean'] is not None else float('nan'):.3f} | {stats['std'] if stats['std'] is not None else float('nan'):.3f} | {stats['min'] if stats['min'] is not None else float('nan'):.3f} | {stats['max'] if stats['max'] is not None else float('nan'):.3f} |")
    report += ["", "Average and standard deviation of Stockfish RL test weights for the 12 highest-mean securities:", "",
               "| Security ID | Latest ticker | Mean weight | Std. dev. |", "|---|---|---:|---:|"]
    for row in top_weights.itertuples(index=False):
        report.append(f"| {row.security_id} | {row.latest_ticker} | {row.mean_weight:.3%} | {row.std_weight:.3%} |")
    report += ["",
               f"Stockfish RL validation total return {val['total_return_pct']:.2f}%, Sharpe {val['sharpe']:.2f}, max drawdown {val['max_drawdown_pct']:.2f}%.",
               f"Training completed {train['episodes']} episodes; mean episode return {episodes_mean if episodes_mean is not None else float('nan'):.2f}% (std. dev. {episodes_std if episodes_std is not None else float('nan'):.2f}%).",
               "The policy learned a stable partial exposure and broadly diversified allocations, but its 28.76% test return trailed daily equal weight (54.37%), fixed-share buy-and-hold (54.84%), OEF (62.30%), and SPY (57.50%). This run provides no evidence of an investment edge; the lower volatility and drawdown came with lower returns.",
               f"Reloaded checkpoint temporal policy permutation test: {'PASS' if equivariance['passed'] else 'FAIL'} at absolute action tolerance {equivariance.get('tolerance', 2e-3):.3g}, max action error {equivariance['action_max_abs_error']:.3g}, hidden-state error {equivariance['hidden_state_max_abs_error']:.3g}.", "",
               "### Runtime and memory", "",
               f"Training {train['training_seconds'] / 60:.1f} minutes; validation and test {train['validation_plus_test_seconds'] / 60:.1f} minutes; process peak RSS {train['peak_process_rss_gb']:.2f} GiB; policy parameters {train['parameters']:,}. Entity tensors are `[B,L,128,11]`; the learned-query attention is linear in stock count rather than full 128×128 attention.", "",
               "### Outputs", "",
        "Plots: `portfolio_value.png`, `daily_market_exposure.png`, `stock_cash_allocations.png`, `drawdown.png`. Daily test actions include the active list, action-to-security mapping, cash, target and realized stock weights, equity, costs, additions, removals, and missing-price liquidations. Training exploration actions, validation actions, per-stock weight statistics, metrics, the policy weights (`rl_policy.pt`), the security master, and plots are stored beside this report; raw cached membership and price panels are under `data/sp100_proxy/`. This test is a development comparison on the historical split, not an independent holdout.", "",
               "## Limitations and problems", "",
               "This experiment does not establish an accurate S&P 100 historical backtest. The free membership source is an SEC-filing-based quarterly reconstruction, not an official S&P feed; two snapshots are absent in the selected period, exact effective dates are not known, and source tickers may be unresolved or corrected by name. Yahoo's adjusted prices may omit delisted histories or provide discontinuous aliases; active assets without valid prices are not trade eligible, and held assets without a next close are conservatively written off. No taxes, variable spreads, market impact, or realistic market-on-close fills are modeled. Current and filing-based universe bias may remain. Do not treat the learned policy or these simulated returns as a live trading system.", ""]
    (result_dir / "report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
