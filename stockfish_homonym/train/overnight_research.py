"""Resumable overnight diagnostics for synthetic markets and longer Stockfish RL runs.

This module deliberately reuses the production observation schema, entity actor,
portfolio decoder, critic, replay dataset and Stockfish RL 3.4.0 training loop. Synthetic
prices are generated locally and require no network access.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import resource
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from stockfish_homonym import rl
import gin
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stockfish_homonym.rl.envs.exploration import EpsilonGreedy, register_exploration

from stockfish_homonym.backtest import chronological_split, performance_metrics
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights
from stockfish_homonym.train.sp100_experiment import (
    CriticDiagnosticExperiment,
    SECURITY_CAPACITY,
    TrainingTraceEnv,
    _make_experiment,
    make_security_token_ids,
    metrics_with_behavior,
    run_policy,
    weight_statistics,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


MILESTONES = (20, 50, 100, 200, 300, 500, 750, 1000)
DEFAULT_ROOT = Path("results/overnight_2026-12-14_0040")
DEFAULT_ARTIFACT_ROOT = Path("artifacts/overnight_2026-12-14_0040")
_EXPLORATION_INSTANCE = 0


@gin.configurable
@register_exploration("stockfish_seeded_egreedy")
class StockfishSeededEpsilonGreedy(EpsilonGreedy):
    """Stockfish RL epsilon-Gaussian exploration with reproducibly seeded RNG streams.

    Noise distribution, clipping, epsilon endpoints, and random per-rollout
    multipliers match Stockfish RL's EpsilonGreedy. Only RNG seeding is made explicit.
    """

    def __init__(self, rl_env, seed: int = 0, **kwargs):
        global _EXPLORATION_INSTANCE
        self.seed = int(seed)
        self.instance_id = _EXPLORATION_INSTANCE
        _EXPLORATION_INSTANCE += 1
        self.reset_count = 0
        super().__init__(rl_env, **kwargs)

    def reset(self, *args, **kwargs):
        out = self.env.reset(*args, **kwargs)
        self.rng = np.random.default_rng(self.seed + 1_000_003 * self.instance_id + self.reset_count)
        self.reset_count += 1
        if self.randomize_eps:
            self.global_multiplier = self.rng.random(self.batched_envs)
        else:
            self.global_multiplier = np.ones(self.batched_envs, dtype=np.float64)
        return out

    distance_rows: list[dict] = []
    distance_stream = None

    def add_exploration_noise(self, action: np.ndarray, local_step: np.ndarray) -> np.ndarray:
        exploratory = super().add_exploration_noise(action, local_step)
        if self.global_step % 20 == 0:
            env = self.env
            for _ in range(12):
                if isinstance(env, DynamicSP100Env):
                    break
                env = getattr(env, "env", None)
                if env is None:
                    break
            if isinstance(env, DynamicSP100Env):
                observation = env._obs()
                slots = env._ordered_slots(env._index)
                eligible = observation["trade_eligible_mask"].astype(bool)
                deterministic_box = np.clip((np.asarray(action[0]) + 1.0) / 2.0, 0.0, 1.0)
                exploratory_box = np.clip((np.asarray(exploratory[0]) + 1.0) / 2.0, 0.0, 1.0)
                cash_a, weights_a = hierarchical_cash_equity_weights(
                    deterministic_box, slots, eligible, capacity=env.capacity
                )
                cash_b, weights_b = hierarchical_cash_equity_weights(
                    exploratory_box, slots, eligible, capacity=env.capacity
                )
                keys = set(weights_a) | set(weights_b)
                l1 = abs(cash_a - cash_b) + sum(
                    abs(weights_a.get(k, 0.0) - weights_b.get(k, 0.0)) for k in keys
                )
                row = {
                    "actor_global_step": int(self.global_step),
                    "epsilon": float(np.asarray(self.current_eps(local_step)).mean()),
                    "deterministic_exposure": float(sum(weights_a.values())),
                    "exploratory_exposure": float(sum(weights_b.values())),
                    "portfolio_l1_distance": float(l1),
                    "deterministic_max_stock_weight": float(max(weights_a.values(), default=0.0)),
                    "exploratory_max_stock_weight": float(max(weights_b.values(), default=0.0)),
                }
                if type(self).distance_stream is not None:
                    type(self).distance_stream.write(json.dumps(row, allow_nan=True) + "\n")
                else:
                    type(self).distance_rows.append(row)
        return exploratory


class OvernightTraceEnv(TrainingTraceEnv):
    """Training env that retains economic exploration diagnostics per action."""

    economic_action_rows: list[dict] = []
    economic_action_stream = None

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        observation = self._obs()
        slots = self._ordered_slots(self._index)
        cash, weights = hierarchical_cash_equity_weights(
            action, slots, observation["trade_eligible_mask"].astype(bool), capacity=self.capacity
        )
        w = np.asarray(list(weights.values()), dtype=np.float64)
        exposure = float(w.sum())
        conditional = w / exposure if exposure > 1e-12 else w
        hhi = float(np.square(conditional).sum()) if conditional.size else 0.0
        preferences = np.clip(action[1:], 0.0, 1.0)
        row = {
            "cash_preference_box_action": float(np.clip(action[0], 0, 1)),
            "cash_weight": float(cash), "decoded_exposure": exposure,
            "effective_holdings": float(1.0 / hhi) if hhi > 1e-12 else 0.0,
            "max_stock_weight": float(w.max()) if w.size else 0.0,
            "conditional_stock_hhi": float(hhi),
            "preference_mean": float(preferences.mean()),
            "preference_std": float(preferences.std()),
            "preference_max": float(preferences.max()) if preferences.size else 0.0,
            "preference_below_005_fraction": float(np.mean(preferences < 0.05)),
            "preference_above_095_fraction": float(np.mean(preferences > 0.95)),
        }
        if type(self).economic_action_stream is not None:
            type(self).economic_action_stream.write(json.dumps(row, allow_nan=True) + "\n")
        else:
            type(self).economic_action_rows.append(row)
        return super().step(action)


class _ShuffledSlotsMixin:
    def __init__(self, *args, **kwargs):
        self.shuffle_seed = int(kwargs.get("seed", 0))
        super().__init__(*args, **kwargs)

    def _shuffled_active(self, index: int) -> list[str]:
        active = sorted(self._active_by_index[index])
        permutation = np.random.default_rng(self.shuffle_seed + 104729 * int(index)).permutation(len(active))
        return [active[int(i)] for i in permutation]

    def _slot_layout(self, index: int):
        """Shuffle observation slots and action decoding with one shared layout."""
        if self._slot_cache_index != index:
            active = self._shuffled_active(index)
            if len(active) > self.capacity:
                raise ValueError(
                    f"Universe capacity {self.capacity} exceeded by {len(active)} active securities "
                    f"on {self.dates[index].date()}"
                )
            count = len(active)
            ids = active + [""] * (self.capacity - count)
            columns = np.fromiter(
                (self._active_columns[sid] for sid in active), dtype=np.int64, count=count,
            )
            token_ids = np.fromiter(
                (self.security_token_ids.get(sid, self.unknown_token_id) for sid in active),
                dtype=np.int64, count=count,
            )
            self._slot_cache_index = index
            self._slot_cache = (ids, count, columns, token_ids)
        return self._slot_cache

    def _ordered_slots(self, index: int):
        return self._slot_layout(index)[0]


class ShuffledSyntheticEnv(_ShuffledSlotsMixin, OvernightTraceEnv):
    """Training variant that changes active slot order at every decision."""


class ShuffledSyntheticEvalEnv(_ShuffledSlotsMixin, DynamicSP100Env):
    """Evaluation variant with shuffled slots and no training trace side effects."""


class OvernightExperiment(CriticDiagnosticExperiment):
    """Stream Stockfish RL metrics and run exact fixed-window validation callbacks."""

    def attach_research(self, *, run_dir: Path, callback: Callable, resume: bool):
        self.research_run_dir = run_dir
        self.research_callback = callback
        self.metrics_path = run_dir / "logs" / "rl_metrics.jsonl"
        self.diagnostic_path = run_dir / "logs" / "update_diagnostics.jsonl"
        mode = "a" if resume else "w"
        self._metric_stream = self.metrics_path.open(mode, buffering=1)
        self._diagnostic_stream = self.diagnostic_path.open(mode, buffering=1)

    def _jsonable(self, metrics):
        out = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    out[key] = float(value.detach().cpu())
            elif isinstance(value, (int, float, str, bool)) or value is None:
                out[key] = value
        return out

    def log(self, metrics_dict, key: str):
        row = {"key": key, "gradient_step": int(self.grad_update_counter), **self._jsonable(metrics_dict)}
        self._metric_stream.write(json.dumps(row, allow_nan=True) + "\n")
        super().log(metrics_dict, key)

    def train_step(self, batch, log_step: bool):
        metrics = super().train_step(batch, log_step)
        row = CriticDiagnosticExperiment.diagnostic_rows[-1]
        row["learning_rate"] = float(self.lr_schedule.get_last_lr()[0])
        row["optimizer_updates_completed"] = int(self.grad_update_counter)
        row["environment_interactions_collected"] = int(
            (int(self.epoch) + 1) * self.train_timesteps_per_epoch * self.parallel_actors
        )
        row["replay_trajectory_count"] = int(len(getattr(self.dataset, "all_filenames", ())))
        row["replay_disk_gb"] = float(getattr(self.dataset, "_disk_usage", 0.0))
        eps = []
        exploration_steps = []
        for env in getattr(self.train_envs, "envs", ()):
            node = env
            for _ in range(12):
                if node is None:
                    break
                if hasattr(node, "current_eps") and hasattr(node, "global_step"):
                    try:
                        local = np.asarray([getattr(node.env, "step_count", 0)])
                        eps.extend(np.asarray(node.current_eps(local)).reshape(-1).tolist())
                        exploration_steps.append(int(node.global_step))
                    except Exception:
                        pass
                    break
                node = getattr(node, "env", None)
        row["exploration_epsilon_mean"] = float(np.mean(eps)) if eps else None
        row["exploration_global_step_min"] = min(exploration_steps or [0])
        row["exploration_global_step_max"] = max(exploration_steps or [0])
        self._diagnostic_stream.write(json.dumps(row, allow_nan=True) + "\n")
        return metrics

    def evaluate_val(self):
        super().evaluate_val()
        self.research_callback(self, int(self.grad_update_counter))

    def close_research_logs(self):
        for name in ("_metric_stream", "_diagnostic_stream"):
            stream = getattr(self, name, None)
            if stream is not None:
                stream.flush()
                stream.close()


@dataclass(frozen=True)
class SyntheticSpec:
    task: str
    seed: int
    n_sessions: int = 3600
    n_securities: int = 4
    fee_bps: float = 5.0
    winner_seed: int | None = None


def synthetic_market(spec: SyntheticSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a causal, reproducible synthetic panel with known signal structure."""
    n, k = spec.n_sessions, spec.n_securities
    if spec.task not in {"A", "B", "C", "D", "E", "F"}:
        raise ValueError(f"Unknown synthetic task {spec.task!r}")
    rng = np.random.default_rng(spec.seed)
    t = np.arange(n)
    sid = [f"SYN-{i:03d}" for i in range(k)]
    returns = np.zeros((n, k), dtype=np.float64)
    if spec.task == "A":
        identity_rng = np.random.default_rng(spec.seed if spec.winner_seed is None else spec.winner_seed)
        winner = int(identity_rng.integers(k))
        drift = np.full(k, -0.0008)
        drift[winner] = 0.0012
        if k > 2:
            drift[(winner + 1) % k] = 0.0
        returns = drift[None, :] + rng.normal(0.0, 0.0020, size=(n, k))
    elif spec.task == "B":
        returns = -0.0010 + rng.normal(0.0, 0.0015, size=(n, k))
    elif spec.task == "C":
        period = 180
        phase = int(rng.integers(k))
        winner = (t // period + phase) % k
        for i in range(k):
            returns[:, i] = np.where(winner == i, 0.0010, -0.00055)
        returns += rng.normal(0.0, 0.0020, size=(n, k))
    elif spec.task == "D":
        phase = int(rng.integers(2))
        favorable = (t // 120 + phase) % 2 == 0
        market = np.where(favorable, 0.00085, -0.00095)
        returns = market[:, None] + rng.normal(0.0, 0.0017, size=(n, k))
    elif spec.task == "E":
        # Winner identity changes independently every 90 sessions. Histories,
        # not fixed ID or slot, reveal recent relative strength.
        for start in range(0, n, 90):
            winner = int(rng.integers(k))
            drift = np.full(k, -0.0006)
            drift[winner] = 0.0011
            stop = min(n, start + 90)
            returns[start:stop] = drift + rng.normal(0.0, 0.0020, size=(stop - start, k))
    else:  # F: no exploitable signal, zero expected return before costs.
        returns = rng.normal(0.0, 0.0040, size=(n, k))

    returns = np.clip(returns, -0.25, 0.25)
    dates = pd.bdate_range("2000-01-03", periods=n)
    prices = pd.DataFrame(index=dates)
    initial = np.exp(rng.normal(4.0, 0.2, size=k))
    prices[sid] = initial[None, :] * np.exp(np.cumsum(returns, axis=0))
    spy_ret = returns.mean(axis=1) if spec.task in {"D", "F"} else rng.normal(0.0002, 0.003, size=n)
    prices["SPY"] = 300.0 * np.exp(np.cumsum(spy_ret))
    prices["OEF"] = 100.0 * np.exp(np.cumsum(returns.mean(axis=1)))
    known_from = dates[min(124, n - 2)]
    membership = pd.DataFrame({
        "security_id": sid,
        "ticker": [f"SYN{i}" for i in range(k)],
        "snapshot_date": [dates[0] - pd.Timedelta(days=2)] * k,
        "known_from": [known_from] * k,
    })
    return prices, membership


def synthetic_oracle_action(task: str, observation: dict, capacity: int = SECURITY_CAPACITY):
    """Causal rule baseline, returned in Stockfish RL's [-1, 1] action coordinates."""
    box = np.zeros(capacity + 1, dtype=np.float32)
    eligible = observation["trade_eligible_mask"].astype(bool)
    features = observation["stock_features"]
    slots = np.flatnonzero(eligible)
    if not len(slots) or task == "B" or task == "F":
        box[0] = 1.0
    elif task == "D":
        exposure = float(observation["global_features"][2] > 0)
        box[0] = 1.0 - exposure
        box[1:][eligible] = exposure
    else:
        # momentum_20 is channel 2 in the existing causal feature interface.
        best = slots[int(np.argmax(features[slots, 2]))]
        box[1 + best] = 1.0
    return 2.0 * box - 1.0


def synthetic_benchmarks(task: str, prices: pd.DataFrame, membership: pd.DataFrame, split,
                         token_ids: dict, args, result_dir: Path, *, interval: str = "test"):
    if interval == "validation":
        start, stop = split.train_end - 1, split.validation_end - 1
    else:
        start, stop = split.validation_end - 1, split.test_end - 1
    policy_label = f"Synthetic oracle {task}"
    oracle = _run_synthetic_oracle(task, prices, membership, split, token_ids, args, interval=interval)
    equal = _direct_synthetic_benchmark(prices, membership, split, args, exposure=1.0, interval=interval)
    cash = _direct_synthetic_benchmark(prices, membership, split, args, exposure=0.0, interval=interval)
    frames = {policy_label: oracle, "Equal weight": equal, "Cash": cash}
    rows = {name: metrics_with_behavior(frame) for name, frame in frames.items()}
    for name, frame in frames.items():
        frame.to_csv(result_dir / f"{interval}_benchmark_{name.lower().replace(' ', '_')}.csv.gz", compression="gzip")
    return rows


def _run_synthetic_oracle(task, prices, membership, split, token_ids, args, *, interval="test"):
    env_cls = getattr(args, "evaluation_env_cls", DynamicSP100Env)
    start, stop = ((split.train_end - 1, split.validation_end - 1) if interval == "validation"
                   else (split.validation_end - 1, split.test_end - 1))
    env = env_cls(
        prices, membership, train_end=split.train_end, capacity=SECURITY_CAPACITY,
        start_index=start, stop_index=stop,
        episode_steps=stop - start, fee_bps=args.fee_bps,
        security_token_ids=token_ids, seed=args.seed,
    )
    obs, _ = env.reset(seed=args.seed, options={"start_index": start})
    rows, done = [], False
    while not done:
        rl_action = synthetic_oracle_action(task, obs)
        box_action = np.clip((rl_action + 1.0) / 2.0, 0.0, 1.0)
        obs, _, term, trunc, info = env.step(box_action)
        rows.append(info)
        done = term or trunc
    env.close()
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame


def _direct_synthetic_benchmark(prices, membership, split, args, exposure: float, *, interval="test"):
    env_cls = getattr(args, "evaluation_env_cls", DynamicSP100Env)
    start, stop = ((split.train_end - 1, split.validation_end - 1) if interval == "validation"
                   else (split.validation_end - 1, split.test_end - 1))
    env = env_cls(
        prices, membership, train_end=split.train_end, capacity=SECURITY_CAPACITY,
        start_index=start, stop_index=stop,
        episode_steps=stop - start, fee_bps=args.fee_bps,
        security_token_ids=make_security_token_ids(membership, prices.index, split.train_end), seed=args.seed,
    )
    obs, _ = env.reset(seed=args.seed, options={"start_index": start})
    rows, done = [], False
    while not done:
        box = np.zeros(SECURITY_CAPACITY + 1, dtype=np.float32)
        box[0] = 1.0 - exposure
        box[1:][obs["trade_eligible_mask"].astype(bool)] = exposure
        obs, _, term, trunc, info = env.step(box)
        rows.append(info)
        done = term or trunc
    env.close()
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame


def _load_cached_data():
    membership = pd.read_csv("data/sp100_proxy/membership_quarterly.csv")
    membership["snapshot_date"] = pd.to_datetime(membership["snapshot_date"])
    membership["known_from"] = pd.to_datetime(membership["known_from"])
    prices = pd.read_csv("data/sp100_proxy/security_price_panel.csv", index_col=0, parse_dates=True)
    split = chronological_split(len(prices))
    token_ids = make_security_token_ids(membership, prices.index, split.train_end)
    return prices, membership, split, token_ids


def _set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")


def _write_manifest(run_dir: Path, *, mode: str, seed: int, arch: str, epochs: int, args, data_info: dict):
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode, "seed": seed, "architecture": arch,
        "planned_epochs": epochs, "batches_per_epoch": args.batches_per_epoch,
        "optimizer_updates_per_epoch": args.batches_per_epoch,
        "steps_per_actor_per_epoch": args.steps_per_epoch,
        "actors": args.actors, "episode_steps": args.episode_steps,
        "base_fee_bps": args.fee_bps,
        "exploration": {"type": "Stockfish RL EpsilonGreedy with deterministically seeded RNG",
                        "eps_start": 0.5, "eps_end": 0.05,
                        "steps_anneal_per_actor": args.fixed_exploration_steps,
                        "randomize_eps_per_rollout": True,
                        "schedule_note": "fixed to the original 20-epoch run's 5,040 actor steps for all duration comparisons"},
        "action_semantics": {"rl_box": "[0, 1] with 129 coordinates",
                             "coordinate_0": "cash preference, not direct equity exposure",
                             "coordinates_1_to_128": "per-security relative preferences",
                             "decoded_exposure": "stock preference mean / (cash preference + stock preference mean)"},
        "selection": {"primary": "maximum deterministic full-validation net log growth",
                      "secondary": ["Sharpe", "maximum drawdown"],
                      "development_test_used_for_selection": False},
        "milestones_epochs": list(MILESTONES), "data": data_info,
        "hardware": _hardware_snapshot(),
        "git_commit": _git_commit(),
        "source_worktree_sha256": _source_worktree_sha256(),
        "versions": _versions(),
    }
    path = run_dir / "manifest.json"
    if path.exists():
        existing = json.loads(path.read_text())
        existing.update({"last_resumed_utc": datetime.now(timezone.utc).isoformat(),
                         "resume_count": int(existing.get("resume_count", 0)) + 1})
        path.write_text(json.dumps(existing, indent=2) + "\n")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n")


def _hardware_snapshot():
    info = {"torch_cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_total_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
    try:
        import psutil
        info["cpu_count"] = psutil.cpu_count(logical=True)
        info["memory_total_bytes"] = psutil.virtual_memory().total
        info["memory_available_bytes"] = psutil.virtual_memory().available
        info["disk_free_bytes"] = shutil.disk_usage(".").free
    except Exception:
        pass
    return info


def _git_commit():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _source_worktree_sha256():
    digest = hashlib.sha256()
    for name in ("stockfish_homonym/train/overnight_research.py",
                 "stockfish_homonym/train/sp100_experiment.py",
                 "stockfish_homonym/train/synthetic_critic_probe.py",
                 "tests/test_overnight_synthetic.py"):
        path = Path(name)
        if path.exists():
            digest.update(name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _restore_jsonl_for_resume(path: Path, resume: bool):
    compressed = Path(str(path) + ".gz")
    if resume and compressed.exists() and not path.exists():
        with gzip.open(compressed, "rb") as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)


def _compress_jsonl(path: Path):
    if path.exists() and path.stat().st_size:
        compressed = Path(str(path) + ".gz")
        with path.open("rb") as source, gzip.open(compressed, "wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target)
        path.unlink()


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for package in ("stockfish-homonym", "torch", "numpy", "pandas", "gymnasium", "accelerate"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            if package == "stockfish-homonym":
                out[package] = getattr(rl, "__version__", "integrated source")
            else:
                out[package] = "not-installed"
    return out


def _load_prices_from_synthetic(task: str, seed: int, n_securities: int = 4,
                                winner_seed: int | None = None):
    return synthetic_market(SyntheticSpec(task=task, seed=seed, n_securities=n_securities,
                                          winner_seed=winner_seed))


def _latest_resume_epoch(output: Path):
    states = output / "rl_sp100_entity" / "ckpts" / "training_states"
    if not states.exists():
        return None
    found = []
    for path in states.glob("rl_sp100_entity_epoch_*"):
        match = re.search(r"epoch_(\d+)$", path.name)
        if match:
            found.append(int(match.group(1)))
    return max(found) if found else None


def run_experiment(*, mode: str, task: str | None, arch: str, seed: int,
                   epochs: int, run_dir: Path, output_dir: Path,
                   resume: bool = False, actors: int = 4, steps_per_epoch: int = 252,
                   batches_per_epoch: int = 16, episode_steps: int = 252,
                   fee_bps: float = 5.0, n_securities: int = 4, val_interval: int = 10,
                   checkpoint_interval: int = 10, test_milestones=MILESTONES):
    """Train and evaluate a resumable Stockfish RL run. Returns the completed metadata."""
    _set_all_seeds(seed)
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if not resume and (run_dir.exists() and any(run_dir.iterdir()) or output_dir.exists() and any(output_dir.iterdir())):
        raise FileExistsError("Refusing to overwrite an existing overnight run; choose a new directory or --resume")
    run_dir.mkdir(parents=True, exist_ok=True); output_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True); (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "validation").mkdir(exist_ok=True); (run_dir / "test_milestones").mkdir(exist_ok=True)
    stream_mode = "a" if resume else "w"
    action_jsonl_stream = run_dir / "logs" / "exploration_actions.jsonl"
    distance_jsonl_stream = run_dir / "logs" / "exploration_actor_distance.jsonl"
    _restore_jsonl_for_resume(action_jsonl_stream, resume)
    _restore_jsonl_for_resume(distance_jsonl_stream, resume)
    OvernightTraceEnv.economic_action_stream = (
        action_jsonl_stream.open(stream_mode, buffering=1)
    )
    StockfishSeededEpsilonGreedy.distance_stream = (
        distance_jsonl_stream.open(stream_mode, buffering=1)
    )
    if mode == "historical":
        prices, membership, split, token_ids = _load_cached_data()
        validation_prices, validation_membership = prices, membership
        test_prices, test_membership = prices, membership
        data_info = {"dataset": "cached S&P100 proxy", "rows": len(prices),
                     "start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
                     "train_end": str(prices.index[split.train_end - 1].date()),
                     "validation_end": str(prices.index[split.validation_end - 1].date()),
                     "test_start": str(prices.index[split.validation_end].date()),
                     "test_end": str(prices.index[-1].date()),
                     "security_ids": len(token_ids), "data_manifest": "results/sp100_cross_attention_2026-12-13/data_manifest.json"}
    elif mode == "synthetic":
        if task is None:
            raise ValueError("Synthetic mode requires task A-F")
        identity_seed = seed if task == "A" else None
        prices, membership = _load_prices_from_synthetic(task, seed, n_securities, identity_seed)
        validation_seed, test_seed = seed + 100_004, seed + 200_003
        validation_prices, validation_membership = _load_prices_from_synthetic(
            task, validation_seed, n_securities, identity_seed
        )
        test_prices, test_membership = _load_prices_from_synthetic(
            task, test_seed, n_securities, identity_seed
        )
        split = chronological_split(len(prices))
        token_ids = make_security_token_ids(membership, prices.index, split.train_end)
        data_info = {"dataset": "generated synthetic returns", "task": task, "rows": len(prices),
                     "securities": len(membership), "split": asdict(split),
                     "training_validation_test_trajectories": "independent generated price paths",
                     "trajectory_seeds": {"train": seed, "validation": validation_seed, "test": test_seed},
                     "task_A_fixed_winner_identity_seed": identity_seed,
                     "price_source": "synthetic generator; no external data or network access"}
    else:
        raise ValueError(mode)
    _write_manifest(run_dir, mode=mode, seed=seed, arch=arch, epochs=epochs,
                    args=argparse.Namespace(actors=actors, steps_per_epoch=steps_per_epoch,
                                            batches_per_epoch=batches_per_epoch,
                                            episode_steps=episode_steps, fee_bps=fee_bps,
                                            fixed_exploration_steps=5040), data_info=data_info)
    args = argparse.Namespace(
        actors=actors, steps_per_epoch=steps_per_epoch, batches_per_epoch=batches_per_epoch,
        episode_steps=episode_steps, fee_bps=fee_bps, seed=seed, epochs=epochs,
        fixed_exploration_steps=5040, exploration_strategy="stockfish_seeded_egreedy",
        val_interval=val_interval, checkpoint_interval=checkpoint_interval, log_interval=16,
        experiment_cls=OvernightExperiment, training_env_cls=OvernightTraceEnv,
        evaluation_env_cls=DynamicSP100Env, validation_prices=validation_prices,
        validation_membership=validation_membership,
    )
    if mode == "synthetic" and task == "E":
        args.training_env_cls = ShuffledSyntheticEnv
        args.evaluation_env_cls = ShuffledSyntheticEvalEnv
    OvernightTraceEnv.episode_rows.clear(); OvernightTraceEnv.action_rows.clear()
    OvernightTraceEnv.economic_action_rows.clear(); CriticDiagnosticExperiment.diagnostic_rows.clear()
    StockfishSeededEpsilonGreedy.distance_rows.clear()
    global _EXPLORATION_INSTANCE
    _EXPLORATION_INSTANCE = 0

    val_path = run_dir / "validation_history.csv"
    best_growth = -np.inf
    if resume and val_path.exists() and val_path.stat().st_size:
        prev = pd.read_csv(val_path)
        if len(prev):
            best_growth = float(prev.net_log_growth.max())
    else:
        val_path.write_text("")

    def evaluate_callback(experiment, optimizer_updates: int):
        completed_epochs = int(optimizer_updates // batches_per_epoch)
        val = run_policy(experiment, validation_prices, validation_membership, token_ids,
                         split.train_end - 1, split.validation_end - 1, args)
        metrics = metrics_with_behavior(val)
        metrics["net_log_growth"] = float(np.log(max(float(val.equity.iloc[-1]), 1e-12)))
        metrics["optimizer_updates"] = optimizer_updates
        metrics["completed_epochs"] = completed_epochs
        header = not val_path.exists() or val_path.stat().st_size == 0
        pd.DataFrame([metrics]).to_csv(val_path, mode="a", header=header, index=False)
        val.to_csv(run_dir / "validation" / "latest_full_validation.csv.gz", compression="gzip")
        best_file = run_dir / "best_validation.json"
        if metrics["net_log_growth"] > nonlocal_best[0]:
            nonlocal_best[0] = metrics["net_log_growth"]
            torch.save(experiment.accelerator.unwrap_model(experiment.policy).state_dict(),
                       run_dir / "checkpoints" / "best_validation_policy.pt")
            best_file.write_text(json.dumps(metrics, indent=2, default=float) + "\n")
            val.to_csv(run_dir / "validation" / "best_validation_daily.csv.gz", compression="gzip")
        if completed_epochs in MILESTONES:
            torch.save(experiment.accelerator.unwrap_model(experiment.policy).state_dict(),
                       run_dir / "checkpoints" / f"milestone_epoch_{completed_epochs}.pt")
        if completed_epochs % 10 == 0:
            print(f"VALIDATION {run_dir.name} epochs={completed_epochs} updates={optimizer_updates} "
                  f"net_log_growth={metrics['net_log_growth']:.5f} "
                  f"sharpe={metrics.get('sharpe', float('nan')):.3f} "
                  f"max_dd={metrics.get('max_drawdown_pct', float('nan')):.2f}%", flush=True)

    nonlocal_best = [best_growth]
    exp = _make_experiment(args, prices, membership, split, token_ids, output_dir,
                           critic_kind="entity_attention" if arch == "attention" else "entity")
    exp.attach_research(run_dir=run_dir, callback=evaluate_callback, resume=resume)
    run_meta = {"start_time_utc": datetime.now(timezone.utc).isoformat(),
                "pid": os.getpid(), "resume": resume, "target_epochs": epochs,
                "latest_before_start": _latest_resume_epoch(output_dir)}
    (run_dir / "active_run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    started = False
    start_t = time.perf_counter()
    try:
        exp.start(); started = True
        last_epoch = _latest_resume_epoch(output_dir) if resume else None
        if last_epoch is not None:
            exp.load_checkpoint(last_epoch, resume_training_state=True)
            # Stockfish RL stores the zero-based epoch after finishing it. Continue at
            # the following epoch so data collection/optimizer updates are not repeated.
            exp.epoch = last_epoch + 1
            print(f"RESUMED {run_dir.name} from completed_epoch={last_epoch + 1}", flush=True)
        elif not (run_dir / "checkpoints" / "initial_policy.pt").exists():
            torch.save(exp.accelerator.unwrap_model(exp.policy).state_dict(),
                       run_dir / "checkpoints" / "initial_policy.pt")
        exp.learn()
        # Stockfish RL's periodic cadence is zero-based, so also write a full resume
        # state at the last completed epoch (even when the run ends between
        # periodic checkpoint boundaries).
        if getattr(exp, "epoch", -1) >= 0:
            last_state = (Path(exp.ckpt_dir) / "training_states" /
                          f"{exp.run_name}_epoch_{exp.epoch}")
            if not last_state.exists():
                exp.save_checkpoint()
        final_updates = int(exp.grad_update_counter)
        completed_epochs = final_updates // batches_per_epoch
        if final_updates and (not val_path.exists() or
                              not len(pd.read_csv(val_path)) or
                              int(pd.read_csv(val_path).optimizer_updates.iloc[-1]) != final_updates):
            evaluate_callback(exp, final_updates)
        model = exp.accelerator.unwrap_model(exp.policy)
        torch.save(model.state_dict(), run_dir / "checkpoints" / "final_latest_policy.pt")
        if val_path.exists() and val_path.stat().st_size:
            hist = pd.read_csv(val_path)
            if len(hist):
                best = hist.loc[hist.net_log_growth.idxmax()].to_dict()
                (run_dir / "selected_checkpoint.json").write_text(json.dumps({
                    "criterion": "maximum deterministic full-validation net log growth",
                    "selected_completed_epochs": int(best["completed_epochs"]),
                    "selected_optimizer_updates": int(best["optimizer_updates"]),
                    "selected_metrics": best,
                    "checkpoint": "checkpoints/best_validation_policy.pt",
                    "development_test_used_for_selection": False,
                }, indent=2, default=float) + "\n")
        # Development test is evaluated only after training and checkpoint
        # selection, at the predefined duration milestones plus the selected
        # validation checkpoint. Test results never feed back into selection.
        selected_epoch = None
        selected_path = run_dir / "checkpoints" / "best_validation_policy.pt"
        if selected_path.exists() and (run_dir / "selected_checkpoint.json").exists():
            selected_epoch = int(json.loads((run_dir / "selected_checkpoint.json").read_text())[
                "selected_completed_epochs"])
        candidate_epochs = sorted({0} | set(e for e in MILESTONES if e <= completed_epochs) |
                                  ({selected_epoch} if selected_epoch is not None else set()))
        test_metrics = []
        for candidate_epoch in candidate_epochs:
            checkpoint = (run_dir / "checkpoints" / "initial_policy.pt" if candidate_epoch == 0 else
                          selected_path if candidate_epoch == selected_epoch else
                          run_dir / "checkpoints" / f"milestone_epoch_{candidate_epoch}.pt")
            if not checkpoint.exists():
                continue
            model.load_state_dict(torch.load(checkpoint, map_location=exp.DEVICE, weights_only=True))
            test = run_policy(exp, test_prices, test_membership, token_ids,
                              split.validation_end - 1, split.test_end - 1, args)
            label = ("untrained_initial" if candidate_epoch == 0 else
                     "selected_validation" if candidate_epoch == selected_epoch else f"epoch_{candidate_epoch}")
            test.to_csv(run_dir / "test_milestones" / f"{label}_daily.csv.gz", compression="gzip")
            test_metrics.append({"checkpoint_label": label, "checkpoint_epoch": candidate_epoch,
                                 **metrics_with_behavior(test)})
        pd.DataFrame(test_metrics).to_csv(run_dir / "test_milestones" / "metrics.csv", index=False)
        if selected_path.exists():
            model.load_state_dict(torch.load(selected_path, map_location=exp.DEVICE, weights_only=True))
        if mode == "historical":
            test = run_policy(exp, prices, membership, token_ids,
                              split.validation_end - 1, split.test_end - 1, args)
            test.to_csv(run_dir / "selected_test_daily.csv.gz", compression="gzip")
            (run_dir / "selected_test_metrics.json").write_text(
                json.dumps(metrics_with_behavior(test), indent=2, default=float) + "\n")
            weight_statistics(test, membership).to_csv(run_dir / "selected_stock_weights.csv", index=False)
        elif mode == "synthetic":
            selected_test = run_policy(exp, test_prices, test_membership, token_ids,
                                       split.validation_end - 1, split.test_end - 1, args)
            selected_test.to_csv(run_dir / "selected_test_daily.csv.gz", compression="gzip")
            result = synthetic_benchmarks(task, test_prices, test_membership, split, token_ids, args,
                                          run_dir, interval="test")
            result["Stockfish RL validation-selected policy on test"] = metrics_with_behavior(selected_test)
            (run_dir / "synthetic_benchmarks.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
            validation_refs = synthetic_benchmarks(
                task, validation_prices, validation_membership, split, token_ids, args,
                run_dir, interval="validation",
            )
            validation_refs["Stockfish RL validation selected"] = metrics_with_behavior(
                pd.read_csv(run_dir / "validation" / "best_validation_daily.csv.gz", index_col=0)
            )
            (run_dir / "validation_benchmarks.json").write_text(
                json.dumps(validation_refs, indent=2, default=float) + "\n"
            )
        action_path = run_dir / "exploration_actions.csv.gz"
        action_jsonl = run_dir / "logs" / "exploration_actions.jsonl"
        if action_jsonl.exists() and action_jsonl.stat().st_size:
            pd.read_json(action_jsonl, lines=True).to_csv(action_path, index=False, compression="gzip")
        elif OvernightTraceEnv.economic_action_rows:
            pd.DataFrame(OvernightTraceEnv.economic_action_rows).to_csv(action_path, index=False, compression="gzip")
        if OvernightTraceEnv.episode_rows:
            ep_path = run_dir / "training_episodes.csv"
            pd.DataFrame(OvernightTraceEnv.episode_rows).to_csv(
                ep_path, index=False, mode="a" if resume and ep_path.exists() else "w",
                header=not (resume and ep_path.exists()))
        distance_path = run_dir / "exploration_actor_distance.csv.gz"
        distance_jsonl = run_dir / "logs" / "exploration_actor_distance.jsonl"
        if distance_jsonl.exists() and distance_jsonl.stat().st_size:
            pd.read_json(distance_jsonl, lines=True).to_csv(distance_path, index=False, compression="gzip")
        elif StockfishSeededEpsilonGreedy.distance_rows:
            pd.DataFrame(StockfishSeededEpsilonGreedy.distance_rows).to_csv(
                distance_path, index=False, compression="gzip")
        # Persist the diagnostic stream as a columnar file for convenient analysis.
        diag_jsonl = run_dir / "logs" / "update_diagnostics.jsonl"
        if diag_jsonl.exists():
            diagnostic = pd.read_json(diag_jsonl, lines=True)
            diagnostic.to_csv(run_dir / "training_diagnostics.csv.gz", index=False, compression="gzip")
        elapsed = time.perf_counter() - start_t
        perf = {"training_plus_evaluation_seconds_this_process": elapsed,
                "completed_epochs": completed_epochs, "optimizer_updates": final_updates,
                "environment_interactions_per_epoch": actors * steps_per_epoch,
                "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
        (run_dir / "resource_usage.json").write_text(json.dumps(perf, indent=2) + "\n")
        run_meta.update({"finish_time_utc": datetime.now(timezone.utc).isoformat(), **perf})
        (run_dir / "active_run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        print(f"FINISHED {run_dir.name}: epochs={completed_epochs} updates={final_updates} wall={elapsed/60:.1f}min", flush=True)
        return run_meta
    finally:
        exp.close_research_logs()
        for cls, name in ((OvernightTraceEnv, "economic_action_stream"),
                          (StockfishSeededEpsilonGreedy, "distance_stream")):
            stream = getattr(cls, name, None)
            if stream is not None:
                stream.flush(); stream.close(); setattr(cls, name, None)
        _compress_jsonl(run_dir / "logs" / "exploration_actions.jsonl")
        _compress_jsonl(run_dir / "logs" / "exploration_actor_distance.jsonl")
        if started and hasattr(exp.accelerator, "end_training"):
            exp.accelerator.end_training()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("historical", "synthetic"), required=True)
    p.add_argument("--task", choices=tuple("ABCDEF"))
    p.add_argument("--architecture", choices=("pooled", "attention"), default="pooled")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=252)
    p.add_argument("--batches-per-epoch", type=int, default=16)
    p.add_argument("--episode-steps", type=int, default=252)
    p.add_argument("--fee-bps", type=float, default=5)
    p.add_argument("--n-securities", type=int, default=4)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--val-interval", type=int, default=10)
    p.add_argument("--checkpoint-interval", type=int, default=10)
    args = p.parse_args()
    configure_torch_gpu_budget()
    run_experiment(mode=args.mode, task=args.task, arch=args.architecture, seed=args.seed,
                   epochs=args.epochs, run_dir=args.run_dir, output_dir=args.output_dir,
                   resume=args.resume, actors=args.actors, steps_per_epoch=args.steps_per_epoch,
                   batches_per_epoch=args.batches_per_epoch, episode_steps=args.episode_steps,
                   fee_bps=args.fee_bps, n_securities=args.n_securities, val_interval=args.val_interval,
                   checkpoint_interval=args.checkpoint_interval)


if __name__ == "__main__":
    main()
