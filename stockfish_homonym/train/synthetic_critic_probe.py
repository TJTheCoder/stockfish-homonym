"""Evaluate synthetic-market critic rankings without changing the policy."""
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
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights
from stockfish_homonym.train.overnight_research import SyntheticSpec, synthetic_market
from stockfish_homonym.train.sp100_experiment import (
    PolicyRunner, SECURITY_CAPACITY, _make_experiment, make_security_token_ids,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


def _portfolio_rewards(env, weights, horizon: int, gamma: float) -> float:
    """Discounted log rewards for daily rebalance to one fixed target portfolio.

    The first action starts from the policy's current holdings. The continuation
    policy rebalances to the same security and cash weights at every close.
    """
    equity = max(float(env._cash + sum(env._asset_values.values())), 1e-12)
    old_values = dict(env._asset_values)
    cash_value = float(env._cash)
    rewards = []
    for offset in range(horizon):
        idx = env._index + offset
        if idx + 1 >= len(env.dates):
            break
        total_before = max(cash_value + sum(old_values.values()), 1e-12)
        target_values = {sid: float(weight) * total_before for sid, weight in weights.items()}
        for _ in range(16):
            turnover = sum(abs(target_values.get(s, 0.0) - old_values.get(s, 0.0))
                           for s in set(target_values) | set(old_values)) / total_before
            post_fee = total_before * max(1e-12, 1.0 - turnover * env.fee_rate)
            target_values = {sid: float(weight) * post_fee for sid, weight in weights.items()}
        turnover = sum(abs(target_values.get(s, 0.0) - old_values.get(s, 0.0))
                       for s in set(target_values) | set(old_values)) / total_before
        post_fee = total_before * max(1e-12, 1.0 - turnover * env.fee_rate)
        cash_value = max(0.0, post_fee - sum(target_values.values()))
        marked = cash_value
        next_values = {}
        current_prices, next_prices = env._prices[idx], env._prices[idx + 1]
        for sid, value in target_values.items():
            col = env._active_columns[sid]
            p0, p1 = current_prices[col], next_prices[col]
            if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                next_value = value * (p1 / p0)
            else:
                next_value = 0.0
            next_values[sid] = next_value
            marked += next_value
        reward = float(np.log(max(marked / max(equity, 1e-12), 1e-12)) * 100.0)
        rewards.append(reward)
        old_values = next_values
        equity = marked
        cash_value = max(0.0, equity - sum(old_values.values()))
    return float(sum((gamma ** t) * reward for t, reward in enumerate(rewards)))


def _scenario_actions(obs, actor_raw, winner_id, rng):
    eligible = obs["trade_eligible_mask"].astype(bool)
    slots = np.flatnonzero(eligible)
    momentum = obs["stock_features"][:, 2]
    prefs = np.zeros(SECURITY_CAPACITY, dtype=np.float32)
    prefs[eligible] = 1.0
    momentum_prefs = np.maximum(momentum, 0.0) * eligible
    if momentum_prefs.sum() <= 1e-8:
        momentum_prefs = eligible.astype(np.float32)
    top = np.zeros(SECURITY_CAPACITY, dtype=np.float32)
    bottom = np.zeros(SECURITY_CAPACITY, dtype=np.float32)
    winner = np.zeros(SECURITY_CAPACITY, dtype=np.float32)
    if len(slots):
        top[int(slots[np.argmax(momentum[slots])])] = 1.0
        bottom[int(slots[np.argmin(momentum[slots])])] = 1.0
        names = obs.get("security_ids")
        # security IDs are model token IDs; derive the slot by matching the
        # environment's active ordering at the call site if a winner is given.
        winner = top.copy()
    random_preferences = rng.random(SECURITY_CAPACITY).astype(np.float32) * eligible
    actor_box = np.clip((np.asarray(actor_raw).reshape(-1) + 1.0) * 0.5, 0.0, 1.0)
    return {
        "all_cash": np.r_[1.0, np.zeros(SECURITY_CAPACITY, np.float32)],
        "fully_invested_equal": np.r_[0.0, prefs],
        "half_cash_equal": np.r_[0.5, 0.5 * prefs],
        "quarter_exposure_equal": np.r_[0.75, 0.25 * prefs],
        "momentum_weighted": np.r_[0.0, momentum_prefs],
        "top_momentum": np.r_[0.0, top],
        "bottom_momentum": np.r_[0.0, bottom],
        "known_winner": np.r_[0.0, winner],
        "random_diversified": np.r_[0.0, random_preferences],
        "actor": actor_box,
    }


def run_probe(*, task: str, seed: int, n_securities: int, architecture: str,
              checkpoint: Path, output: Path, sample_every: int = 25):
    configure_torch_gpu_budget()
    train_prices, membership = synthetic_market(SyntheticSpec(
        task=task, seed=seed, n_securities=n_securities, winner_seed=seed if task == "A" else None
    ))
    validation_seed = seed + 100_004
    validation_prices, validation_membership = synthetic_market(SyntheticSpec(
        task=task, seed=validation_seed, n_securities=n_securities,
        winner_seed=seed if task == "A" else None,
    ))
    split = chronological_split(len(train_prices))
    token_ids = make_security_token_ids(membership, train_prices.index, split.train_end)
    output.mkdir(parents=True, exist_ok=True)
    experiment_args = SimpleNamespace(
        episode_steps=252, actors=1, fee_bps=5.0, seed=seed, epochs=1,
        steps_per_epoch=8, batches_per_epoch=1, fixed_exploration_steps=5040,
        exploration_strategy="stockfish_seeded_egreedy", val_interval=10,
        checkpoint_interval=10, log_interval=16, validation_prices=validation_prices,
        validation_membership=validation_membership,
    )
    temp_output = tempfile.mkdtemp(prefix="stockfish_synthetic_critic_")
    experiment = _make_experiment(
        experiment_args, train_prices, membership, split, token_ids, temp_output,
        critic_kind="entity_attention" if architecture == "attention" else "entity",
    )
    started = False
    try:
        experiment.start(); started = True
        model = experiment.accelerator.unwrap_model(experiment.policy)
        model.load_state_dict(torch.load(checkpoint, map_location=experiment.DEVICE, weights_only=True), strict=True)
        model.eval()
        runner = PolicyRunner(model, experiment.DEVICE); runner.reset()
        env = DynamicSP100Env(
            validation_prices, validation_membership, train_end=split.train_end,
            capacity=SECURITY_CAPACITY, start_index=split.train_end - 1,
            stop_index=split.validation_end - 1, episode_steps=split.validation_end - split.train_end,
            fee_bps=5.0, security_token_ids=token_ids, seed=seed,
        )
        obs, _ = env.reset(seed=seed, options={"start_index": split.train_end - 1})
        obs_hist, rl2_hist, time_hist = [], [], []
        rows, tick, done = [], 0, False
        rng = np.random.default_rng(seed + 77)
        winner_id = f"SYN-{int(np.random.default_rng(seed).integers(n_securities)):03d}" if task == "A" else None
        while not done:
            rl2_hist.append(np.r_[runner.last_reward, runner.last_action].astype(np.float32))
            time_hist.append(tick)
            obs_hist.append({key: np.array(value, copy=True) for key, value in obs.items()})
            actor_raw = runner(obs)
            if tick > 128 and tick % sample_every == 0:
                window_obs = obs_hist[-128:]
                torch_obs = {key: torch.as_tensor(np.stack([o[key] for o in window_obs], axis=0),
                                                 device=experiment.DEVICE).unsqueeze(0)
                             for key in window_obs[0]}
                rl2 = torch.as_tensor(np.asarray(rl2_hist[-128:], np.float32),
                                      device=experiment.DEVICE).unsqueeze(0)
                times = torch.as_tensor(np.asarray(time_hist[-128:], np.int64),
                                        device=experiment.DEVICE).view(1, -1, 1)
                with torch.no_grad():
                    encoded = model.tstep_encoder(obs=torch_obs, rl2s=rl2)
                    states, _ = model.traj_encoder(seq=encoded, time_idxs=times, hidden_state=None)
                obs_one = {key: value[:, -1:] for key, value in torch_obs.items()}
                state_one = states[:, -1:]
                scenarios = _scenario_actions(obs, actor_raw, winner_id, rng)
                slots = env._ordered_slots(env._index)
                eligible = obs["trade_eligible_mask"].astype(bool)
                if winner_id is not None and winner_id in slots:
                    best = np.zeros(SECURITY_CAPACITY, dtype=np.float32)
                    best[slots.index(winner_id)] = 1.0
                    scenarios["known_winner"] = np.r_[0.0, best]
                box_actions = np.stack(list(scenarios.values()))
                raw_actions = torch.as_tensor(box_actions * 2.0 - 1.0, device=experiment.DEVICE)
                n_scenarios, n_gammas = len(scenarios), len(model.gammas)
                raw_actions = raw_actions.view(n_scenarios, 1, 1, 1, -1).expand(-1, 1, 1, n_gammas, -1)
                with torch.no_grad():
                    q_tensor = model.critics(state_one, raw_actions, obs=obs_one)
                # EntityAwareCritic returns [K,B,L,C,G,quantile], so gamma
                # follows the ensemble axis (axis 4), not axis 3.
                gamma_axis = 4
                if q_tensor.ndim <= gamma_axis or q_tensor.shape[gamma_axis] != n_gammas:
                    raise RuntimeError(f"Unexpected critic output shape {tuple(q_tensor.shape)}")
                q_by_gamma = q_tensor.movedim(gamma_axis, 1).reshape(n_scenarios, n_gammas, -1)
                q_mean = q_by_gamma.mean(dim=2).cpu().numpy()
                q_spread = q_by_gamma.std(dim=2, unbiased=False).cpu().numpy()
                for scenario_idx, (name, box) in enumerate(scenarios.items()):
                    _, target_weights = hierarchical_cash_equity_weights(
                        box, slots, eligible, capacity=SECURITY_CAPACITY
                    )
                    row = {"tick": tick, "date": str(validation_prices.index[env._index].date()),
                           "scenario": name, "target_exposure": float(sum(target_weights.values()))}
                    for gamma_idx, gamma in enumerate(model.gammas):
                        row[f"gamma_head_{gamma_idx}"] = float(gamma)
                        row[f"q_gamma_head_{gamma_idx}"] = float(q_mean[scenario_idx, gamma_idx])
                        row[f"q_ensemble_sd_gamma_head_{gamma_idx}"] = float(q_spread[scenario_idx, gamma_idx])
                        for horizon in (1, 5, 20):
                            row[f"realized_discounted_h{horizon}_gamma_head_{gamma_idx}"] = _portfolio_rewards(
                                env, target_weights, horizon, float(gamma)
                            )
                    rows.append(row)
            box_actor = np.clip((np.asarray(actor_raw).reshape(-1) + 1.0) * 0.5, 0.0, 1.0)
            obs, reward, terminated, truncated, _ = env.step(box_actor)
            runner.record(actor_raw, reward); tick += 1; done = terminated or truncated
        env.close()
    finally:
        if started and hasattr(experiment.accelerator, "end_training"):
            experiment.accelerator.end_training()

    frame = pd.DataFrame(rows)
    frame.to_csv(output / "critic_scenarios.csv.gz", index=False, compression="gzip")
    summaries = []
    for gamma_idx, gamma in enumerate(model.gammas):
        qcol = f"q_gamma_head_{gamma_idx}"
        for horizon in (1, 5, 20):
            rcol = f"realized_discounted_h{horizon}_gamma_head_{gamma_idx}"
            corr = []
            for _, group in frame.groupby("date"):
                q_rank, r_rank = group[qcol].rank(method="average"), group[rcol].rank(method="average")
                value = q_rank.corr(r_rank)
                if pd.notna(value):
                    corr.append(float(value))
            summaries.append({"gamma_head_index": gamma_idx, "gamma": float(gamma), "horizon_sessions": horizon,
                              "evaluated_states": int(frame.date.nunique()),
                              "mean_within_state_spearman": float(np.mean(corr)) if corr else None,
                              "median_within_state_spearman": float(np.median(corr)) if corr else None,
                              "q_mean_by_scenario": frame.groupby("scenario")[qcol].mean().to_dict(),
                              "realized_discounted_return_by_scenario": frame.groupby("scenario")[rcol].mean().to_dict()})
    summary = {"task": task, "seed": seed, "architecture": architecture,
               "checkpoint": str(checkpoint), "continuation_policy": "daily rebalance to the selected action's fixed target weights",
               "results_by_gamma_and_horizon": summaries}
    (output / "critic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple("ABCDEF"), default="A")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-securities", type=int, default=4)
    parser.add_argument("--architecture", choices=("pooled", "attention"), default="pooled")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-every", type=int, default=25)
    args = parser.parse_args()
    run_probe(task=args.task, seed=args.seed, n_securities=args.n_securities,
              architecture=args.architecture, checkpoint=args.checkpoint,
              output=args.output, sample_every=args.sample_every)


if __name__ == "__main__":
    main()
