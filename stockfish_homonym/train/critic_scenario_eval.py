"""Score controlled whole-portfolio alternatives with a trained entity critic."""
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
from stockfish_homonym.data_sp100 import load_membership_proxy
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights
from stockfish_homonym.train.sp100_experiment import (
    PolicyRunner, SECURITY_CAPACITY, _make_experiment, make_security_token_ids,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


def _hypothetical_step(env, box_action):
    obs = env._obs()
    slots = env._ordered_slots(env._index)
    cash_target, weights = hierarchical_cash_equity_weights(
        box_action, slots, obs["trade_eligible_mask"].astype(bool), capacity=env.capacity,
    )
    old = dict(env._asset_values)
    equity = max(float(env._cash + sum(old.values())), 1e-12)
    values = {sid: w * equity for sid, w in weights.items()}
    for _ in range(16):
        turnover = sum(abs(values.get(s, 0.0) - old.get(s, 0.0)) for s in set(values) | set(old)) / equity
        net = equity * (1.0 - turnover * env.fee_rate)
        values = {sid: w * net for sid, w in weights.items()}
    turnover = sum(abs(values.get(s, 0.0) - old.get(s, 0.0)) for s in set(values) | set(old)) / equity
    net = equity * max(1e-12, 1.0 - turnover * env.fee_rate)
    cash = max(0.0, net - sum(w * net for w in weights.values()))
    current, nxt = env._prices[env._index], env._prices[env._index + 1]
    marked = 0.0
    for sid, weight in weights.items():
        col = env._active_columns[sid]
        p0, p1 = current[col], nxt[col]
        if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
            marked += weight * net * (p1 / p0)
    return float(np.log1p(max((cash + marked) / equity - 1.0, -0.999999999)) * 100.0)


def main():
    configure_torch_gpu_budget()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", default="data/sp100_proxy/security_price_panel.csv")
    p.add_argument("--membership", default="data/sp100_proxy/membership_quarterly.csv")
    p.add_argument("--weights", default="results/sp100_entity_critic_2026-12-13/policy_state_dict.pt")
    p.add_argument("--out", default="results/sp100_entity_critic_2026-12-13/critic_scenarios.csv")
    p.add_argument("--sample-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--critic-kind", choices=("entity", "entity_attention"), default="entity")
    args = p.parse_args()
    prices = pd.read_csv(args.panel, index_col=0, parse_dates=True)
    membership, _ = load_membership_proxy(args.membership)
    split = chronological_split(len(prices)); token_ids = make_security_token_ids(membership, prices.index, split.train_end)
    tmp = tempfile.mkdtemp(prefix="stockfish_critic_probe_")
    exp_args = SimpleNamespace(episode_steps=252, actors=1, fee_bps=5.0, seed=args.seed,
                               epochs=1, steps_per_epoch=8, batches_per_epoch=1)
    exp = _make_experiment(exp_args, prices, membership, split, token_ids, tmp, critic_kind=args.critic_kind)
    started = False
    try:
        exp.start(); started = True
        model = exp.accelerator.unwrap_model(exp.policy)
        state_dict = torch.load(args.weights, map_location=exp.DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval(); runner = PolicyRunner(model, exp.DEVICE); runner.reset()
        env = DynamicSP100Env(prices, membership, train_end=split.train_end, capacity=SECURITY_CAPACITY,
                              start_index=split.validation_end-1, stop_index=split.test_end-1,
                              episode_steps=split.test_end-split.validation_end,
                              fee_bps=5.0, security_token_ids=token_ids, seed=args.seed)
        obs, _ = env.reset(seed=args.seed, options={"start_index": split.validation_end-1})
        obs_hist, rl2_hist, time_hist, rows = [], [], [], []
        tick = 0; done = False
        generator = np.random.default_rng(77)
        device = exp.DEVICE
        while not done:
            rl2_now = np.r_[runner.last_reward, runner.last_action].astype(np.float32)
            action_raw = runner(obs)
            obs_hist.append({k: np.array(v, copy=True) for k, v in obs.items()})
            rl2_hist.append(rl2_now); time_hist.append(tick)
            if tick % args.sample_every == 0 and tick > 128:
                window_obs = obs_hist[-128:]
                window_rl2 = np.asarray(rl2_hist[-128:], np.float32)
                window_times = np.asarray(time_hist[-128:], np.int64)
                torch_obs = {k: torch.as_tensor(np.stack([o[k] for o in window_obs]), device=device).unsqueeze(0)
                             for k in window_obs[0]}
                rl2 = torch.as_tensor(window_rl2, device=device).unsqueeze(0)
                times = torch.as_tensor(window_times, device=device).view(1, -1, 1)
                with torch.no_grad():
                    encoded = model.tstep_encoder(obs=torch_obs, rl2s=rl2)
                    states, _ = model.traj_encoder(seq=encoded, time_idxs=times, hidden_state=None)
                # Match the most recent context entry in the critic input.
                obs_one = {k: v[:, -1:] for k, v in torch_obs.items()}
                state_one = states[:, -1:]
                eligible = obs["trade_eligible_mask"].astype(bool)
                active_n = int(eligible.sum())
                prefs = np.zeros(SECURITY_CAPACITY, np.float32)
                prefs[eligible] = 1.0
                m20 = obs["stock_features"][:, 2]
                momentum = np.maximum(m20, 0.0) * eligible
                if momentum.sum() <= 1e-8: momentum = eligible.astype(np.float32)
                concentrated = np.zeros_like(prefs)
                if active_n:
                    concentrated[int(np.argmax(np.where(eligible, m20, -1e9)))] = 1.0
                rand_pref = generator.random(SECURITY_CAPACITY).astype(np.float32) * eligible
                actor_box = np.clip((action_raw + 1.0) * .5, 0.0, 1.0)
                box_scenarios = {
                    "all_cash": np.r_[1.0, np.zeros(SECURITY_CAPACITY, np.float32)],
                    "fully_invested_equal_weight": np.r_[0.0, prefs],
                    "half_cash_equal_weight": np.r_[1.0, prefs],
                    "momentum_weighted": np.r_[0.0, momentum],
                    "concentrated_top_momentum": np.r_[0.0, concentrated],
                    "random_diversified": np.r_[0.0, rand_pref],
                    "actor": actor_box,
                }
                rows_day = []
                G = len(model.gammas)
                raw_actions = torch.as_tensor(np.stack(list(box_scenarios.values())) * 2.0 - 1.0,
                                              device=device, dtype=torch.float32)
                raw_actions = raw_actions.view(len(box_scenarios), 1, 1, 1, -1).expand(-1, 1, 1, G, -1)
                with torch.no_grad():
                    q = model.critics(state_one, raw_actions, obs=obs_one).mean(dim=(3,4,5)).reshape(-1).cpu().numpy()
                for (name, box), qval in zip(box_scenarios.items(), q):
                    realized = _hypothetical_step(env, box)
                    rows_day.append({"date": str(prices.index[env._index].date()), "scenario": name,
                                     "critic_q_mean_over_critics_gammas": float(qval),
                                     "next_session_net_log_return_pct": realized,
                                     "target_exposure": (float(box[1:][eligible].mean()) /
                                         max(1e-12, float(box[0]) + float(box[1:][eligible].mean()))) if active_n else 0.0})
                rows.extend(rows_day)
            obs, reward, terminated, truncated, info = env.step(np.clip((action_raw + 1.0) * .5, 0, 1))
            runner.record(action_raw, reward); tick += 1; done = terminated or truncated
        env.close()
    finally:
        if started and hasattr(exp.accelerator, "end_training"): exp.accelerator.end_training()
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    pivot_q = frame.pivot(index="date", columns="scenario", values="critic_q_mean_over_critics_gammas")
    pivot_r = frame.pivot(index="date", columns="scenario", values="next_session_net_log_return_pct")
    # Rank then Pearson-correlation computes Spearman without SciPy.
    corrs = [pivot_q.loc[d].rank(method="average").corr(pivot_r.loc[d].rank(method="average"))
             for d in pivot_q.index]
    summary = {"evaluated_states": int(pivot_q.shape[0]), "scenarios_per_state": int(pivot_q.shape[1]),
               "mean_within_state_spearman_q_vs_next_session_reward": float(np.nanmean(corrs)),
               "median_within_state_spearman_q_vs_next_session_reward": float(np.nanmedian(corrs)),
               "q_mean_by_scenario": pivot_q.mean().to_dict(), "next_reward_mean_by_scenario": pivot_r.mean().to_dict()}
    Path(args.out).with_name("critic_scenario_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
