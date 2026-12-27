"""Train and evaluate the Stockfish RL MultiBinary manager on the cached S&P 500 panel."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from stockfish_homonym import rl
import gin
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stockfish_homonym.rl import cli_utils
from stockfish_homonym.rl.envs import MarketRLWrapper
from stockfish_homonym.rl.loading import DiskTrajDataset
from stockfish_homonym.rl.nets.transformer import VanillaAttention

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_large_universe import load_or_download_large_universe
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.hierarchy import RLBinaryExploration, ManagerCycleEnv
from stockfish_homonym.env.manager_agent import EntityManagerAgent
from stockfish_homonym.env.manager_model import EntitySelectionCritic, EquivariantManagerActor
from stockfish_homonym.env.entity_encoder import SecuritySetTstepEncoder
from stockfish_homonym.train.quant_factor_research import portfolio_frame
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget

OBS_KEYS = ["stock_features", "security_ids", "active_mask", "price_valid_mask",
            "trade_eligible_mask", "global_features"]


def make_membership(roster: pd.DataFrame, first_date: pd.Timestamp) -> pd.DataFrame:
    known = (pd.Timestamp(first_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "security_id": roster.ticker.astype(str), "ticker": roster.ticker.astype(str),
        "company_name": roster.company_name.astype(str), "snapshot_date": known,
        "known_from": known,
    })


def make_env(prices, membership, token_ids, *, train_end, start, stop, seed, episode_days=252):
    market = DynamicSP100Env(
        prices, membership, train_end=train_end, capacity=512, start_index=start,
        stop_index=stop, episode_steps=min(episode_days, stop-start), fee_bps=5.0,
        security_token_ids=token_ids, seed=seed,
    )
    return ManagerCycleEnv(market, cycle_days=5, exposure=0.75, daily_gamma=0.99)


class Runner:
    def __init__(self, model, device, selection_mode="threshold", top_k=8):
        self.model, self.device = model, device
        self.selection_mode, self.top_k = selection_mode, int(top_k)
        self.hidden = None
        self.last_action = np.zeros(512, dtype=np.float32)
        self.last_reward, self.time = 0.0, 0

    def reset(self):
        self.hidden = self.model.init_hidden_state(1, self.device)
        self.last_action.fill(0)
        self.last_reward, self.time = 0.0, 0

    @torch.no_grad()
    def act(self, obs):
        data = {k: torch.as_tensor(v, device=self.device).unsqueeze(0).unsqueeze(0) for k, v in obs.items()}
        rl2 = torch.as_tensor(np.r_[self.last_reward, self.last_action][None, None], device=self.device, dtype=torch.float32)
        t = torch.tensor([[[self.time]]], device=self.device, dtype=torch.long)
        if self.selection_mode in {"threshold", "bernoulli"}:
            action, self.hidden = self.model.get_actions(
                data, rl2, t, self.hidden, sample=(self.selection_mode == "bernoulli"))
            action = action[0, -1].detach().cpu().numpy().astype(np.int8)
        elif self.selection_mode == "topk":
            embedded, self.hidden = self.model.get_state_embedding(data, rl2, t, self.hidden)
            dist = self.model.actor(embedded, straight_from_obs={k: data[k] for k in self.model.pass_obs_keys_to_actor})
            probs = dist.probs[0, -1, -1]
            eligible = data["trade_eligible_mask"][0, -1].bool()
            indices = torch.nonzero(eligible, as_tuple=False).flatten()
            action = torch.zeros_like(eligible, dtype=torch.int8)
            k = min(self.top_k, len(indices))
            if k:
                chosen = indices[torch.topk(probs[indices], k=k).indices]
                action[chosen] = 1
            action = action.cpu().numpy()
        else:
            raise ValueError(self.selection_mode)
        self.time += 1
        return action

    def record(self, action, reward):
        self.last_action[:] = action
        self.last_reward = float(reward)


def eval_manager(model, device, prices, membership, token_ids, train_end, start, stop, seed,
                 selection_mode="threshold"):
    env = make_env(prices, membership, token_ids, train_end=train_end, start=start, stop=stop,
                   seed=seed, episode_days=stop-start)
    obs, _ = env.reset(seed=seed, options={"start_index": start})
    runner = Runner(model, device, selection_mode=selection_mode)
    runner.reset()
    daily, decisions = [], []
    done = False
    while not done:
        action = runner.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        runner.record(action, reward)
        decisions.append({"date": str(env.market.dates[env.market._index].date()),
                          "selected_count": int(action.sum()),
                          "selected_ids": json.dumps(info["selected_security_ids"]),
                          "cycle_days": info["daily_steps"]})
        daily.extend(info["daily_infos"])
        done = bool(terminated or truncated)
    env.close()
    frame = pd.DataFrame(daily)
    if "date" in frame:
        frame = frame.set_index("date")
    frame.index = pd.to_datetime(frame.index)
    return frame, pd.DataFrame(decisions)


def train(args):
    configure_torch_gpu_budget()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    roster, prices, data_manifest = load_or_download_large_universe(args.data)
    prices = prices.dropna(axis=1, how="all").sort_index()
    roster = roster.loc[roster.ticker.isin(prices.columns)].reset_index(drop=True)
    # Add two broad-market price series for features and benchmarks; they are
    # not manager-selectable because they are absent from the roster IDs.
    n = len(prices)
    train_end, val_end = int(.6*n), int(.8*n)
    membership = make_membership(roster, prices.index[0])
    token_ids = {ticker: i + 2 for i, ticker in enumerate(sorted(roster.ticker.astype(str)))}
    gin.clear_config()
    config = {}
    tstep = cli_utils.switch_tstep_encoder(
        config, "security_set", n_security_ids=len(token_ids)+2, n_numeric=12, n_global=10,
        d_model=64, n_heads=4, n_layers=1, extra_emb_dim=16, dropout=0.0,
        d_ff=128, cross_attention=False,
    )
    traj = cli_utils.switch_traj_encoder(config, "transformer", memory_size=128, layers=2, pos_emb="rope")
    config[f"{traj.__module__}.{traj.__name__}.attention_type"] = VanillaAttention
    for cls, params in (
        (EquivariantManagerActor, dict(n_security_ids=len(token_ids)+2, n_numeric=12, n_global=10,
                                       d_model=64, n_heads=4, n_layers=1, d_ff=128, target_cardinality=8.0,
                                       momentum_prior_scale=args.momentum_prior_scale,
                                       selection_persistence_prior=args.selection_persistence_prior,
                                       cardinality_calibration=args.cardinality_calibration)),
        (EntitySelectionCritic, dict(n_security_ids=len(token_ids)+2, n_numeric=12, n_global=10,
                                     d_model=64, n_heads=4, n_layers=1, d_ff=128, d_hidden=128,
                                     output_bins=128, min_return=-500.0, max_return=500.0)),
    ):
        for key, value in params.items():
            config[f"{cls.__module__}.{cls.__name__}.{key}"] = value
    agent = cli_utils.switch_agent(
        config, "entity_manager", actor_type=EquivariantManagerActor,
        critic_type=EntitySelectionCritic, pass_obs_keys_to_actor=OBS_KEYS,
        online_coeff=0.0, offline_coeff=1.0, use_multigamma=False,
        gamma=0.99**5, num_critics=2, num_critics_td=1,
        num_actions_for_value_in_actor_loss=2,
        num_actions_for_value_in_critic_loss=2, reward_multiplier=1.0,
    )
    exploration = cli_utils.switch_exploration(
        config, "stockfish_binary", seed=args.seed, eps_start=.7, eps_end=.10,
        steps_anneal=args.epochs * args.steps_per_epoch,
    )
    cli_utils.use_config(config)
    tr_envs = [lambda s=args.seed+i: MarketRLWrapper(make_env(
        prices, membership, token_ids, train_end=train_end, start=250,
        stop=train_end, seed=s, episode_days=args.episode_days), env_name="SP500ManagerTrain") for i in range(args.actors)]
    va_envs = [lambda s=args.seed+1000+i: MarketRLWrapper(make_env(
        prices, membership, token_ids, train_end=train_end, start=train_end,
        stop=val_end, seed=s, episode_days=min(args.episode_days, val_end-train_end)), env_name="SP500ManagerValidation") for i in range(args.actors)]
    exp = rl.Experiment(
        run_name="sp500_entity_manager", ckpt_base_dir=str(out),
        max_seq_len=64, traj_save_len=64,
        dataset=DiskTrajDataset(str(out), "sp500_entity_manager", dset_max_size=500, dset_min_size=0),
        tstep_encoder_type=tstep, traj_encoder_type=traj, agent_type=agent,
        make_train_env=tr_envs, make_val_env=va_envs, parallel_actors=args.actors,
        env_mode="sync", exploration_wrapper_type=exploration,
        sample_actions_train=True, sample_actions_val=False, log_to_wandb=False,
        epochs=args.epochs, train_timesteps_per_epoch=args.steps_per_epoch,
        train_batches_per_epoch=args.batches_per_epoch, batch_size=2,
        dloader_workers=0, val_interval=max(1, args.epochs//5),
        ckpt_interval=max(1, args.epochs//5), log_interval=100,
        val_timesteps_per_epoch=max(64, args.episode_days // 5 + 2), mixed_precision="no", verbose=False,
    )
    exp.start()
    model = exp.accelerator.unwrap_model(exp.policy)
    if args.checkpoint:
        checkpoint_state = torch.load(args.checkpoint, map_location=exp.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint_state)
    else:
        exp.learn()
        model = exp.accelerator.unwrap_model(exp.policy)
    model.eval()
    sample_val_seed = args.seed + 20_000
    torch.manual_seed(sample_val_seed)
    val_sample_frame, val_sample_sel = eval_manager(
        model, exp.DEVICE, prices, membership, token_ids, train_end, train_end, val_end,
        sample_val_seed, selection_mode="bernoulli")
    sample_test_frames, sample_test_selections, sample_test_metrics = [], [], []
    for sample_i in range(5):
        sample_seed = args.seed + 30_000 + sample_i
        torch.manual_seed(sample_seed)
        frame, selection = eval_manager(
            model, exp.DEVICE, prices, membership, token_ids, train_end, val_end, n-1,
            sample_seed, selection_mode="bernoulli")
        sample_test_frames.append(frame)
        sample_test_selections.append(selection)
        sample_test_metrics.append(performance_metrics(frame))
        frame.to_csv(out / f"test_bernoulli_seed_{sample_seed}_daily.csv.gz", compression="gzip")
    val_frame, val_sel = eval_manager(model, exp.DEVICE, prices, membership, token_ids,
                                      train_end, train_end, val_end, args.seed)
    test_frame, test_sel = eval_manager(model, exp.DEVICE, prices, membership, token_ids,
                                        train_end, val_end, n-1, args.seed+1)
    val_topk_frame, val_topk_sel = eval_manager(
        model, exp.DEVICE, prices, membership, token_ids, train_end, train_end, val_end, args.seed,
        selection_mode="topk")
    test_topk_frame, test_topk_sel = eval_manager(
        model, exp.DEVICE, prices, membership, token_ids, train_end, val_end, n-1, args.seed+1,
        selection_mode="topk")
    val_frame.to_csv(out / "validation_daily.csv.gz", compression="gzip")
    val_sel.to_csv(out / "validation_manager_selections.csv", index=False)
    test_frame.to_csv(out / "test_daily.csv.gz", compression="gzip")
    test_sel.to_csv(out / "test_manager_selections.csv", index=False)
    val_sample_frame.to_csv(out / "validation_bernoulli_daily.csv.gz", compression="gzip")
    val_sample_sel.to_csv(out / "validation_bernoulli_manager_selections.csv", index=False)
    val_topk_frame.to_csv(out / "validation_top8_daily.csv.gz", compression="gzip")
    val_topk_sel.to_csv(out / "validation_top8_manager_selections.csv", index=False)
    test_topk_frame.to_csv(out / "test_top8_daily.csv.gz", compression="gzip")
    test_topk_sel.to_csv(out / "test_top8_manager_selections.csv", index=False)
    factor_frame = portfolio_frame(prices, roster.ticker.tolist(), start=val_end, stop=n-1,
                                   top_k=8, rebalance_every=5, inverse_vol=False,
                                   trend_filter=False, fixed_exposure=.75, fee_bps=5.0)
    equal75_frame = portfolio_frame(prices, roster.ticker.tolist(), start=val_end, stop=n-1,
                                    top_k=None, rebalance_every=21, inverse_vol=False,
                                    trend_filter=False, fixed_exposure=.75, fee_bps=5.0)
    factor_frame.to_csv(out / "test_momentum_top8_75_daily.csv.gz", compression="gzip")
    equal75_frame.to_csv(out / "test_equal_weight_75_daily.csv.gz", compression="gzip")
    selection_frequency = Counter()
    for encoded in test_topk_sel.selected_ids:
        selection_frequency.update(json.loads(encoded))
    pd.DataFrame([{"ticker": ticker, "selected_cycles": count,
                   "selection_frequency": count / max(len(test_topk_sel), 1)}
                  for ticker, count in selection_frequency.most_common()]).to_csv(
                      out / "test_selection_frequency.csv", index=False)
    metrics = {"validation_raw_bernoulli_threshold": performance_metrics(val_frame),
               "test_raw_bernoulli_threshold": performance_metrics(test_frame),
               "validation_sampled_bernoulli": performance_metrics(val_sample_frame),
               "validation_deterministic_top8_projection": performance_metrics(val_topk_frame),
               "test_deterministic_top8_projection": performance_metrics(test_topk_frame),
               "test_momentum_top8_75pct_baseline": performance_metrics(factor_frame),
               "test_equal_weight_75pct_baseline": performance_metrics(equal75_frame),
               "validation_mean_selected": float(val_sel.selected_count.mean()),
               "test_mean_selected": float(test_sel.selected_count.mean()),
               "validation_sampled_mean_selected": float(val_sample_sel.selected_count.mean()),
               "validation_top8_mean_selected": float(val_topk_sel.selected_count.mean()),
               "test_top8_mean_selected": float(test_topk_sel.selected_count.mean()),
               "test_sampled_bernoulli_seed_metrics": sample_test_metrics,
               "test_sampled_bernoulli_sharpe_mean": float(np.mean([x["sharpe"] for x in sample_test_metrics])),
               "test_sampled_bernoulli_sharpe_std": float(np.std([x["sharpe"] for x in sample_test_metrics], ddof=1)),
               "test_sampled_bernoulli_mean_selected": float(np.mean([s.selected_count.mean() for s in sample_test_selections])),
               "epochs": int(exp.epoch+1), "optimizer_updates": int(exp.grad_update_counter),
               "daily_interactions_per_eval": int(len(test_frame)), "manager_decisions_test": int(len(test_sel)),
               "universe_size": int(len(roster)), "universe": "current S&P 500 roster with survivorship bias",
               "manager_cycle_days": 5, "target_selection_cardinality": 8,
               "momentum_120_prior_scale": args.momentum_prior_scale,
               "selection_persistence_prior": args.selection_persistence_prior,
               "cardinality_calibration": args.cardinality_calibration,
               "checkpoint_evaluated": args.checkpoint,
               "fixed_equity_exposure": .75, "fee_bps": 5.0}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    (out / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2)+"\n")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for frame, label in ((test_topk_frame, "Stockfish RL learned scores, deterministic top 8"),
                         (factor_frame, "12–1 month momentum top 8"),
                         (equal75_frame, "S&P 500 current members equal weight, 75%")):
        axes[0].plot(pd.to_datetime(frame.index), frame.equity,
                     label=f"{label} — Sharpe {performance_metrics(frame)['sharpe']:.2f}")
        axes[1].plot(pd.to_datetime(frame.index), frame.drawdown, label=label)
    axes[0].set_ylabel("Portfolio value")
    axes[0].set_title("S&P 500 current-roster test interval, 5 bps costs")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=.25)
    fig.savefig(out / "test_portfolio_and_drawdown.png", dpi=160)
    plt.close(fig)
    if hasattr(exp.accelerator, "end_training"):
        exp.accelerator.end_training()
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/us_large_universe")
    p.add_argument("--output", default="results/large_universe_manager")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--actors", type=int, default=2)
    p.add_argument("--steps-per-epoch", type=int, default=100)
    p.add_argument("--batches-per-epoch", type=int, default=4)
    p.add_argument("--episode-days", type=int, default=252)
    p.add_argument("--momentum-prior-scale", type=float, default=0.0)
    p.add_argument("--selection-persistence-prior", type=float, default=0.0)
    p.add_argument("--no-cardinality-calibration", dest="cardinality_calibration", action="store_false")
    p.set_defaults(cardinality_calibration=True)
    p.add_argument("--checkpoint", help="Evaluate an existing Stockfish RL policy state dictionary without training")
    p.add_argument("--seed", type=int, default=19)
    train(p.parse_args())


if __name__ == "__main__":
    main()
