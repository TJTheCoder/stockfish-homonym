"""Attention diagnostics, matched inference ablation, latency and scaling checks."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from stockfish_homonym.backtest import chronological_split, performance_metrics
from stockfish_homonym.data_sp100 import load_membership_proxy
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import EntitySetEncoder, hierarchical_cash_equity_weights
from stockfish_homonym.train.sp100_experiment import (
    PolicyRunner, SECURITY_CAPACITY, make_security_token_ids, run_policy,
    metrics_with_behavior, _make_experiment,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget


ROOT = Path(__file__).resolve().parents[2]


def _tensor_obs(obs, device):
    return {k: torch.as_tensor(v, device=device).unsqueeze(0).unsqueeze(0) for k, v in obs.items()}


def _permute_obs(obs, permutation):
    permuted = {k: np.array(v, copy=True) for k, v in obs.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        permuted[key] = permuted[key][permutation]
    return permuted


def _policy_permutation_check(model, exp, prices, membership, token_ids, split, seed):
    env = DynamicSP100Env(prices, membership, train_end=split.train_end, capacity=SECURITY_CAPACITY,
                          start_index=split.validation_end-1, stop_index=split.test_end-1,
                          episode_steps=split.test_end-split.validation_end,
                          fee_bps=5.0, security_token_ids=token_ids, seed=seed)
    obs0, _ = env.reset(seed=seed, options={"start_index": split.validation_end-1})
    a_runner = PolicyRunner(model, exp.DEVICE); b_runner = PolicyRunner(model, exp.DEVICE)
    a_runner.reset(); b_runner.reset()
    a0, b0 = a_runner(obs0), b_runner(obs0)
    box0 = np.clip((a0 + 1.0) * .5, 0.0, 1.0)
    obs1, reward, *_ = env.step(box0)
    a_runner.record(a0, reward); b_runner.record(b0, reward)
    a1 = a_runner(obs1)
    perm = np.random.default_rng(470).permutation(SECURITY_CAPACITY)
    obs1_perm = _permute_obs(obs1, perm)
    b1 = b_runner(obs1_perm)
    slots = env._ordered_slots(env._index)
    slots_perm = [slots[i] for i in perm]
    eligible = obs1["trade_eligible_mask"].astype(bool)
    eligible_perm = eligible[perm]
    cash_a, weights_a = hierarchical_cash_equity_weights(np.clip((a1+1)*.5,0,1), slots, eligible)
    cash_b, weights_b = hierarchical_cash_equity_weights(np.clip((b1+1)*.5,0,1), slots_perm, eligible_perm)
    all_ids = set(weights_a) | set(weights_b)
    allocation_error = max((abs(weights_a.get(s,0.0)-weights_b.get(s,0.0)) for s in all_ids), default=0.0)
    env.close()
    return {"cash_weight_abs_error": abs(cash_a-cash_b), "max_security_allocation_abs_error": allocation_error,
            "passed": bool(abs(cash_a-cash_b) < 1e-5 and allocation_error < 1e-5)}


def _attention_diagnostics(model, device, observations, dates, regimes, slots_by_date, sectors, out):
    summary_rows, edge_rows = [], []
    model.eval()
    with torch.no_grad():
        for obs, date, regime, slots in zip(observations, dates, regimes, slots_by_date):
            values = _tensor_obs(obs, device)
            _, _, maps = model.actor.entities(
                values["stock_features"], values["security_ids"], values["active_mask"],
                values["price_valid_mask"], values["trade_eligible_mask"], values["global_features"],
                return_attention=True,
            )
            active = obs["active_mask"].astype(bool)
            active_indices = np.flatnonzero(active)
            n_active = len(active_indices)
            for layer_id, layer_map in enumerate(maps):
                attn = layer_map[0,0].float().cpu().numpy()  # [heads,N,N]
                head_subs=np.stack([m[np.ix_(active_indices,active_indices)] for m in attn])
                js_values=[]
                for h1 in range(len(head_subs)):
                    for h2 in range(h1+1,len(head_subs)):
                        p_head=np.clip(head_subs[h1],1e-12,1.0)
                        q_head=np.clip(head_subs[h2],1e-12,1.0)
                        mean_head=(p_head+q_head)*0.5
                        js_values.append(float(0.5*(p_head*np.log(p_head/mean_head)).sum(axis=-1).mean()+
                                               0.5*(q_head*np.log(q_head/mean_head)).sum(axis=-1).mean()))
                head_js=float(np.mean(js_values)) if js_values else 0.0
                for head_id, matrix in enumerate(attn):
                    sub = matrix[np.ix_(active_indices, active_indices)]
                    p = np.clip(sub, 1e-12, 1.0)
                    entropy = -(p*np.log(p)).sum(axis=-1).mean()
                    denom = np.log(max(2,n_active))
                    top5 = np.sort(sub, axis=-1)[:, -min(5,n_active):].sum(axis=-1).mean()
                    diagonal = float(np.diag(sub).mean())
                    nonself = sub.copy(); np.fill_diagonal(nonself,0.0)
                    row_total = nonself.sum(axis=-1, keepdims=True)
                    normalized = np.divide(nonself,row_total,out=np.zeros_like(nonself),where=row_total>1e-12)
                    same_mass, cross_mass, expected_same, valid_sector_rows = [], [], [], 0
                    sector_values = [sectors.get(slots[i]) for i in active_indices]
                    for qi, src in enumerate(sector_values):
                        if not src or row_total[qi,0] <= 1e-12: continue
                        peers = [(j,s) for j,s in enumerate(sector_values) if j != qi and s]
                        if not peers: continue
                        valid_sector_rows += 1
                        same_mass.append(sum(normalized[qi,j] for j,s in peers if s == src))
                        cross_mass.append(sum(normalized[qi,j] for j,s in peers if s != src))
                        expected_same.append(sum(s == src for _,s in peers)/len(peers))
                    summary_rows.append({"decision_date":str(date),"market_regime":regime,"active_count":n_active,
                        "layer":layer_id,"head":head_id,"normalized_attention_entropy":float(entropy/denom),
                        "mean_top5_attention_mass":float(top5),"mean_self_attention_mass":diagonal,
                        "mean_pairwise_head_js_nats":head_js,
                        "mean_same_sector_nonself_mass":float(np.mean(same_mass)) if same_mass else np.nan,
                        "mean_cross_sector_nonself_mass":float(np.mean(cross_mass)) if cross_mass else np.nan,
                        "uniform_attention_expected_same_sector_mass":float(np.mean(expected_same)) if expected_same else np.nan,
                        "sector_query_rows":valid_sector_rows})
                    if n_active > 1:
                        # Save the largest non-self pair weights to make examples inspectable.
                        candidates=[]
                        for qi, src_index in enumerate(active_indices):
                            for kj, dst_index in enumerate(active_indices):
                                if qi != kj: candidates.append((float(sub[qi,kj]),int(src_index),int(dst_index)))
                        for weight,src_index,dst_index in sorted(candidates,reverse=True)[:8]:
                            edge_rows.append({"decision_date":str(date),"market_regime":regime,"layer":layer_id,"head":head_id,
                                "source_security_id":slots[src_index],"target_security_id":slots[dst_index],
                                "source_sector":sectors.get(slots[src_index],""),"target_sector":sectors.get(slots[dst_index],""),
                                "attention_weight":weight})
    stats=pd.DataFrame(summary_rows); edges=pd.DataFrame(edge_rows)
    stats.to_csv(out/"attention_head_diagnostics.csv",index=False)
    edges.to_csv(out/"attention_top_edges.csv",index=False)
    grouped=stats.groupby(["market_regime","layer","head"]).mean(numeric_only=True).reset_index()
    grouped.to_csv(out/"attention_regime_summary.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric,title in zip(axes,("normalized_attention_entropy","mean_top5_attention_mass"),
                               ("Normalized attention entropy","Attention mass on top 5 names")):
        for regime,group in grouped.groupby("market_regime"):
            vals=group.groupby("layer")[metric].mean()
            ax.plot(vals.index,vals.values,marker="o",label=regime)
        ax.set(title=title,xlabel="Cross-sectional layer",xticks=[0,1]);ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"attention_patterns.png",dpi=150);plt.close(fig)
    return {"sampled_states":len(observations),"attention_layers":len(model.actor.entities.cross_layers),
            "heads_per_layer":model.actor.entities.n_heads,
            "mean_normalized_entropy":float(stats.normalized_attention_entropy.mean()),
            "mean_top5_attention_mass":float(stats.mean_top5_attention_mass.mean()),
            "mean_self_attention_mass":float(stats.mean_self_attention_mass.mean()),
            "mean_pairwise_head_js_nats":float(stats.mean_pairwise_head_js_nats.mean()),
            "mean_same_sector_nonself_mass":float(stats.mean_same_sector_nonself_mass.mean()),
            "mean_cross_sector_nonself_mass":float(stats.mean_cross_sector_nonself_mass.mean()),
            "uniform_attention_expected_same_sector_mass":float(stats.uniform_attention_expected_same_sector_mass.mean())}


def _scaling_benchmark(device, out, n_security_ids):
    rng=torch.Generator(device="cpu").manual_seed(123)
    rows=[]
    for n in (32,64,100,128,256,512):
        ids=torch.randint(2,n_security_ids+2,(1,1,n),generator=rng).to(device)
        x=torch.randn(1,1,n,11,generator=rng).to(device)
        active=torch.ones(1,1,n,dtype=torch.bool,device=device)
        price=active.clone(); eligible=active.clone()
        glob=torch.randn(1,1,9,generator=rng).to(device)
        for label,use_attention in (("masked_query_pool_baseline",False),("cross_sectional_attention",True)):
            enc=EntitySetEncoder(11,n_security_ids,9,d_model=64,n_heads=4,n_layers=2,d_ff=128,
                                 dropout=0.0,cross_attention=use_attention).to(device).eval()
            with torch.no_grad():
                for _ in range(5): enc(x,ids,active,price,eligible,glob)
                if torch.cuda.is_available(): torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
                round_times=[]
                for _ in range(3):
                    if torch.cuda.is_available():
                        start_event=torch.cuda.Event(enable_timing=True); end_event=torch.cuda.Event(enable_timing=True)
                        start_event.record()
                        for _ in range(30): enc(x,ids,active,price,eligible,glob)
                        end_event.record(); end_event.synchronize()
                        round_times.append(start_event.elapsed_time(end_event)/30)
                    else:
                        start=time.perf_counter()
                        for _ in range(30): enc(x,ids,active,price,eligible,glob)
                        round_times.append((time.perf_counter()-start)/30*1000)
                if torch.cuda.is_available(): torch.cuda.synchronize(device)
                elapsed=float(np.median(round_times))
                peak=torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else None
            rows.append({"security_count":n,"encoder":label,"median_forward_latency_ms":elapsed,
                         "peak_cuda_allocated_bytes":int(peak) if peak is not None else None})
            del enc
    pd.DataFrame(rows).to_csv(out/"encoder_scaling.csv",index=False)
    return rows


def main():
    configure_torch_gpu_budget()
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",default="data/sp100_proxy/security_price_panel.csv")
    p.add_argument("--membership",default="data/sp100_proxy/membership_quarterly.csv")
    p.add_argument("--weights",default="results/sp100_cross_attention_2026-12-13/policy_state_dict.pt")
    p.add_argument("--results",default="results/sp100_cross_attention_2026-12-13")
    p.add_argument("--seed",type=int,default=7)
    args=p.parse_args()
    out=Path(args.results)
    prices=pd.read_csv(args.panel,index_col=0,parse_dates=True)
    membership,_=load_membership_proxy(args.membership)
    split=chronological_split(len(prices)); token_ids=make_security_token_ids(membership,prices.index,split.train_end)
    exp_args=SimpleNamespace(episode_steps=252,actors=1,fee_bps=5.0,seed=args.seed,epochs=1,steps_per_epoch=8,batches_per_epoch=1)
    tmp=tempfile.mkdtemp(prefix="stockfish_cross_attention_analysis_")
    exp=_make_experiment(exp_args,prices,membership,split,token_ids,tmp,critic_kind="entity_attention")
    started=False
    try:
        exp.start(); started=True
        model=exp.accelerator.unwrap_model(exp.policy)
        model.load_state_dict(torch.load(args.weights,map_location=exp.DEVICE,weights_only=True))
        model.eval()
        attn_params=sum(p.numel() for p in model.parameters())
        policy_invariance=_policy_permutation_check(model,exp,prices,membership,token_ids,split,args.seed)

        # Collect actual deterministic-policy observations; attention summaries
        # use only each current observation and never future timesteps.
        env=DynamicSP100Env(prices,membership,train_end=split.train_end,capacity=SECURITY_CAPACITY,
                            start_index=split.validation_end-1,stop_index=split.test_end-1,
                            episode_steps=split.test_end-split.validation_end,fee_bps=5.0,
                            security_token_ids=token_ids,seed=args.seed)
        obs,_=env.reset(seed=args.seed,options={"start_index":split.validation_end-1})
        runner=PolicyRunner(model,exp.DEVICE); runner.reset()
        trend=prices.SPY.pct_change(20)
        samples=[]; sample_dates=[]; regimes=[]; sample_slots=[]; latency_obs=None
        latencies=[]; tick=0; done=False
        while not done:
            decision_index=env._index
            date=prices.index[decision_index]
            action=runner(obs)
            if latency_obs is None: latency_obs={k:np.array(v,copy=True) for k,v in obs.items()}
            if tick>128 and tick%30==0:
                samples.append({k:np.array(v,copy=True) for k,v in obs.items()})
                sample_dates.append(date)
                regimes.append("SPY20d_positive" if trend.iloc[decision_index]>0 else "SPY20d_nonpositive")
                sample_slots.append(env._ordered_slots(decision_index))
            obs,reward,terminated,truncated,info=env.step(np.clip((action+1)*.5,0,1))
            runner.record(action,reward); tick+=1; done=terminated or truncated
        env.close()
        inverse={v:k for k,v in token_ids.items()}
        latest=membership.sort_values("snapshot_date").drop_duplicates("security_id",keep="last")
        sectors=latest.set_index("security_id").sector.fillna("").to_dict()
        attention_summary=_attention_diagnostics(model,exp.DEVICE,samples,sample_dates,regimes,sample_slots,sectors,out)

        # Inference-time ablation: switch off cross-sectional layers in the
        # timestep and actor encoders, without retraining any weights.
        args_eval=SimpleNamespace(seed=args.seed,fee_bps=5.0)
        for enc in (model.tstep_encoder.entities,model.actor.entities,model.critics.entity_encoder):
            enc.cross_attention_enabled=False
        ablated=run_policy(exp,prices,membership,token_ids,split.validation_end-1,split.test_end-1,args_eval)
        for enc in (model.tstep_encoder.entities,model.actor.entities,model.critics.entity_encoder):
            enc.cross_attention_enabled=True
        ablated.to_csv(out/"inference_no_attention_ablation_daily.csv")
        ablation_metrics=metrics_with_behavior(ablated)
        (out/"inference_attention_ablation.json").write_text(json.dumps({
            "trained_attention_model":metrics_with_behavior(pd.read_csv(out/"test_daily_actions.csv",index_col=0,parse_dates=True)),
            "same_checkpoint_with_attention_layers_disabled_at_inference":ablation_metrics,
            "warning":"Inference-only ablation changes representations without retraining; it is a sensitivity check, not a no-attention control."},indent=2)+"\n")

        # Full deterministic policy latency, warmed up first; this includes
        # timestep and actor inference, not environment/CSV overhead.
        latency_runner=PolicyRunner(model,exp.DEVICE); latency_runner.reset()
        for _ in range(10): latency_runner(latency_obs)
        if torch.cuda.is_available(): torch.cuda.synchronize(exp.DEVICE)
        for _ in range(60):
            t=time.perf_counter(); latency_runner(latency_obs)
            if torch.cuda.is_available(): torch.cuda.synchronize(exp.DEVICE)
            latencies.append((time.perf_counter()-t)*1000)
        latency_summary={"mean_ms":float(np.mean(latencies)),"median_ms":float(np.median(latencies)),
                         "p95_ms":float(np.percentile(latencies,95)),"calls":len(latencies)}
        (out/"inference_latency.json").write_text(json.dumps(latency_summary,indent=2)+"\n")
        scaling=_scaling_benchmark(exp.DEVICE,out,len(token_ids))
        summary={"parameter_count":attn_params,"loaded_temporal_policy_permutation_allocation_check":policy_invariance,
                 "attention":attention_summary,"inference_latency":latency_summary,
                 "scaling_rows":len(scaling),"sector_metadata":"quarterly OEF holdings membership sector field; post-hoc only"}
        (out/"attention_analysis_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,indent=2))
    finally:
        if started and hasattr(exp.accelerator,"end_training"): exp.accelerator.end_training()


if __name__=="__main__": main()
