#!/usr/bin/env python3
"""Generate overnight research figures from the saved run artifacts."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots"
OUT.mkdir(exist_ok=True)
RUNS = {
    "Pooled": ROOT / "historical/seed7_pooled_1000ep",
    "Attention": ROOT / "historical/seed7_attention_1000ep",
}


def read_jsonl(path):
    if not path.exists(): return pd.DataFrame()
    rows = []
    with path.open() as f:
        for line in f:
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: pass
    return pd.DataFrame(rows)


def historical_learning():
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for name, run in RUNS.items():
        d = pd.read_csv(run / "validation_history.csv")
        ax[0].plot(d.completed_epochs, d.total_return_pct, label=name)
        ax[1].plot(d.completed_epochs, d.mean_exposure * 100, label=name)
    ax[0].set_ylabel("Validation total return (%)")
    ax[0].set_title("Historical validation by training duration")
    ax[1].set_ylabel("Mean equity exposure (%)")
    ax[1].set_xlabel("Completed epochs (16 optimizer updates nominally per epoch)")
    ax[1].set_ylim(0, 105)
    for a in ax: a.grid(alpha=.25); a.legend()
    fig.tight_layout(); fig.savefig(OUT / "historical_validation_exposure.png", dpi=160); plt.close(fig)


def duration_comparison():
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    for name, run in RUNS.items():
        p = run / "financial_evaluation/training_duration_milestones/financial_metrics.csv"
        if not p.exists(): continue
        d = pd.read_csv(p)
        x = d.epochs.to_numpy()
        ax[0].plot(x, d.agent_total_return_pct, marker="o", label=name)
        y = d.paired_annualized_return_difference_pct
        lo = y - d.paired_annualized_difference_95pct_low_pct
        hi = d.paired_annualized_difference_95pct_high_pct - y
        ax[1].errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, label=name)
        ax[2].plot(x, d.agent_mean_exposure * 100, marker="o", label=name)
        if "agent_mean_effective_stocks" in d:
            ax2 = ax[2].twinx()
            ax2.plot(x, d.agent_mean_effective_stocks, linestyle="--", alpha=.55,
                     label=f"{name} effective holdings")
            ax2.set_ylabel("Effective holdings")
            ax2.set_ylim(0, 105)
    ax[0].set_ylabel("Test total return (%)")
    ax[0].set_title("Development-test training-duration diagnostics")
    ax[1].set_ylabel("Annualized return delta vs exact-exposure equal weight (pp)")
    ax[1].axhline(0, color="black", lw=.8)
    ax[2].set_ylabel("Mean exposure (%)")
    ax[2].set_xlabel("Checkpoint epoch")
    for a in ax: a.grid(alpha=.25); a.legend(loc="best")
    fig.tight_layout(); fig.savefig(OUT / "historical_duration_stock_selection.png", dpi=160); plt.close(fig)


def wealth_drawdown():
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    colors = {"Pooled selected": "#1f77b4", "Attention selected": "#ff7f0e",
              "Pooled exact exposure": "#1f77b4", "Attention exact exposure": "#ff7f0e",
              "S100 equal daily": "#2ca02c", "SPY buy hold": "#9467bd", "OEF buy hold": "#8c564b"}
    for name, run in RUNS.items():
        p = run / "financial_evaluation"
        series = [(f"{name} selected", p / "agent_5bps_daily.csv.gz"),
                  (f"{name} exact exposure", p / "exact_exposure_equal_5bps_daily.csv.gz")]
        for label, f in series:
            if f.exists():
                d = pd.read_csv(f, index_col=0, parse_dates=True)
                ax[0].plot(d.index, d.equity / d.equity.iloc[0], label=label,
                           color=colors.get(label), lw=1.4)
                ax[1].plot(d.index, d.drawdown * 100, label=label,
                           color=colors.get(label), lw=1.1)
        for label, f in [("S100 equal daily", p / "s100equalweightdaily_5bps_daily.csv.gz"),
                         ("SPY buy hold", p / "spybuyhold_5bps_daily.csv.gz"),
                         ("OEF buy hold", p / "oefbuyhold_5bps_daily.csv.gz")]:
            if f.exists():
                d = pd.read_csv(f, index_col=0, parse_dates=True)
                ax[0].plot(d.index, d.equity / d.equity.iloc[0], label=label,
                           color=colors.get(label), alpha=.75)
                ax[1].plot(d.index, d.drawdown * 100, label=label,
                           color=colors.get(label), alpha=.75)
    ax[0].set_ylabel("Growth of $1")
    ax[0].set_title("Previously examined development-test interval")
    ax[1].set_ylabel("Drawdown (%)"); ax[1].set_xlabel("Date")
    for a in ax: a.grid(alpha=.25); a.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "historical_cumulative_wealth_drawdown.png", dpi=160); plt.close(fig)


def portfolio_allocations():
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, (name, run) in zip(axes, RUNS.items()):
        p=run/"financial_evaluation/agent_5bps_daily.csv.gz"
        if not p.exists(): continue
        d=pd.read_csv(p,index_col=0,parse_dates=True)
        rows=[json.loads(x) for x in d.target_weights_json]
        w=pd.DataFrame(rows,index=d.index).fillna(0.0)
        leaders=list(w.mean().sort_values(ascending=False).head(5).index)
        rest=(w.drop(columns=leaders).sum(axis=1) if len(w.columns)>len(leaders) else 0.0)
        vals=[d.cash_weight.to_numpy()]+[w[c].to_numpy() for c in leaders]+[np.asarray(rest)]
        labels=["Cash"]+leaders+["Other stocks"]
        ax.stackplot(d.index,*vals,labels=labels,alpha=.82)
        ax.set_ylabel("Portfolio weight"); ax.set_title(f"{name}: validation-selected test portfolio")
        ax.set_ylim(0,1); ax.grid(alpha=.2); ax.legend(loc="upper left",ncol=4,fontsize=7)
    axes[-1].set_xlabel("Date")
    fig.tight_layout(); fig.savefig(OUT/"historical_portfolio_allocations.png",dpi=160); plt.close(fig)


def synthetic_results():
    rows=[]
    for run in sorted((ROOT / "synthetic").glob("*/synthetic_benchmarks.json")):
        try: d=json.loads(run.read_text())
        except Exception: continue
        task=run.parent.name
        agent=d.get("AMAGO validation-selected policy on test",d.get("AMAGO selected validation",{}))
        for bench in ("Synthetic oracle A","Synthetic oracle B","Synthetic oracle C","Synthetic oracle D","Synthetic oracle E","Synthetic oracle F","Equal weight","Cash"):
            if bench in d: rows.append((task,bench,d[bench].get("total_return_pct",np.nan)))
        if agent: rows.append((task,"AMAGO",agent.get("total_return_pct",np.nan)))
    d=pd.DataFrame(rows,columns=["run","strategy","return"])
    pick=[r for r in d.run if any(k in r for k in ["fixed_identity_independent_pooled","task_B_independent","task_C_rotation","task_D_market","task_E_identity","task_F_no_signal","task_A_16stocks","fixed_identity_independent_attention"]) ]
    d=d[d.run.isin(pick)]
    if d.empty: return
    d=d.groupby(["run","strategy"],as_index=False)["return"].first()
    fig, ax=plt.subplots(figsize=(12,6)); runs=list(d.run.unique()); strategies=list(d.strategy.unique())
    width=.8/max(1,len(strategies)); xx=np.arange(len(runs))
    for i,s in enumerate(strategies):
        vals=[d[(d.run==r)&(d.strategy==s)]["return"].iloc[0] if len(d[(d.run==r)&(d.strategy==s)]) else np.nan for r in runs]
        ax.bar(xx+(i-(len(strategies)-1)/2)*width,vals,width,label=s)
    ax.axhline(0,color="black",lw=.8); ax.set_xticks(xx); ax.set_xticklabels(runs,rotation=35,ha="right",fontsize=8)
    ax.set_ylabel("Independent synthetic test total return (%)"); ax.set_title("Synthetic market learning checks")
    ax.grid(axis="y",alpha=.25); ax.legend(ncol=4,fontsize=8); fig.tight_layout()
    fig.savefig(OUT/"synthetic_task_test_results.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for run in sorted((ROOT/"synthetic").glob("*/validation_history.csv")):
        name=run.parent.name
        if not any(x in name for x in ["fixed_identity_independent","task_B_independent","task_C_rotation","task_D_market","task_E_identity","task_A_16stocks","task_F_no_signal"]): continue
        h=pd.read_csv(run); ax.plot(h.completed_epochs,h.total_return_pct,label=name)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation total return (%)"); ax.set_title("Synthetic validation learning curves")
    ax.grid(alpha=.25); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/"synthetic_learning_curves.png",dpi=160); plt.close(fig)


def critic_diagnostics():
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for name,run in RUNS.items():
        d=read_jsonl(run/"logs/amago_metrics.jsonl")
        if d.empty:
            p=run/"amago_metrics.csv.gz"
            if p.exists(): d=pd.read_csv(p)
        if d.empty or "key" not in d: continue
        tr=d[d.key.eq("train-update")]
        if tr.empty: tr=d
        panels=[("Critic Loss",0), ("Entity Q Ensemble Disagreement",1),
                ("TD Error Abs Mean",2), ("Actor Sampled Q Mean",3)]
        for col,i in panels:
            if col in tr:
                ax.flat[i].plot(tr.gradient_step, pd.to_numeric(tr[col],errors="coerce"),
                                alpha=.65, lw=.8, label=name)
                ax.flat[i].set_ylabel(col); ax.flat[i].grid(alpha=.25)
    ax[0,0].legend(); ax[0,1].legend(); ax[1,0].legend(); ax[1,1].legend()
    ax[1,0].set_xlabel("Optimizer update"); ax[1,1].set_xlabel("Optimizer update")
    fig.suptitle("Historical critic and learning diagnostics"); fig.tight_layout()
    fig.savefig(OUT/"critic_learning_diagnostics.png",dpi=160); plt.close(fig)
    p=ROOT/"synthetic/task_A_fixed_identity_independent_pooled_seed7_200ep_retry2/critic_validation_probe_gamma_heads/critic_summary.json"
    if p.exists():
        d=json.loads(p.read_text()); x=d["results_by_gamma_and_horizon"]
        df=pd.DataFrame(x); df["gamma_head"]=[f'{g:.3f} (head {i})' for g,i in zip(df.gamma,df.gamma_head_index)]
        fig,ax=plt.subplots(figsize=(9,5))
        for gamma, group in df.groupby("gamma_head",sort=False):
            ax.plot(group.horizon_sessions,group.mean_within_state_spearman,marker="o",label=gamma)
        ax.set_xlabel("Realized continuation horizon (sessions)"); ax.set_ylabel("Within-state Spearman rank correlation")
        ax.set_title("Synthetic critic ranking vs realized outcomes (23 validation states)")
        ax.grid(alpha=.25); ax.legend(fontsize=7,ncol=2); fig.tight_layout()
        fig.savefig(OUT/"synthetic_critic_rankings.png",dpi=160); plt.close(fig)


def exploration():
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for name,run in RUNS.items():
        p=run/"exploration_actions.csv.gz"
        if not p.exists(): continue
        d=pd.read_csv(p)
        if "decoded_exposure" in d: ax[0].hist(d.decoded_exposure,bins=30,density=True,histtype="step",lw=1.5,label=name)
        if "max_stock_weight" in d: ax[1].hist(d.max_stock_weight,bins=30,density=True,histtype="step",lw=1.5,label=name)
    ax[0].set_xlabel("Decoded equity exposure"); ax[0].set_ylabel("Density")
    ax[1].set_xlabel("Largest stock weight"); ax[1].set_ylabel("Density")
    for a in ax: a.grid(alpha=.25); a.legend()
    fig.suptitle("Economic portfolios generated under exploration")
    fig.tight_layout(); fig.savefig(OUT/"exploration_portfolio_distribution.png",dpi=160); plt.close(fig)


def seed_variability():
    p=Path("results/sp100_cross_attention_2026-12-13/matched_seed_sweep/seed_metrics.csv")
    if not p.exists(): return
    d=pd.read_csv(p)
    group_col = "model" if "model" in d.columns else "architecture" if "architecture" in d.columns else None
    metric=next((c for c in ["stock_selection_return_difference_pct_points","total_return_pct","agent_total_return_pct","return_pct"] if c in d.columns),None)
    if group_col is None or metric is None:return
    fig,ax=plt.subplots(figsize=(8,4))
    names=sorted(d[group_col].unique())
    for i,name in enumerate(names):
        g=d[d[group_col].eq(name)]
        ax.scatter(np.full(len(g),i),g[metric],label=name)
        ax.plot([i-.15,i+.15],[g[metric].mean()]*2,lw=2,color=f"C{i}")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names,rotation=12,ha="right")
    ax.set_ylabel("Stock-selection return difference vs exact exposure (%)")
    ax.set_title("Prior 20-epoch matched-seed variability (same development period)")
    ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(OUT/"prior_seed_variability.png",dpi=160); plt.close(fig)


if __name__ == "__main__":
    historical_learning(); duration_comparison(); wealth_drawdown(); portfolio_allocations(); synthetic_results()
    critic_diagnostics(); exploration(); seed_variability()
    print("Generated:", *sorted(p.name for p in OUT.glob("*.png")), sep="\n- ")
