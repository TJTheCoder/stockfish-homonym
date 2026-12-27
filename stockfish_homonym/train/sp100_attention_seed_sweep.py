"""Optional matched-seed comparison of the pooled baseline and full attention."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.train.sp100_critic_comparison import _paired_daily_inference


ROOT=Path(__file__).resolve().parents[2]
MAIN_RESULTS=ROOT/"results/sp100_cross_attention_2026-12-13"


def _extract(result_dir, seed, model_label):
    metrics=pd.read_csv(result_dir/"metrics.csv",index_col=0)
    row=metrics.loc[model_label]
    daily=pd.read_csv(result_dir/"test_daily_actions.csv",index_col=0,parse_dates=True)
    exact=pd.read_csv(result_dir/"equalweight_exactdailyexposure_daily.csv",index_col=0,parse_dates=True)
    paired,_=_paired_daily_inference(daily,exact,label="equal_weight_same_daily_target_exposure",seed=seed)
    return {"seed":seed,"model":model_label,**row.to_dict(),
            "exact_exposure_equal_weight_return_pct":float(metrics.loc["EqualWeight_ExactDailyExposure","total_return_pct"]),
            "stock_selection_return_difference_pct_points":float(row.total_return_pct-metrics.loc["EqualWeight_ExactDailyExposure","total_return_pct"]),
            "paired_mean_daily_diff_bp":paired["mean_daily_arithmetic_return_difference_bp"],
            "paired_hac_t":paired["hac_t_statistic_mean_daily_difference"]}, daily


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[8,9,10,11])
    p.add_argument("--output",default=str(MAIN_RESULTS/"matched_seed_sweep"))
    p.add_argument("--work",default="/tmp/stockfish_homonym_matched_attention_seeds")
    args=p.parse_args()
    out=Path(args.output); work=Path(args.work)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True,exist_ok=True); work.mkdir(parents=True,exist_ok=True)
    records=[]; daily_rows=[]; logs=[]
    python=sys.executable
    for seed in args.seeds:
        for kind,label in (("entity","Entity-aware critic Stockfish RL"),
                           ("entity_attention","Cross-sectional attention actor + critic")):
            tag=f"seed_{seed}_{kind}"
            rdir=work/tag/"results"; adir=work/tag/"artifacts"; log=work/f"{tag}.log"
            rdir.mkdir(parents=True,exist_ok=True); adir.mkdir(parents=True,exist_ok=True)
            cmd=[python,"-m","stockfish_homonym.train.sp100_critic_comparison",
                 "--critic-kind",kind,"--seed",str(seed),"--results",str(rdir),"--output",str(adir)]
            print(f"START {tag}",flush=True)
            with log.open("w") as stream:
                proc=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
            if proc.returncode:
                raise RuntimeError(f"{tag} failed ({proc.returncode}); see {log}")
            record,daily=_extract(rdir,seed,label); records.append(record)
            daily_rows.append(pd.DataFrame({"date":daily.index,"seed":seed,"model":label,
                                            "daily_return":daily.daily_return.to_numpy(),
                                            "exposure":daily.exposure.to_numpy(),
                                            "target_exposure":daily.target_exposure.to_numpy(),
                                            "turnover":daily.turnover.to_numpy()}))
            logs.append({"seed":seed,"critic_kind":kind,"return_code":proc.returncode,
                         "results_dir":str(rdir),"training_log":str(log)})
            print(f"DONE {tag}: total return {record['total_return_pct']:.3f}%, exposure-matched selection delta {record['stock_selection_return_difference_pct_points']:.4f} pp",flush=True)
    # Include the completed seed-7 primary runs (the prior critic run is same
    # architecture/protocol; its entity policy and the just-completed full model).
    main_base=pd.read_csv(ROOT/"results/sp100_entity_critic_2026-12-13/metrics.csv",index_col=0)
    main_attn=pd.read_csv(MAIN_RESULTS/"metrics.csv",index_col=0)
    for seed,metrics,label,row_label,path in (
        (7,main_base,"Entity-aware critic Stockfish RL","Entity critic Stockfish RL",ROOT/"results/sp100_entity_critic_2026-12-13/test_daily_actions.csv"),
        (7,main_attn,"Cross-sectional attention actor + critic","Cross-sectional attention actor + critic",MAIN_RESULTS/"test_daily_actions.csv"),
    ):
        daily=pd.read_csv(path,index_col=0,parse_dates=True)
        exact=pd.read_csv((ROOT/"results/sp100_entity_critic_2026-12-13/equalweight_exactdailyexposure_daily.csv" if label.startswith("Entity-aware") else MAIN_RESULTS/"equalweight_exactdailyexposure_daily.csv"),index_col=0,parse_dates=True)
        row=metrics.loc[row_label]
        paired,_=_paired_daily_inference(daily,exact,label="equal_weight_same_daily_target_exposure",seed=7)
        records.append({"seed":seed,"model":label,**row.to_dict(),
            "exact_exposure_equal_weight_return_pct":float(metrics.loc["EqualWeight_ExactDailyExposure","total_return_pct"]),
            "stock_selection_return_difference_pct_points":float(row.total_return_pct-metrics.loc["EqualWeight_ExactDailyExposure","total_return_pct"]),
            "paired_mean_daily_diff_bp":paired["mean_daily_arithmetic_return_difference_bp"],
            "paired_hac_t":paired["hac_t_statistic_mean_daily_difference"]})
        daily_rows.append(pd.DataFrame({"date":daily.index,"seed":seed,"model":label,
                                        "daily_return":daily.daily_return.to_numpy(),"exposure":daily.exposure.to_numpy(),
                                        "target_exposure":daily.target_exposure.to_numpy(),"turnover":daily.turnover.to_numpy()}))
    result=pd.DataFrame(records)
    result.to_csv(out/"seed_metrics.csv",index=False)
    pd.concat(daily_rows,ignore_index=True).to_csv(out/"paired_seed_daily_returns.csv",index=False)
    summaries={}
    for label,g in result.groupby("model"):
        summaries[label]={"seed_count":int(g.seed.nunique()),
                          "mean_total_return_pct":float(g.total_return_pct.mean()),
                          "std_total_return_pct":float(g.total_return_pct.std(ddof=1)),
                          "mean_sharpe":float(g.sharpe.mean()),"std_sharpe":float(g.sharpe.std(ddof=1)),
                          "mean_exact_exposure_selection_delta_pp":float(g.stock_selection_return_difference_pct_points.mean()),
                          "std_exact_exposure_selection_delta_pp":float(g.stock_selection_return_difference_pct_points.std(ddof=1)),
                          "mean_exposure_pct":float(g.mean_exposure.mean()*100),
                          "mean_annual_turnover":float(g.annual_turnover.mean())}
    (out/"seed_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    (out/"run_manifest.json").write_text(json.dumps({"seed7":"primary seed-7 experiment directories",
        "additional_matched_seeds":args.seeds,"protocol":"20 epochs,4 actors,252 steps,16 batches, same chronological data and seed matching",
        "runs":logs},indent=2)+"\n")
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=="__main__":main()
