"""Aggregate independent intraday manager runs against the Sharpe target."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def aggregate(paths: list[Path], threshold: float = 1.5) -> dict:
    runs = [json.loads(path.read_text()) for path in paths]
    if not runs:
        raise ValueError("At least one metrics.json is required")
    consistency_fields = (
        "test_start", "test_end", "symbol_count", "selected_top_k", "exposure",
        "capacity", "epochs", "all_in_turnover_cost_bps", "protocol",
    )
    reference = runs[0]
    for path, run in zip(paths[1:], runs[1:]):
        differences = [name for name in consistency_fields if run.get(name) != reference.get(name)]
        ref_hash = reference.get("data_manifest", {}).get("sha256")
        run_hash = run.get("data_manifest", {}).get("sha256")
        if differences or ref_hash != run_hash:
            raise ValueError(f"{path} does not match the first run's test protocol/data: {differences}")
    rows = []
    for path, run in zip(paths, runs):
        policy = run["policy"]
        rows.append({
            "run": str(path), "seed": int(run["seed"]),
            "sharpe": float(policy["sharpe"]),
            "total_return_pct": float(policy["total_return_pct"]),
            "max_drawdown_pct": float(policy["max_drawdown_pct"]),
            "annual_volatility_pct": float(policy["annual_volatility_pct"]),
            "turnover": float(policy["annual_turnover"]),
        })
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Seed aggregation requires distinct training seeds")
    sharpes = np.asarray([row["sharpe"] for row in rows], dtype=np.float64)
    result = {
        "target_sharpe": float(threshold),
        "independent_training_runs": len(rows),
        "runs_at_or_above_target": int((sharpes >= threshold).sum()),
        "fraction_at_or_above_target": float(np.mean(sharpes >= threshold)),
        "mean_sharpe": float(np.mean(sharpes)),
        "median_sharpe": float(np.median(sharpes)),
        "minimum_sharpe": float(np.min(sharpes)),
        "maximum_sharpe": float(np.max(sharpes)),
        "sample_std_sharpe": float(np.std(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0,
        "test_start": reference.get("test_start"), "test_end": reference.get("test_end"),
        "data_sha256": reference.get("data_manifest", {}).get("sha256"),
        "per_run": rows,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path, help="Run directories or their metrics.json files")
    parser.add_argument("--target-sharpe", type=float, default=1.5)
    parser.add_argument("--output", type=Path, default=Path("results/intraday_seed_summary.json"))
    args = parser.parse_args()
    paths = [path / "metrics.json" if path.is_dir() else path for path in args.metrics]
    result = aggregate(paths, args.target_sharpe)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
