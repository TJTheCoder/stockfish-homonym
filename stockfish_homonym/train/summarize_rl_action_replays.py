"""Summarize split-proxy Stockfish RL action-replay audit JSON files."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


SCENARIOS = {
    "raw": "logged_targets_reconciled",
    "cash_mask": "split_proxy_mask_rejected_positions_to_cash",
    "side_rescaled": "split_proxy_mask_rescale_survivors_by_side",
    "exclude_observed_split_names": "exclude_all_symbols_with_observed_reverse_split",
}


def summarize_audits(
    audits: list[tuple[int, dict]], *, target_sharpe: float = 1.5,
) -> dict:
    """Build stable per-seed rows and descriptive across-seed counts."""
    if not audits:
        raise ValueError("at least one action-replay audit is required")
    seed_ids = [int(seed) for seed, _ in audits]
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError("audit seed IDs must be unique")
    rows = []
    for seed, audit in sorted(audits, key=lambda item: int(item[0])):
        scenarios = audit.get("scenarios", {})
        absent = set(SCENARIOS.values()) - set(scenarios)
        if absent:
            raise ValueError(f"seed {seed} is missing scenarios: {sorted(absent)}")
        reconciliation = audit.get("reconciliation", {})
        max_difference = float(reconciliation.get("max_abs_daily_return_difference", float("inf")))
        if not (max_difference >= 0.0 and max_difference < float("inf")):
            raise ValueError(f"seed {seed} has invalid return reconciliation")
        if max_difference > float(reconciliation.get("tolerance", 1e-8)):
            raise ValueError(f"seed {seed} did not reconcile to its logged returns")
        raw = scenarios[SCENARIOS["raw"]]
        row = {
            "seed": int(seed),
            "sessions": int(raw["sessions"]),
            "raw_sharpe": float(raw["annualized_sharpe"]),
            "raw_terminal_return_pct": float(raw["terminal_return_pct"]),
            "raw_max_drawdown_pct": float(raw["max_drawdown_pct"]),
            "raw_ruined": bool(raw["ruined"]),
            "max_abs_reconciliation_difference": max_difference,
        }
        for name in ("cash_mask", "side_rescaled", "exclude_observed_split_names"):
            scenario = scenarios[SCENARIOS[name]]
            row[f"{name}_sharpe"] = float(scenario["annualized_sharpe"])
            row[f"{name}_terminal_return_pct"] = float(scenario["terminal_return_pct"])
            row[f"{name}_max_drawdown_pct"] = float(scenario["max_drawdown_pct"])
            counts = scenario["counts"]
            row[f"{name}_proposed_positions"] = int(counts["proposed_positions"])
            row[f"{name}_rejected_positions"] = int(counts["rejected_positions"])
            if name == "cash_mask":
                interval = scenario["sharpe_block_bootstrap_5session_95pct"]
                row["cash_mask_bootstrap_low"] = float(interval[0])
                row["cash_mask_bootstrap_high"] = float(interval[1])
        rows.append(row)

    aggregate = {}
    for name in SCENARIOS:
        scores = [
            row["raw_sharpe"] if name == "raw" else row[f"{name}_sharpe"]
            for row in rows
        ]
        passing = sum(score >= target_sharpe for score in scores)
        aggregate[name] = {
            "sharpe_at_or_above_target_count": int(passing),
            "seed_count": int(len(scores)),
            "fraction_at_or_above_target": float(passing / len(scores)),
            "median_sharpe": float(median(scores)),
            "mean_sharpe": float(mean(scores)),
        }
    return {
        "protocol": (
            "Descriptive aggregation of saved per-seed action replays. Seeds share "
            "the same historical market dates and are not independent market samples."
        ),
        "target_sharpe": float(target_sharpe),
        "seed_count": int(len(rows)),
        "sessions": {
            "minimum": min(row["sessions"] for row in rows),
            "maximum": max(row["sessions"] for row in rows),
            "ruined_raw_paths": [row["seed"] for row in rows if row["raw_ruined"]],
        },
        "aggregate_scenarios": aggregate,
        "seeds": rows,
        "limits": [
            "The split-proxy masks are post-hoc and do not rerun the learned policy.",
            "The reverse-split snapshot is incomplete and retrospective.",
            "Bootstrap intervals are per-seed and do not correct for selecting among runs.",
            "All seeds share an already inspected market block.",
        ],
    }


def load_seed_audits(results_dir: Path, first_seed: int, last_seed: int) -> list[tuple[int, dict]]:
    audits = []
    for seed in range(first_seed, last_seed + 1):
        path = results_dir / f"rl_seed{seed}_splitproxy_action_audit.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing seed {seed} audit: {path}")
        audits.append((seed, json.loads(path.read_text(encoding="utf-8"))))
    return audits


def write_summary(summary: dict, output_json: Path, output_csv: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = summary["seeds"]
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--last-seed", type=int, required=True)
    parser.add_argument("--target-sharpe", type=float, default=1.5)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    if args.first_seed < 0 or args.last_seed < args.first_seed or args.target_sharpe < 0:
        parser.error("seed bounds and target Sharpe must be non-negative and ordered")
    summary = summarize_audits(
        load_seed_audits(args.results_dir, args.first_seed, args.last_seed),
        target_sharpe=args.target_sharpe,
    )
    write_summary(summary, args.output_json, args.output_csv)
    print(json.dumps({
        "output_json": str(args.output_json),
        "output_csv": str(args.output_csv),
        "aggregate_scenarios": summary["aggregate_scenarios"],
    }, indent=2))


if __name__ == "__main__":
    main()
