"""Joint validation correction across RL checkpoints and random seeds.

This tool combines saved checkpoint-level validation streams from one frozen
training configuration. It does not read test returns and does not correct
for hyperparameter, feature, or strategy-family searches outside its inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.train.day_trade_factor_walkforward import (
    _selection_adjusted_bootstrap_pvalue,
)
from stockfish_homonym.train.strategy_evidence import analyze_return_stream


def _load_checkpoint_streams(run_dirs: list[Path]) -> tuple[pd.DatetimeIndex, list[dict], np.ndarray]:
    if not run_dirs:
        raise ValueError("at least one RL run directory is required")
    if len({path.resolve() for path in run_dirs}) != len(run_dirs):
        raise ValueError("RL run directories must be unique")

    rows: list[dict] = []
    streams: list[np.ndarray] = []
    reference_sessions: pd.DatetimeIndex | None = None
    for run_dir in run_dirs:
        path = run_dir / "validation_checkpoint_daily_returns.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing checkpoint-level validation returns: {path}")
        frame = pd.read_csv(path, parse_dates=["session"])
        required = {"checkpoint", "session", "daily_return"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path} must contain {sorted(required)}")
        if frame.empty or frame["checkpoint"].isna().any():
            raise ValueError(f"{path} has no usable checkpoint return streams")
        if not np.isfinite(frame["daily_return"].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{path} contains non-finite daily returns")
        if frame.duplicated(["checkpoint", "session"]).any():
            raise ValueError(f"{path} contains duplicate checkpoint/session rows")

        for checkpoint, group in frame.groupby("checkpoint", sort=False):
            ordered = group.sort_values("session")
            sessions = pd.DatetimeIndex(ordered["session"])
            if sessions.has_duplicates or len(sessions) < 2:
                raise ValueError(f"{path} checkpoint {checkpoint!r} has invalid sessions")
            if reference_sessions is None:
                reference_sessions = sessions
            elif not sessions.equals(reference_sessions):
                raise ValueError(
                    "all checkpoint streams must cover the same ordered validation sessions"
                )
            values = ordered["daily_return"].to_numpy(dtype=np.float64)
            mean = float(values.mean())
            deviation = float(values.std(ddof=1))
            sharpe = float(mean / deviation * math.sqrt(252.0)) if deviation else 0.0
            equity = np.cumprod(1.0 + values)
            peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
            candidate_id = f"{run_dir.resolve()}::{checkpoint}"
            rows.append({
                "candidate_id": candidate_id,
                "run_directory": str(run_dir),
                "checkpoint": str(checkpoint),
                "observations": int(values.size),
                "annualized_sharpe": sharpe,
                "terminal_return_pct": float((equity[-1] - 1.0) * 100.0),
                "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
            })
            streams.append(values)

    if reference_sessions is None or not streams:
        raise ValueError("no checkpoint return streams were found")
    return reference_sessions, rows, np.stack(streams)


def _load_frozen_configuration(run_dirs: list[Path]) -> tuple[dict, list[int], str]:
    reference: dict | None = None
    seeds: list[int] = []
    for run_dir in run_dirs:
        path = run_dir / "run_config.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing RL run configuration: {path}")
        config = json.loads(path.read_text())
        if not isinstance(config, dict) or "seed" not in config:
            raise ValueError(f"{path} must contain an object with a random seed")
        try:
            seed = int(config["seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} contains an invalid random seed") from exc
        seeds.append(seed)
        normalized = {
            key: value for key, value in config.items()
            if key not in {"seed", "output"}
        }
        if reference is None:
            reference = normalized
        elif normalized != reference:
            raise ValueError(
                "joint seed correction requires identical run configurations "
                "apart from seed and output path"
            )
    if len(seeds) > 1 and len(set(seeds)) != len(seeds):
        raise ValueError("joint seed correction requires unique random seeds")
    if reference is None:
        raise ValueError("no frozen RL configuration was found")
    payload = json.dumps(reference, sort_keys=True, separators=(",", ":"), default=str)
    return reference, seeds, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_batch_validation(
    run_dirs: list[Path],
    *,
    output: Path,
    replicates: int = 5_000,
    bootstrap_seed: int = 20261231,
    minimum_sharpe: float = 1.5,
    minimum_bootstrap_lower: float = 0.0,
    maximum_adjusted_p: float = 0.05,
) -> dict:
    """Score all saved checkpoint streams with one joint max-Sharpe correction."""
    if replicates < 100:
        raise ValueError("replicates must be at least 100")
    if (not math.isfinite(minimum_sharpe)
            or not math.isfinite(minimum_bootstrap_lower)
            or not math.isfinite(maximum_adjusted_p)
            or not 0.0 <= maximum_adjusted_p <= 1.0):
        raise ValueError("validation thresholds must be finite and adjusted p must be in [0, 1]")

    _, seeds, frozen_configuration_sha256 = _load_frozen_configuration(run_dirs)
    sessions, candidate_rows, streams = _load_checkpoint_streams(run_dirs)
    best_index = int(np.argmax([row["annualized_sharpe"] for row in candidate_rows]))
    best = candidate_rows[best_index]
    selected_evidence = analyze_return_stream(
        streams[best_index], replicates=replicates,
        bootstrap_seed=bootstrap_seed, sharpe_threshold=minimum_sharpe,
        block_days=(5,),
    )
    adjusted = _selection_adjusted_bootstrap_pvalue(
        streams, replicates=replicates, block_days=5, seed=bootstrap_seed + 1,
    )
    lower = float(selected_evidence["block_bootstrap"]["5"]["sharpe_ci95"][0])
    failures = []
    if float(best["annualized_sharpe"]) < minimum_sharpe:
        failures.append("best checkpoint Sharpe is below the configured minimum")
    if lower < minimum_bootstrap_lower:
        failures.append("best-checkpoint bootstrap lower bound is below the configured minimum")
    if (not math.isfinite(float(adjusted["p_value"]))
            or float(adjusted["p_value"]) > maximum_adjusted_p):
        failures.append("joint checkpoint-and-seed adjusted p-value is above the configured maximum")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    candidates_path = output / "rl_batch_validation_candidates.csv"
    candidate_frame = pd.DataFrame(candidate_rows).sort_values(
        "annualized_sharpe", ascending=False,
    )
    candidate_frame.to_csv(candidates_path, index=False)
    selected_path = output / "rl_batch_validation_selected_daily_returns.csv"
    pd.DataFrame({
        "session": sessions,
        "daily_return": streams[best_index],
        "candidate_id": best["candidate_id"],
    }).to_csv(selected_path, index=False)
    result = {
        "protocol": "validation-only joint max-Sharpe bootstrap over every saved checkpoint in every supplied RL seed",
        "test_block_opened": False,
        "selection_scope": {
            "run_directories": [str(path) for path in run_dirs],
            "seed_and_checkpoint_search_corrected": True,
            "random_seeds": seeds,
            "frozen_configuration_sha256": frozen_configuration_sha256,
            "hyperparameter_or_strategy_family_search_corrected": False,
            "scope_note": "The p-value corrects only the checkpoint and random-seed candidates supplied to this run; broader strategy development remains outside this correction.",
        },
        "validation_sessions": int(len(sessions)),
        "validation_start": str(sessions.min()),
        "validation_end": str(sessions.max()),
        "candidate_count": int(len(candidate_rows)),
        "selected_candidate": best,
        "selected_candidate_evidence": selected_evidence,
        "joint_checkpoint_seed_bootstrap": adjusted,
        "gate": {
            "minimum_sharpe": float(minimum_sharpe),
            "minimum_five_session_bootstrap_lower": float(minimum_bootstrap_lower),
            "maximum_joint_adjusted_p": float(maximum_adjusted_p),
            "status": "passed" if not failures else "rejected_before_test",
            "failures": failures,
        },
        "candidate_file": str(candidates_path),
        "candidate_file_sha256": hashlib.sha256(candidates_path.read_bytes()).hexdigest(),
        "selected_daily_returns_file": str(selected_path),
        "selected_daily_returns_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
    }
    report_path = output / "rl_batch_validation.json"
    result["report_file"] = str(report_path)
    report_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261231)
    parser.add_argument("--minimum-sharpe", type=float, default=1.5)
    parser.add_argument("--minimum-bootstrap-lower", type=float, default=0.0)
    parser.add_argument("--maximum-adjusted-p", type=float, default=0.05)
    parser.add_argument("run_directories", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        result = run_batch_validation(
            args.run_directories, output=args.output,
            replicates=args.replicates, bootstrap_seed=args.bootstrap_seed,
            minimum_sharpe=args.minimum_sharpe,
            minimum_bootstrap_lower=args.minimum_bootstrap_lower,
            maximum_adjusted_p=args.maximum_adjusted_p,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "report": result["report_file"],
        "candidate_count": result["candidate_count"],
        "selected_candidate": result["selected_candidate"],
        "joint_checkpoint_seed_bootstrap": result["joint_checkpoint_seed_bootstrap"],
        "gate": result["gate"],
        "test_block_opened": result["test_block_opened"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
