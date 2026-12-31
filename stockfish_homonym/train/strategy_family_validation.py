"""Apply a final family-wise correction to the current RL and slot screens.

Each input report already corrects its internal candidate search. This small
gate applies Bonferroni across the two strategy families before either one is
considered for a separate test replay. It does not cover earlier project-wide
strategy development.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _read_report(path: Path) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"validation report must contain a JSON object: {path}")
    return value


def combine_validation_reports(*, slot_report: Path, rl_report: Path) -> dict:
    """Combine slot-grid and joint RL batch evidence without reading test data."""
    slot = _read_report(slot_report)
    rl = _read_report(rl_report)
    if slot.get("split", {}).get("test_block_opened") is not False:
        raise ValueError("slot report must have kept the test block closed")
    if rl.get("test_block_opened") is not False:
        raise ValueError("RL batch report must have kept the test block closed")

    slot_start = str(slot.get("split", {}).get("validation_start", ""))
    slot_end = str(slot.get("split", {}).get("validation_end", ""))
    rl_start = str(rl.get("validation_start", ""))
    rl_end = str(rl.get("validation_end", ""))
    if not slot_start or not slot_end or (slot_start, slot_end) != (rl_start, rl_end):
        raise ValueError("strategy-family reports must use identical validation dates")

    slot_gate = slot.get("validation_gate", {})
    slot_evidence = slot.get("validation_evidence", {}).get("block_bootstrap", {}).get("5", {})
    slot_robust = slot.get("validation_execution_robustness", {})
    if not isinstance(slot_robust, dict):
        slot_robust = {}
    slot_robust_metrics = slot_robust.get("metrics", {})
    if not isinstance(slot_robust_metrics, dict):
        slot_robust_metrics = {}
    slot_robust_statistics = slot_robust.get("statistical_evidence", {})
    if not isinstance(slot_robust_statistics, dict):
        slot_robust_statistics = {}
    slot_robust_bootstrap = slot_robust_statistics.get("block_bootstrap", {})
    if not isinstance(slot_robust_bootstrap, dict):
        slot_robust_bootstrap = {}
    slot_robust_five_day = slot_robust_bootstrap.get("5", {})
    if not isinstance(slot_robust_five_day, dict):
        slot_robust_five_day = {}
    slot_robust_interval = slot_robust_five_day.get("sharpe_ci95")
    try:
        slot_robust_fee = float(slot_robust.get("fee_bps_per_side"))
        slot_robust_delay = float(slot_robust.get("entry_delay_minutes"))
        slot_robust_sharpe = float(slot_robust_metrics.get("annualized_sharpe"))
        slot_robust_bounds = (
            [float(value) for value in slot_robust_interval]
            if isinstance(slot_robust_interval, list) else []
        )
        slot_robust_pass = (
            all(math.isfinite(value) for value in (
                slot_robust_fee, slot_robust_delay, slot_robust_sharpe,
                *slot_robust_bounds,
            ))
            and len(slot_robust_bounds) == 2
            and slot_robust_bounds[0] <= slot_robust_bounds[1]
            and slot_robust_fee == 10.0
            and slot_robust_delay == 15.0
            and slot_robust_sharpe >= 1.5
            and slot_robust_bounds[0] >= 0.0
        )
    except (TypeError, ValueError):
        slot_robust_pass = False
    rl_gate = rl.get("gate", {})
    rl_evidence = rl.get("selected_candidate_evidence", {}).get("block_bootstrap", {}).get("5", {})
    families = {
        "same_slot_intraday_rule": {
            "internal_gate_status": slot_gate.get("status"),
            "selected_validation_sharpe": slot.get("selected_validation_rule", {}).get(
                "validation_annualized_sharpe"
            ),
            "five_session_sharpe_ci95": slot_evidence.get("sharpe_ci95"),
            "internal_adjusted_p": slot.get("selection_adjusted_bootstrap", {}).get("p_value"),
            "robust_execution_fee_bps_per_side": slot_robust.get("fee_bps_per_side"),
            "robust_execution_entry_delay_minutes": slot_robust.get("entry_delay_minutes"),
            "robust_execution_validation_sharpe": slot_robust_metrics.get("annualized_sharpe"),
            "robust_execution_five_session_sharpe_ci95": slot_robust_interval,
            "robust_execution_gate_passed": slot_robust_pass,
        },
        "stockfish_rl_seed_checkpoint_batch": {
            "internal_gate_status": rl_gate.get("status"),
            "selected_validation_sharpe": rl.get("selected_candidate", {}).get(
                "annualized_sharpe"
            ),
            "five_session_sharpe_ci95": rl_evidence.get("sharpe_ci95"),
            "internal_adjusted_p": rl.get("joint_checkpoint_seed_bootstrap", {}).get("p_value"),
        },
    }
    p_values = []
    failures = []
    family_count = len(families)
    for name, evidence in families.items():
        sharpe = evidence["selected_validation_sharpe"]
        interval = evidence["five_session_sharpe_ci95"]
        p_value = evidence["internal_adjusted_p"]
        if (not isinstance(sharpe, (int, float)) or not math.isfinite(float(sharpe))
                or not isinstance(interval, list) or len(interval) != 2
                or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in interval)
                or not isinstance(p_value, (int, float)) or not math.isfinite(float(p_value))
                or not 0.0 <= float(p_value) <= 1.0):
            evidence["family_gate_status"] = "rejected_before_test"
            failures.append(f"{name} is missing finite validation evidence")
            continue
        p_values.append(float(p_value))
        family_adjusted = min(1.0, family_count * float(p_value))
        evidence["family_adjusted_p"] = family_adjusted
        passed = (
            evidence["internal_gate_status"] == "passed"
            and float(sharpe) >= 1.5
            and float(interval[0]) >= 0.0
            and family_adjusted <= 0.05
            and (name != "same_slot_intraday_rule" or slot_robust_pass)
        )
        evidence["family_gate_status"] = "passed" if passed else "rejected_before_test"
        if not passed:
            failures.append(f"{name} failed the project-family validation gate")

    all_evidence_finite = len(p_values) == family_count
    family_adjusted_p = (
        min(1.0, family_count * min(p_values)) if all_evidence_finite else 1.0
    )
    if not all_evidence_finite:
        for evidence in families.values():
            evidence["family_gate_status"] = "rejected_before_test"
    return {
        "protocol": "validation-only comparison with Bonferroni correction across the two current strategy families",
        "validation_start": slot_start,
        "validation_end": slot_end,
        "family_count": family_count,
        "family_adjusted_minimum_p": family_adjusted_p,
        "families": families,
        "test_block_opened": False,
        "prior_project_searches_corrected": False,
        "status": "passed" if all_evidence_finite and any(
            family.get("family_gate_status") == "passed" for family in families.values()
        ) else "rejected_before_test",
        "failures": failures,
        "scope_note": "This correction covers only the current same-slot rule grid and supplied RL seed/checkpoint batch. Previously explored project strategies remain outside this family-wise correction.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-report", required=True, type=Path)
    parser.add_argument("--rl-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = combine_validation_reports(
            slot_report=args.slot_report, rl_report=args.rl_report,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
