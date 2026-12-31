import json

import pytest

from stockfish_homonym.train.strategy_family_validation import combine_validation_reports


def _write_reports(tmp_path, *, slot_p=0.01, rl_p=0.20, slot_test=False,
                   rl_test=False, rl_start="2023-12-27 00:00:00"):
    slot = {
        "split": {
            "validation_start": "2023-12-27 00:00:00",
            "validation_end": "2024-12-24 00:00:00",
            "test_block_opened": slot_test,
        },
        "selected_validation_rule": {"validation_annualized_sharpe": 1.8},
        "validation_evidence": {"block_bootstrap": {"5": {"sharpe_ci95": [0.1, 2.8]}}},
        "selection_adjusted_bootstrap": {"p_value": slot_p},
        "validation_execution_robustness": {
            "fee_bps_per_side": 10.0,
            "entry_delay_minutes": 15,
            "metrics": {"annualized_sharpe": 1.6},
            "statistical_evidence": {
                "block_bootstrap": {"5": {"sharpe_ci95": [0.1, 2.5]}},
            },
        },
        "validation_gate": {"status": "passed"},
    }
    rl = {
        "validation_start": rl_start,
        "validation_end": "2024-12-24 00:00:00",
        "test_block_opened": rl_test,
        "selected_candidate": {"annualized_sharpe": 1.7},
        "selected_candidate_evidence": {
            "block_bootstrap": {"5": {"sharpe_ci95": [0.05, 2.6]}},
        },
        "joint_checkpoint_seed_bootstrap": {"p_value": rl_p},
        "gate": {"status": "passed"},
    }
    slot_path = tmp_path / "slot.json"
    rl_path = tmp_path / "rl.json"
    slot_path.write_text(json.dumps(slot))
    rl_path.write_text(json.dumps(rl))
    return slot_path, rl_path


def test_family_gate_applies_bonferroni_across_two_strategy_families(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, slot_p=0.01, rl_p=0.20)

    result = combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    assert result["family_adjusted_minimum_p"] == pytest.approx(0.02)
    assert result["families"]["same_slot_intraday_rule"]["family_gate_status"] == "passed"
    assert result["families"]["stockfish_rl_seed_checkpoint_batch"]["family_gate_status"] == "rejected_before_test"
    assert result["test_block_opened"] is False


def test_family_gate_rejects_when_both_individual_p_values_exceed_half_threshold(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, slot_p=0.03, rl_p=0.03)

    result = combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    assert result["family_adjusted_minimum_p"] == pytest.approx(0.06)
    assert result["status"] == "rejected_before_test"


def test_family_gate_requires_matching_dates_and_closed_tests(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, rl_start="2024-01-02 00:00:00")
    with pytest.raises(ValueError, match="identical validation dates"):
        combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    slot_path, rl_path = _write_reports(tmp_path, slot_test=True)
    with pytest.raises(ValueError, match="slot report must have kept"):
        combine_validation_reports(slot_report=slot_path, rl_report=rl_path)


def test_family_gate_rejects_slot_candidate_without_robust_cost_delay_evidence(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, slot_p=0.001, rl_p=0.001)
    slot = json.loads(slot_path.read_text())
    slot["validation_execution_robustness"]["metrics"]["annualized_sharpe"] = 1.49
    slot_path.write_text(json.dumps(slot))

    result = combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    assert result["families"]["same_slot_intraday_rule"]["robust_execution_gate_passed"] is False
    assert result["families"]["same_slot_intraday_rule"]["family_gate_status"] == "rejected_before_test"


def test_family_gate_rejects_nonfinite_robust_interval(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, slot_p=0.001, rl_p=0.001)
    slot = json.loads(slot_path.read_text())
    slot["validation_execution_robustness"]["statistical_evidence"]["block_bootstrap"]["5"][
        "sharpe_ci95"
    ] = [0.1, float("nan")]
    slot_path.write_text(json.dumps(slot))

    result = combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    assert result["families"]["same_slot_intraday_rule"]["robust_execution_gate_passed"] is False
    assert result["families"]["same_slot_intraday_rule"]["family_gate_status"] == "rejected_before_test"


def test_family_gate_requires_the_declared_exact_cost_and_delay(tmp_path):
    slot_path, rl_path = _write_reports(tmp_path, slot_p=0.001, rl_p=0.001)
    slot = json.loads(slot_path.read_text())
    slot["validation_execution_robustness"]["fee_bps_per_side"] = 25.0
    slot_path.write_text(json.dumps(slot))

    result = combine_validation_reports(slot_report=slot_path, rl_report=rl_path)

    assert result["families"]["same_slot_intraday_rule"]["robust_execution_gate_passed"] is False
    assert result["families"]["same_slot_intraday_rule"]["family_gate_status"] == "rejected_before_test"
