import numpy as np
import pandas as pd

from stockfish_homonym.train.day_trade_factor_walkforward import (
    _apply_max_range_filter,
    _position_audit,
    _rule201_proxy_description,
    _selection_adjusted_bootstrap_pvalue,
    _validation_gate_failures,
)


def test_rule201_proxy_description_reports_reallocation_mode():
    assert _rule201_proxy_description(reallocate=True).endswith(
        "reallocate to next-ranked eligible short"
    )
    assert _rule201_proxy_description(reallocate=False).endswith("no reallocation")


def test_max_range_filter_applies_only_to_known_bounded_signals():
    eligible = pd.DataFrame([[True, True, False]], columns=["AAA", "BBB", "CCC"])
    ranges = pd.DataFrame([[0.02, 0.08, 0.01]], columns=["AAA", "BBB", "CCC"])

    filtered = _apply_max_range_filter(eligible, ranges, 0.05)

    assert filtered.iloc[0].tolist() == [True, False, False]
    assert _apply_max_range_filter(eligible, ranges, None) is eligible


def test_validation_gate_rejects_weak_sharpe_and_bootstrap_evidence():
    failures = _validation_gate_failures(
        1.2, -0.1, minimum_sharpe=1.5, minimum_bootstrap_lower=0.0,
    )

    assert len(failures) == 2
    assert "validation Sharpe" in failures[0]
    assert "bootstrap lower bound" in failures[1]


def test_validation_gate_allows_rule_that_meets_both_thresholds():
    assert _validation_gate_failures(
        1.8, 0.2, minimum_sharpe=1.5, minimum_bootstrap_lower=0.0,
    ) == []


def test_validation_gate_rejects_missing_bootstrap_evidence():
    failures = _validation_gate_failures(
        2.0, float("nan"), minimum_sharpe=1.5, minimum_bootstrap_lower=0.0,
    )

    assert failures == ["five-session validation bootstrap lower bound is non-finite"]


def test_selection_adjusted_bootstrap_covers_the_entire_candidate_grid():
    rng = np.random.default_rng(14)
    streams = rng.normal(0.0, 0.01, size=(12, 100))

    result = _selection_adjusted_bootstrap_pvalue(
        streams, replicates=100, block_days=5, seed=91,
    )

    assert result["candidates"] == 12
    assert result["replicates"] == 100
    assert 1 / 101 <= result["p_value"] <= 1.0
    assert np.isfinite(result["null_max_sharpe_95"])


def test_selection_adjusted_bootstrap_rejects_nonfinite_streams():
    streams = np.zeros((2, 30), dtype=float)
    streams[1, 0] = np.nan

    try:
        _selection_adjusted_bootstrap_pvalue(streams, replicates=100)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("nonfinite candidate returns should fail closed")


def test_position_audit_omits_rule201_blocked_short_without_reallocation():
    timestamps = pd.date_range("2026-01-02", periods=2, freq="B")
    symbols = ["AAA", "BBB"]
    opens = np.full((2, 2), 100.0)
    closes = np.array([[100.0, 100.0], [90.0, 120.0]])
    eligible = np.ones((2, 2), dtype=bool)
    signal = np.array([[0.0, 1.0], [0.0, 1.0]])
    excluded = np.zeros_like(eligible)
    excluded[1, 0] = True

    positions = _position_audit(
        timestamps, symbols, opens, closes, eligible, signal,
        pd.Series([100.0, 100.0]), first_fill=1, stop_fill=2,
        top_k=1, gate_window=0, gross_exposure=0.75,
        fee_bps=0.0, borrow_apr=0.0, factor="range_mean_20",
        side="short_only", short_entry_excluded=excluded,
    )

    assert positions.empty


def test_position_audit_keeps_unblocked_short_selection():
    timestamps = pd.date_range("2026-01-02", periods=2, freq="B")
    symbols = ["AAA", "BBB"]
    opens = np.full((2, 2), 100.0)
    closes = np.array([[100.0, 100.0], [90.0, 120.0]])
    eligible = np.ones((2, 2), dtype=bool)
    signal = np.array([[0.0, 1.0], [0.0, 1.0]])

    positions = _position_audit(
        timestamps, symbols, opens, closes, eligible, signal,
        pd.Series([100.0, 100.0]), first_fill=1, stop_fill=2,
        top_k=1, gate_window=0, gross_exposure=0.75,
        fee_bps=0.0, borrow_apr=0.0, factor="range_mean_20",
        side="short_only",
    )

    assert positions.symbol.tolist() == ["AAA"]
    assert positions.weight.tolist() == [0.75]


def test_position_audit_reallocates_blocked_short_to_next_candidate():
    timestamps = pd.date_range("2026-01-02", periods=2, freq="B")
    symbols = ["AAA", "BBB", "CCC"]
    opens = np.full((2, 3), 100.0)
    closes = np.array([[100.0, 100.0, 100.0], [90.0, 80.0, 110.0]])
    eligible = np.ones((2, 3), dtype=bool)
    signal = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    excluded = np.zeros_like(eligible)
    excluded[1, 0] = True

    positions = _position_audit(
        timestamps, symbols, opens, closes, eligible, signal,
        pd.Series([100.0, 100.0]), first_fill=1, stop_fill=2,
        top_k=1, gate_window=0, gross_exposure=0.75,
        fee_bps=0.0, borrow_apr=0.0, factor="range_mean_20",
        side="short_only", short_entry_excluded=excluded,
        reallocate_rule201_blocked_shorts=True,
    )

    assert positions.symbol.tolist() == ["BBB"]
    assert positions.weight.tolist() == [0.75]
