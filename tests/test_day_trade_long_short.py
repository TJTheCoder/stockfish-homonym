import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.train.day_trade_long_short import _returns_for_rule


def _small_market():
    predictions = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    opens = np.full((2, 4), 100.0)
    closes = np.array([[100.0] * 4, [110.0, 100.0, 100.0, 120.0]])
    liquidity = np.ones((2, 4), dtype=bool)
    benchmark = pd.Series([100.0, 100.0])
    ranked = [np.arange(4), np.arange(4)]
    return predictions, opens, closes, liquidity, benchmark, ranked


@pytest.mark.parametrize(
    ("side", "expected_return", "expected_turnover"),
    [
        ("long_short", 0.04, 1.72),
        ("long_only", 0.16, 1.76),
        ("short_only", -0.08, 1.68),
    ],
)
def test_returns_for_rule_applies_exposure_and_costs_to_selected_sides(
    side, expected_return, expected_turnover
):
    predictions, opens, closes, liquidity, benchmark, ranked = _small_market()

    returns, turnover = _returns_for_rule(
        predictions,
        opens,
        closes,
        liquidity,
        benchmark,
        start=0,
        stop=1,
        top_k=1,
        gate_window=0,
        gross_exposure=0.8,
        fee_bps=0.0,
        borrow_apr=0.0,
        side=side,
        ranked_candidates=ranked,
    )

    assert returns[0] == pytest.approx(expected_return)
    assert turnover[0] == pytest.approx(expected_turnover)


def test_returns_for_rule_rejects_unknown_side():
    predictions, opens, closes, liquidity, benchmark, ranked = _small_market()

    with pytest.raises(ValueError, match="unsupported portfolio side"):
        _returns_for_rule(
            predictions,
            opens,
            closes,
            liquidity,
            benchmark,
            start=0,
            stop=1,
            top_k=1,
            gate_window=0,
            gross_exposure=0.8,
            fee_bps=0.0,
            borrow_apr=0.0,
            side="both",
            ranked_candidates=ranked,
        )


def test_returns_for_rule_uses_stale_signal_with_next_open_fill():
    predictions = np.array([
        [3.0, 2.0, 1.0, 0.0],
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0, 3.0],
    ])
    opens = np.full((3, 4), 100.0)
    closes = np.array([
        [100.0] * 4,
        [100.0] * 4,
        [110.0, 100.0, 100.0, 120.0],
    ])
    liquidity = np.ones((3, 4), dtype=bool)
    benchmark = pd.Series([100.0, 100.0, 100.0])
    ranked = [
        np.array([3, 2, 1, 0]),
        np.array([0, 1, 2, 3]),
        np.array([0, 1, 2, 3]),
    ]

    returns, _ = _returns_for_rule(
        predictions,
        opens,
        closes,
        liquidity,
        benchmark,
        start=1,
        stop=2,
        top_k=1,
        gate_window=0,
        gross_exposure=0.75,
        fee_bps=0.0,
        borrow_apr=0.0,
        side="short_only",
        latency_sessions=1,
        ranked_candidates=ranked,
    )

    assert returns[0] == pytest.approx(-0.15)


def test_returns_for_rule_normalizes_optional_weights_to_side_exposure():
    predictions, opens, closes, liquidity, benchmark, ranked = _small_market()
    position_weights = np.array([[1.0, 1.0, 1.0, 3.0], [1.0, 1.0, 1.0, 3.0]])

    returns, turnover = _returns_for_rule(
        predictions,
        opens,
        closes,
        liquidity,
        benchmark,
        start=0,
        stop=1,
        top_k=2,
        gate_window=0,
        gross_exposure=0.8,
        fee_bps=0.0,
        borrow_apr=0.0,
        side="long_only",
        position_weights=position_weights,
        ranked_candidates=ranked,
    )

    assert returns[0] == pytest.approx(0.12)
    assert turnover[0] == pytest.approx(1.72)


def test_returns_for_rule_drops_rule201_blocked_short_without_reallocation():
    predictions = np.array([[0.0, 1.0], [0.0, 1.0]])
    opens = np.full((2, 2), 100.0)
    closes = np.array([[100.0, 100.0], [110.0, 100.0]])
    liquidity = np.ones((2, 2), dtype=bool)
    benchmark = pd.Series([100.0, 100.0])
    excluded = np.zeros_like(liquidity)
    excluded[1, 0] = True

    returns, turnover = _returns_for_rule(
        predictions, opens, closes, liquidity, benchmark,
        start=0, stop=1, top_k=1, gate_window=0,
        gross_exposure=0.75, fee_bps=0.0, borrow_apr=0.0,
        side="short_only", short_entry_excluded=excluded,
    )

    assert returns[0] == pytest.approx(0.0)
    assert turnover[0] == pytest.approx(0.0)


def test_returns_for_rule_reallocates_rule201_blocked_short_to_next_candidate():
    predictions = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    opens = np.full((2, 3), 100.0)
    closes = np.array([[100.0, 100.0, 100.0], [90.0, 80.0, 110.0]])
    liquidity = np.ones((2, 3), dtype=bool)
    benchmark = pd.Series([100.0, 100.0])
    excluded = np.zeros_like(liquidity)
    excluded[1, 0] = True

    returns, turnover = _returns_for_rule(
        predictions, opens, closes, liquidity, benchmark,
        start=0, stop=1, top_k=1, gate_window=0,
        gross_exposure=0.75, fee_bps=0.0, borrow_apr=0.0,
        side="short_only", short_entry_excluded=excluded,
        reallocate_rule201_blocked_shorts=True,
    )

    assert returns[0] == pytest.approx(0.15)
    assert turnover[0] == pytest.approx(1.35)
