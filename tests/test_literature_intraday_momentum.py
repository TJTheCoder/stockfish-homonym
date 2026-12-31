from __future__ import annotations

import pandas as pd
import pytest

from stockfish_homonym.train.literature_intraday_momentum import (
    build_session_inputs,
    replay_directional,
)


def _bars(*, omit_last_close_bar: bool = False) -> pd.DataFrame:
    rows = []
    sessions = [
        ("2025-01-02", 10.0, 10.2, 10.5, 10.6, 10.7),
        ("2025-01-03", 10.75, 10.9, 11.0, 11.1, 11.2),
    ]
    for day, open_930, close_945, open_1530, open_1545, close_1545 in sessions:
        values = [
            ("09:30", open_930, open_930),
            ("09:45", open_930, close_945),
            ("15:30", open_1530, open_1545),
            ("15:45", open_1545, close_1545),
        ]
        if omit_last_close_bar and day == "2025-01-03":
            values.pop()
        for clock, open_price, close_price in values:
            rows.append({
                "timestamp": f"{day} {clock}:00",
                "symbol": "SPY",
                "open": open_price,
                "close": close_price,
            })
    return pd.DataFrame(rows)


def test_signal_uses_prior_close_and_completed_first_half_hour_only():
    inputs = build_session_inputs(
        _bars(), benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=0,
    )
    second = inputs.iloc[1]
    assert second.signal_return == pytest.approx(10.9 / 10.7 - 1.0)
    assert second.entry_timestamp == pd.Timestamp("2025-01-03 15:30:00")
    assert second.exit_timestamp == pd.Timestamp("2025-01-03 16:00:00")

    altered = _bars()
    future = altered.timestamp.str.startswith("2025-01-03") & altered.timestamp.str.contains("15:30|15:45")
    altered.loc[future, "close"] *= 1.5
    altered_inputs = build_session_inputs(
        altered, benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=0,
    )
    assert altered_inputs.iloc[1].signal_return == pytest.approx(second.signal_return)


def test_one_bar_execution_delay_moves_entry_to_final_bar_open():
    inputs = build_session_inputs(
        _bars(), benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=1,
    )
    assert inputs.iloc[1].entry_timestamp == pd.Timestamp("2025-01-03 15:45:00")


def test_positive_signal_only_goes_long_and_gross_entry_stays_within_one_x():
    inputs = build_session_inputs(
        _bars(), benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=0,
    )
    replay = replay_directional(
        inputs, starting_capital=1_000.0, daily_entry_cap=400.0,
        exposure=1.0, fee_bps_per_side=10.0,
    )
    assert replay.active_position.tolist() == [False, True]
    assert replay.entry_notional_usd.max() == pytest.approx(400.0)
    assert replay.gross_leverage_at_entry.max() == pytest.approx(0.4)
    assert replay.daily_return.iloc[1] < (11.2 / 11.0 - 1.0)


def test_two_bar_latency_and_missing_final_bar_leave_strategy_flat():
    two_bar = build_session_inputs(
        _bars(), benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=2,
    )
    two_bar_replay = replay_directional(
        two_bar, starting_capital=1_000.0, daily_entry_cap=1_000.0,
        exposure=0.75, fee_bps_per_side=10.0,
    )
    assert not two_bar_replay.active_position.any()

    incomplete = build_session_inputs(
        _bars(omit_last_close_bar=True), benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=0,
    )
    assert not bool(incomplete.iloc[1].complete_final_bar)
    assert not bool(incomplete.iloc[1].signal_available)


def test_short_signal_is_collateralized_and_charged_borrow():
    bars = _bars()
    bars.loc[bars.timestamp == "2025-01-03 09:45:00", "close"] = 10.0
    inputs = build_session_inputs(
        bars, benchmark="SPY",
        calendar_closes={"2025-01-02": "16:00", "2025-01-03": "16:00"},
        latency_bars=0,
    )
    replay = replay_directional(
        inputs, starting_capital=1_000.0, daily_entry_cap=1_000.0,
        exposure=0.75, fee_bps_per_side=5.0, allow_short=True, borrow_apr=0.05,
    )
    assert replay.position_side.tolist() == [0, -1]
    assert replay.gross_leverage_at_entry.max() == pytest.approx(0.75)
    assert replay.short_borrow_cost_usd.iloc[1] > 0.0
