import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.train.intraday_slot_momentum import (
    _robust_execution_passes,
    _should_open_test,
    build_slot_panels,
    replay_candidate,
)


def _bar(timestamp, open_price, high, low, close, volume, symbol="AAA"):
    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "open": float(open_price),
        "high": float(high),
        "low": float(low),
        "close": float(close),
        "volume": float(volume),
    }


def test_same_slot_signal_uses_only_prior_sessions_and_delay_uses_second_bar():
    sessions = pd.bdate_range("2026-01-05", periods=21)
    rows = []
    calendar = []
    for index, session in enumerate(sessions):
        date = session.strftime("%Y-%m-%d")
        calendar.append({"date": date, "open": "09:30", "close": "16:00"})
        opening = 100.0
        slot_close = 104.0 if index == 0 else 101.0
        if index == 20:
            slot_close = 110.0  # Must not enter today's signal.
        first_close = slot_close - 1.0
        rows.extend([
            _bar(f"{date} 09:30:00", opening, max(opening, first_close) + 1,
                 min(opening, first_close) - 1, first_close, 100),
            _bar(f"{date} 09:45:00", first_close, slot_close + 1,
                 first_close - 1, slot_close, 120),
        ])
    panels = build_slot_panels(
        pd.DataFrame(rows), calendar, benchmark="SPY",
        minimum_price=5, minimum_dollar_adv=0, adv_sessions=1,
    )
    slot = panels["slot_panels"][0]
    expected_prior_mean = (0.04 + 19 * 0.01) / 20

    assert slot["signals"][20].iloc[20, 0] == pytest.approx(expected_prior_mean)
    assert slot["returns"][0].iloc[20, 0] == pytest.approx(0.10)
    assert slot["returns"][15].iloc[20, 0] == pytest.approx(110 / 109 - 1)
    assert bool(slot["eligible"].iloc[20, 0])


def test_replay_applies_cash_cap_exposure_and_two_sided_fees():
    sessions = pd.DatetimeIndex(["2026-01-05"])
    daily = replay_candidate(
        sessions=sessions,
        scores=np.array([[1.0]]),
        entry_prices=np.array([[100.0]]),
        exit_prices=np.array([[110.0]]),
        eligible=np.array([[True]]),
        start=0,
        stop=1,
        top_k=1,
        starting_capital=1_000.0,
        daily_entry_cap=1_000.0,
        exposure=0.75,
        fee_bps_per_side=5.0,
    )

    assert daily.iloc[0].gross_leverage_at_entry == pytest.approx(0.70)
    assert daily.iloc[0].turnover == pytest.approx(1.47)
    assert daily.iloc[0].daily_return == pytest.approx(0.069265)
    assert daily.iloc[0].equity == pytest.approx(1_069.265)


def test_replay_rejects_exposure_above_one_x():
    with pytest.raises(ValueError, match="exposure"):
        replay_candidate(
            sessions=pd.DatetimeIndex(["2026-01-05"]),
            scores=np.array([[1.0]]),
            entry_prices=np.array([[100.0]]),
            exit_prices=np.array([[100.0]]),
            eligible=np.array([[True]]),
            start=0, stop=1, top_k=1,
            starting_capital=1_000.0, daily_entry_cap=1_000.0,
            exposure=1.01, fee_bps_per_side=5.0,
        )


def test_failed_validation_gate_never_opens_test_block():
    assert not _should_open_test(
        gate_failures=["Sharpe below minimum"], validation_only=False,
    )


def test_validation_only_mode_keeps_test_closed_even_when_gate_passes():
    assert not _should_open_test(gate_failures=[], validation_only=True)


def test_passing_gate_opens_test_only_in_non_exploratory_mode():
    assert _should_open_test(gate_failures=[], validation_only=False)


def test_robust_execution_gate_requires_ten_bp_and_fifteen_minute_delay():
    evidence = {
        "fee_bps_per_side": 10.0,
        "entry_delay_minutes": 15,
        "metrics": {"annualized_sharpe": 1.6},
        "statistical_evidence": {
            "block_bootstrap": {"5": {"sharpe_ci95": [0.1, 2.8]}},
        },
    }
    assert _robust_execution_passes(evidence)
    evidence["fee_bps_per_side"] = 25.0
    assert not _robust_execution_passes(evidence)
    evidence["fee_bps_per_side"] = 5.0
    assert not _robust_execution_passes(evidence)
    evidence["fee_bps_per_side"] = 10.0
    evidence["entry_delay_minutes"] = 0
    assert not _robust_execution_passes(evidence)
    evidence["entry_delay_minutes"] = 15
    evidence["statistical_evidence"]["block_bootstrap"]["5"]["sharpe_ci95"][0] = -0.01
    assert not _robust_execution_passes(evidence)
    evidence["statistical_evidence"]["block_bootstrap"]["5"]["sharpe_ci95"] = [0.1, float("nan")]
    assert not _robust_execution_passes(evidence)
    assert not _robust_execution_passes({"statistical_evidence": None})
