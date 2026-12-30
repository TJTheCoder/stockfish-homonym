import json

import pandas as pd
import pytest

from stockfish_homonym.train.small_account_share_stress import _simulate_capital, run


def _fixture_files(tmp_path):
    positions = tmp_path / "positions.csv"
    daily = tmp_path / "daily.csv"
    rows = [
        {"fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long",
         "weight": 0.5, "open": 100.0, "close": 110.0},
        {"fill_timestamp": "2024-01-02", "symbol": "BBB", "side": "short",
         "weight": 0.5, "open": 100.0, "close": 90.0},
        {"fill_timestamp": "2024-01-03", "symbol": "AAA", "side": "long",
         "weight": 0.5, "open": 100.0, "close": 90.0},
        {"fill_timestamp": "2024-01-03", "symbol": "BBB", "side": "short",
         "weight": 0.5, "open": 100.0, "close": 110.0},
    ]
    pd.DataFrame(rows).to_csv(positions, index=False)
    first = 0.05 + 0.05 - 0.000525 - 0.000475 - 0.5 * 0.05 / 252
    second = -0.05 - 0.05 - 0.000475 - 0.000525 - 0.5 * 0.05 / 252
    pd.DataFrame({
        "timestamp": ["2024-01-02", "2024-01-03"],
        "daily_return": [first, second],
    }).to_csv(daily, index=False)
    return positions, daily


def test_share_rounding_reconciles_continuous_reference_and_scales_positions(tmp_path):
    positions, daily = _fixture_files(tmp_path)
    output = tmp_path / "share_stress.json"
    result = run(
        positions_path=positions, daily_path=daily, output_path=output,
        capital_levels=[100.0, 200.0], fee_bps_per_side=5.0,
        borrow_apr=0.05, replicates=20,
    )

    small, larger = result["capital_results"]
    assert result["continuous_reconciliation"]["maximum_absolute_daily_return_difference"] < 1e-15
    assert small["filled_order_count"] == 0
    assert small["mean_realized_gross_exposure"] == 0.0
    assert larger["filled_order_count"] == 4
    daily_rows = pd.read_csv(tmp_path / "share_stress_daily.csv")
    first_day = daily_rows.loc[
        daily_rows.starting_capital_usd.eq(200.0)
        & daily_rows.date.eq("2024-01-02")
    ].iloc[0]
    assert first_day.daily_return == pytest.approx(0.09890079365079365)
    assert json.loads(output.read_text())["assumptions"]["share_rule"] == (
        "whole shares, rounded down; odd lots allowed"
    )


def test_share_rounding_fails_if_saved_returns_do_not_reconcile(tmp_path):
    positions, daily = _fixture_files(tmp_path)
    frame = pd.read_csv(daily)
    frame.loc[0, "daily_return"] += 0.01
    frame.to_csv(daily, index=False)

    with pytest.raises(ValueError, match="does not reconcile"):
        run(
            positions_path=positions, daily_path=daily,
            output_path=tmp_path / "share_stress.json", capital_levels=[100.0],
            replicates=20,
        )


def test_share_rounding_replays_daily_risk_multipliers(tmp_path):
    positions, daily = _fixture_files(tmp_path)
    reference = pd.read_csv(daily)
    reference["scale"] = [0.5, 0.25]
    reference["risk_return"] = reference.daily_return * reference.scale
    risk_daily = tmp_path / "risk_daily.csv"
    reference.to_csv(risk_daily, index=False)

    result = run(
        positions_path=positions, daily_path=risk_daily,
        output_path=tmp_path / "risk_share_stress.json",
        capital_levels=[1000.0], fee_bps_per_side=5.0,
        borrow_apr=0.05, replicates=20,
        daily_return_column="risk_return", risk_multiplier_column="scale",
    )

    assert result["continuous_reconciliation"]["maximum_absolute_daily_return_difference"] < 1e-15
    daily_rows = pd.read_csv(tmp_path / "risk_share_stress_daily.csv")
    assert daily_rows.iloc[0].target_gross_exposure == pytest.approx(0.5)


def test_share_rounding_enforces_daily_gross_entry_cap(tmp_path):
    positions, daily = _fixture_files(tmp_path)
    result = run(
        positions_path=positions, daily_path=daily,
        output_path=tmp_path / "capped_share_stress.json",
        capital_levels=[1000.0], fee_bps_per_side=5.0,
        borrow_apr=0.05, replicates=20,
        max_gross_entry_notional_usd=300.0,
    )

    summary = result["capital_results"][0]
    assert summary["sessions_hard_cap_bound"] == 2
    assert summary["max_target_gross_entry_notional_usd"] == pytest.approx(300.0)
    assert summary["max_realized_gross_entry_notional_usd"] == pytest.approx(200.0)
    daily_rows = pd.read_csv(tmp_path / "capped_share_stress_daily.csv")
    assert daily_rows.target_gross_entry_notional_usd.max() <= 300.0
    assert daily_rows.realized_gross_entry_notional_usd.max() <= 300.0
    assert result["assumptions"]["max_gross_entry_notional_usd"] == 300.0


def test_share_simulation_caps_gross_exposure_at_equity_by_default():
    positions = pd.DataFrame([
        {"fill_timestamp": pd.Timestamp("2024-01-02"), "weight": 0.75,
         "open": 10.0, "close_ratio": 1.0, "side": "long"},
        {"fill_timestamp": pd.Timestamp("2024-01-02"), "weight": 0.75,
         "open": 20.0, "close_ratio": 1.0, "side": "short"},
    ])

    _, daily_rows, summary = _simulate_capital(
        positions, pd.DatetimeIndex(["2024-01-02"]), starting_capital=100.0,
        fee_bps_per_side=0.0, borrow_apr=0.0,
    )

    assert summary["max_target_gross_entry_notional_usd"] == pytest.approx(100.0)
    assert summary["mean_target_gross_exposure"] == pytest.approx(1.0)
    assert daily_rows[0]["realized_gross_entry_notional_usd"] <= 100.0


def test_share_rounding_rejects_invalid_daily_gross_entry_cap(tmp_path):
    positions, daily = _fixture_files(tmp_path)

    with pytest.raises(ValueError, match="settings must be valid"):
        run(
            positions_path=positions, daily_path=daily,
            output_path=tmp_path / "capped_share_stress.json",
            capital_levels=[1000.0], replicates=20,
            max_gross_entry_notional_usd=0.0,
        )
