import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.train.frozen_position_cost_stress import (
    _load_prices,
    _metrics,
    _position_map,
    _replay,
    _required_price_keys,
)


def test_raw_price_loader_quarantines_impossible_ohlc_rows(tmp_path):
    bars = tmp_path / "bars.csv"
    pd.DataFrame([
        {"timestamp": "2024-01-02", "symbol": "AAA", "open": 10.0,
         "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0},
        {"timestamp": "2024-01-03", "symbol": "AAA", "open": 10.0,
         "high": 9.0, "low": 8.0, "close": 8.5, "volume": 100.0},
    ]).to_csv(bars, index=False)

    prices = _load_prices(bars, {"2024-01-02|AAA", "2024-01-03|AAA"})

    assert prices == {"2024-01-02|AAA": (10.0, 9.0, 10.5)}


def test_raw_price_loader_rejects_duplicate_selected_bars(tmp_path):
    bars = tmp_path / "bars.csv"
    pd.DataFrame([
        {"timestamp": "2024-01-02", "symbol": "AAA", "open": 10.0,
         "high": 11.0, "low": 9.0, "close": 10.5},
        {"timestamp": "2024-01-02", "symbol": "AAA", "open": 10.0,
         "high": 11.0, "low": 9.0, "close": 10.5},
    ]).to_csv(bars, index=False)

    with pytest.raises(ValueError, match="duplicate selected symbol/date"):
        _load_prices(bars, {"2024-01-02|AAA"})


def test_position_map_rejects_invalid_weights_and_normalized_duplicates():
    base = {
        "fill_timestamp": pd.Timestamp("2024-01-02"), "side": "short",
        "weight": 0.25, "fold": 1,
    }
    invalid = pd.DataFrame([{**base, "symbol": "AAA", "weight": 0.0}])
    with pytest.raises(ValueError, match="finite and positive"):
        _position_map(invalid)

    duplicate = pd.DataFrame([
        {**base, "symbol": "BRK.B"}, {**base, "symbol": "BRK-B"},
    ])
    with pytest.raises(ValueError, match="duplicate symbol/date"):
        _position_map(duplicate)


def test_replay_accounts_for_short_return_fee_and_borrow():
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    selected = {dates[0]: [("AAA", 0.75)], dates[1]: []}
    prices = {
        "2024-01-02|AAA": (100.0, 95.0, 90.0),
        "2024-01-03|AAA": (100.0, 95.0, 110.0),
    }

    returns, turnover, missing, rejected, history_missing = _replay(
        dates, selected, prices, lag=0, fee_bps=5.0, borrow_apr=0.05,
    )

    expected_turnover = 0.75 * (1.0 + 0.9)
    expected_return = 0.75 * (1.0 - 0.9) - 5.0 / 10_000 * expected_turnover - 0.05 / 252 * 0.75
    assert np.isclose(returns[0], expected_return)
    assert np.isclose(turnover[0], expected_turnover)
    assert returns[1] == 0.0
    assert missing == 0
    assert rejected == 0
    assert history_missing == 0


def test_replay_lag_uses_previous_session_selection_and_current_prices():
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    selected = {dates[0]: [("AAA", 0.75)], dates[1]: []}
    prices = {"2024-01-03|AAA": (100.0, 95.0, 110.0)}

    returns, _, missing, rejected, history_missing = _replay(
        dates, selected, prices, lag=1, fee_bps=5.0, borrow_apr=0.05,
    )

    expected_turnover = 0.75 * (1.0 + 1.1)
    expected_return = 0.75 * (1.0 - 1.1) - 5.0 / 10_000 * expected_turnover - 0.05 / 252 * 0.75
    assert returns[0] == 0.0
    assert np.isclose(returns[1], expected_return)
    assert missing == 0
    assert rejected == 0
    assert history_missing == 0


def test_replay_missing_price_is_cash_and_counted():
    date = pd.Timestamp("2024-01-02")
    returns, turnover, missing, rejected, history_missing = _replay(
        [date], {date: [("AAA", 0.75)]}, {}, lag=0,
        fee_bps=5.0, borrow_apr=0.05,
    )

    assert returns.tolist() == [0.0]
    assert turnover.tolist() == [0.0]
    assert missing == 1
    assert rejected == 0
    assert history_missing == 0


def test_rule201_proxy_skips_short_after_prior_session_ten_percent_low():
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    selected = {dates[2]: [("AAA", 0.75)]}
    prices = {
        "2024-01-02|AAA": (100.0, 99.0, 100.0),
        "2024-01-03|AAA": (100.0, 89.0, 95.0),
        "2024-01-04|AAA": (95.0, 94.0, 90.0),
    }

    returns, turnover, missing, rejected, history_missing = _replay(
        dates, selected, prices, lag=0, fee_bps=5.0, borrow_apr=0.05,
        skip_rule201_trigger=True,
    )

    assert returns.tolist() == [0.0, 0.0, 0.0]
    assert turnover.tolist() == [0.0, 0.0, 0.0]
    assert missing == 0
    assert rejected == 1
    assert history_missing == 0


def test_rule201_history_is_loaded_before_first_test_session():
    dates = [pd.Timestamp("2024-01-04")]
    selected = {dates[0]: [("AAA", 0.75)]}
    market_dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    keys = _required_price_keys(
        dates, selected, [0], include_rule201_history=True,
        market_dates=market_dates,
    )
    assert keys == {
        "2024-01-02|AAA", "2024-01-03|AAA", "2024-01-04|AAA",
    }
    prices = {
        "2024-01-02|AAA": (100.0, 99.0, 100.0),
        "2024-01-03|AAA": (100.0, 89.0, 95.0),
        "2024-01-04|AAA": (95.0, 94.0, 90.0),
    }
    returns, _, missing, rejected, history_missing = _replay(
        dates, selected, prices, lag=0, fee_bps=5.0, borrow_apr=0.05,
        skip_rule201_trigger=True, market_dates=market_dates,
    )
    assert returns.tolist() == [0.0]
    assert missing == 0
    assert rejected == 1
    assert history_missing == 0


def test_metrics_are_deterministic_and_report_block_interval():
    values = np.array([0.01, -0.004, 0.006, -0.002, 0.008, 0.003, -0.001] * 10)

    first = _metrics(values, seed=17, replicates=200)
    second = _metrics(values, seed=17, replicates=200)

    assert first == second
    assert first["sessions"] == len(values)
    assert len(first["bootstrap_5session_sharpe_95pct"]) == 2
    assert first["bootstrap_5session_sharpe_95pct"][0] <= first["bootstrap_5session_sharpe_95pct"][1]
    assert first["rolling_63session_sharpe"]["windows"] == len(values) - 62
