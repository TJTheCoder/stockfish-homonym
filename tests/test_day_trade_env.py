import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.hierarchy import ManagerCycleEnv


def _market(side, borrow_apr=0.0, min_dollar_adv=0.0, short_squeeze=False,
            rule201_trigger_drop_pct=None, downside_risk_aversion=0.0,
            intraday_stop_loss=0.0, stop_slippage_bps=10.0,
            highs=None, lows=None, excluded_symbols=None,
            rule201_open_gap_drop_pct=None, eligibility_closes=None,
            min_price=0.0, short_benchmark_trend_sma=0,
            benchmark_values=None):
    dates = pd.bdate_range("2021-01-04", periods=200)
    benchmark_values = (
        np.linspace(300.0, 400.0, 200)
        if benchmark_values is None else np.asarray(benchmark_values, dtype=float)
    )
    close = pd.DataFrame({
        "A": np.full(200, 100.0),
        "B": np.full(200, 100.0),
        "SPY": benchmark_values,
    }, index=dates)
    opens = close.copy()
    lows = close.copy() if lows is None else lows
    highs = close.copy() if highs is None else highs
    volumes = pd.DataFrame({"A": np.full(200, 1_000_000.0),
                            "B": np.full(200, 1_000_000.0)}, index=dates)
    close.loc[dates[141], "A"] = 20_100.0 if short_squeeze else 90.0
    membership = pd.DataFrame({
        "security_id": ["A", "B"],
        "ticker": ["A", "B"],
        "company_name": ["A", "B"],
        "snapshot_date": [dates[0] - pd.Timedelta(days=1)] * 2,
        "known_from": [dates[0] - pd.Timedelta(days=1)] * 2,
    })
    env = DayTradePortfolioEnv(
        opens, close, membership, train_end=140, capacity=2, volumes=volumes,
        highs=highs,
        lows=lows,
        eligibility_closes=eligibility_closes,
        start_index=140, stop_index=145, episode_steps=2,
        fee_bps=0.0, side=side, borrow_apr=borrow_apr,
        downside_risk_aversion=downside_risk_aversion,
        short_benchmark_trend_sma=short_benchmark_trend_sma,
        intraday_stop_loss=intraday_stop_loss,
        stop_slippage_bps=stop_slippage_bps,
        rule201_trigger_drop_pct=rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=rule201_open_gap_drop_pct,
        excluded_symbols=excluded_symbols,
        min_price=min_price,
        min_dollar_adv=min_dollar_adv, seed=3,
    )
    env.reset(seed=3, options={"start_index": 140})
    return env


def test_short_benchmark_trend_gate_blocks_positions_above_causal_sma():
    env = _market("short", short_benchmark_trend_sma=50)

    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"], [0, 0])
    assert env.day_trade_feature_stats["short_benchmark_trend_sma"] == 50
    env.close()


def test_short_benchmark_trend_gate_allows_positions_below_sma():
    benchmark = np.linspace(400.0, 300.0, 200)
    env = _market("short", short_benchmark_trend_sma=50,
                  benchmark_values=benchmark)

    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"], [1, 1])
    env.close()


def test_short_benchmark_trend_gate_uses_only_available_close_history():
    benchmark = np.linspace(400.0, 300.0, 200)
    future_changed = benchmark.copy()
    future_changed[141:] = np.linspace(600.0, 800.0, len(future_changed) - 141)
    env = _market("short", short_benchmark_trend_sma=50,
                  benchmark_values=benchmark)
    future_env = _market("short", short_benchmark_trend_sma=50,
                         benchmark_values=future_changed)

    obs, _ = env.reset(seed=3, options={"start_index": 140})
    future_obs, _ = future_env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"],
                                  future_obs["trade_eligible_mask"])
    env.close()
    future_env.close()


def test_daily_trailing_range_feature_is_causal_and_available_to_the_manager():
    highs = pd.DataFrame({"A": np.full(200, 101.0), "B": np.full(200, 104.0),
                          "SPY": np.linspace(300.0, 400.0, 200)},
                         index=pd.bdate_range("2021-01-04", periods=200))
    lows = pd.DataFrame({"A": np.full(200, 99.0), "B": np.full(200, 96.0),
                         "SPY": np.linspace(300.0, 400.0, 200)}, index=highs.index)
    env = _market("short", highs=highs, lows=lows)
    obs, _ = env.reset(seed=3, options={"start_index": 140})
    future_highs = highs.copy()
    future_highs.loc[future_highs.index[141], "A"] = 10_000.0
    future_env = _market("short", highs=future_highs, lows=lows)
    future_obs, _ = future_env.reset(seed=3, options={"start_index": 140})

    assert obs["stock_features"][0, 10] < obs["stock_features"][1, 10]
    assert obs["stock_features"][1, 10] > 0.0
    np.testing.assert_allclose(obs["stock_features"][:, 10], future_obs["stock_features"][:, 10])
    env.close()
    future_env.close()


def test_day_trade_static_symbol_exclusion_blocks_a_name_without_removing_its_slot():
    env = _market("short", excluded_symbols={"A"})
    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["active_mask"], [1, 1])
    np.testing.assert_array_equal(obs["trade_eligible_mask"], [0, 1])
    env.close()


def test_day_trade_short_side_reverses_open_to_close_pnl_and_charges_borrow():
    env = _market("short", borrow_apr=0.252)
    _, reward, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))
    assert info["side"] == "short"
    assert info["target_exposure"] == pytest.approx(0.5)
    assert info["daily_return"] == pytest.approx(0.0495)
    assert info["borrow_cost"] == pytest.approx(0.0005)
    assert reward == pytest.approx(np.log1p(0.0495) * 100.0)
    assert '"A": -0.5' in info["target_weights_json"]
    env.close()


def test_day_trade_long_side_keeps_existing_open_to_close_pnl():
    env = _market("long")
    _, _, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))
    assert info["side"] == "long"
    assert info["daily_return"] == pytest.approx(-0.05)
    assert info["borrow_cost"] == 0.0
    env.close()


def test_day_trade_downside_reward_penalty_does_not_change_realized_pnl():
    baseline = _market("long")
    risk_aware = _market("long", downside_risk_aversion=10.0)
    action = np.array([0.5, 1.0, 0.0], dtype=np.float32)
    _, base_reward, _, _, base_info = baseline.step(action)
    _, risk_reward, _, _, risk_info = risk_aware.step(action)
    assert base_info["daily_return"] == risk_info["daily_return"] == pytest.approx(-0.05)
    assert base_reward == pytest.approx(np.log1p(-0.05) * 100.0)
    assert risk_reward == pytest.approx((np.log1p(-0.05) - 10.0 * 0.05**2) * 100.0)
    assert risk_info["reward_downside_penalty"] == pytest.approx(2.5)
    baseline.close()
    risk_aware.close()


def test_day_trade_downside_reward_penalty_does_not_change_positive_pnl():
    env = _market("short", downside_risk_aversion=10.0)
    _, reward, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))
    assert info["daily_return"] == pytest.approx(0.05)
    assert reward == pytest.approx(np.log1p(0.05) * 100.0)
    assert info["reward_downside_penalty"] == 0.0
    env.close()


def test_short_side_intraday_stop_caps_loss_using_high_and_adverse_slippage():
    dates = pd.bdate_range("2021-01-04", periods=200)
    highs = pd.DataFrame({"A": np.full(200, 100.0), "B": np.full(200, 100.0),
                          "SPY": np.linspace(300.0, 400.0, 200)}, index=dates)
    highs.loc[dates[141], "A"] = 120.0
    env = _market("short", highs=highs, intraday_stop_loss=0.1,
                  stop_slippage_bps=100.0)

    _, _, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))

    assert info["stop_triggered_security_ids_json"] == '["A"]'
    assert info["daily_return"] == pytest.approx(-0.0555)
    assert info["intraday_stop_loss"] == pytest.approx(0.1)
    assert info["stop_slippage_bps"] == pytest.approx(100.0)
    env.close()


def test_short_side_intraday_stop_requires_high_price_data():
    dates = pd.bdate_range("2021-01-04", periods=200)
    close = pd.DataFrame({"A": np.full(200, 100.0), "SPY": np.linspace(300.0, 400.0, 200)},
                         index=dates)
    membership = pd.DataFrame({
        "security_id": ["A"], "ticker": ["A"], "company_name": ["A"],
        "snapshot_date": [dates[0] - pd.Timedelta(days=1)],
        "known_from": [dates[0] - pd.Timedelta(days=1)],
    })
    with pytest.raises(ValueError, match="Daily high prices are required"):
        DayTradePortfolioEnv(
            close, close, membership, train_end=140, capacity=1,
            start_index=140, stop_index=145, episode_steps=2,
            side="short", intraday_stop_loss=0.1,
        )


def test_day_trade_liquidity_screen_blocks_names_below_trailing_adv():
    env = _market("short", min_dollar_adv=101_000_000.0)
    obs, _ = env.reset(seed=3, options={"start_index": 140})
    np.testing.assert_array_equal(obs["trade_eligible_mask"], np.zeros(2, dtype=np.int8))
    env.close()


def test_day_trade_price_screen_uses_point_in_time_split_adjusted_prices():
    dates = pd.bdate_range("2021-01-04", periods=200)
    eligibility_closes = pd.DataFrame({
        "A": np.full(200, 10.0),
        "B": np.full(200, 100.0),
        "SPY": np.linspace(300.0, 400.0, 200),
    }, index=dates)
    env = _market("long", eligibility_closes=eligibility_closes, min_price=50.0)
    obs, _ = env.reset(seed=3, options={"start_index": 140})

    # The adjusted close remains the market-price/PnL series, while only A's
    # as-traded eligibility price is below the threshold.
    np.testing.assert_array_equal(obs["trade_eligible_mask"], [0, 1])
    assert env.prices.loc[dates[140], "A"] == pytest.approx(100.0)
    env.close()


def test_rule201_ohlc_proxy_blocks_short_on_session_after_trigger():
    env = _market("short", rule201_trigger_drop_pct=10.0)
    env._source_lows.loc[env.dates[140], "A"] = 90.0
    env._source_lows.loc[env.dates[140], "B"] = 91.0
    env.prices.loc[env.dates[139], ["A", "B"]] = [100.0, 100.0]
    env._build_features(train_end=140)
    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"], [0, 1])
    _, _, _, _, info = env.step(np.array([0.5, 1.0, 1.0], dtype=np.float32))
    assert info["rule201_trigger_drop_pct"] == pytest.approx(10.0)
    assert info["rule201_blocked_security_ids_json"] == '["A"]'
    assert '"A"' not in info["target_weights_json"]
    assert '"B"' in info["target_weights_json"]
    env.close()


def test_rule201_ohlc_proxy_does_not_block_long_positions():
    env = _market("long", rule201_trigger_drop_pct=10.0)
    env._source_lows.loc[env.dates[140], "A"] = 90.0
    env._build_features(train_end=140)
    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"], [1, 1])
    _, _, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))
    assert info["rule201_blocked_security_ids_json"] == "[]"
    assert '"A"' in info["target_weights_json"]
    env.close()


def test_rule201_ohlc_proxy_fails_closed_when_trigger_data_is_missing():
    env = _market("short", rule201_trigger_drop_pct=10.0)
    env._source_lows.loc[env.dates[140], "A"] = np.nan
    env._build_features(train_end=140)
    obs, _ = env.reset(seed=3, options={"start_index": 140})

    np.testing.assert_array_equal(obs["trade_eligible_mask"], [0, 1])
    _, _, _, _, info = env.step(np.array([0.5, 1.0, 1.0], dtype=np.float32))
    assert info["rule201_blocked_security_ids_json"] == "[]"
    assert info["rule201_unknown_security_ids_json"] == '["A"]'
    assert '"A"' not in info["target_weights_json"]
    env.close()


def test_rule201_open_gap_proxy_skips_short_fill_when_open_gaps_down_ten_percent():
    env = _market("short", rule201_open_gap_drop_pct=10.0)
    env._open_prices = env._open_prices.copy()
    env._open_prices[141, env.security_ids.index("A")] = 89.0
    _, _, _, _, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))

    assert info["rule201_open_gap_drop_pct"] == pytest.approx(10.0)
    assert info["rule201_open_gap_blocked_security_ids_json"] == '["A"]'
    assert info["target_weights_json"] == "{}"
    assert info["daily_return"] == pytest.approx(0.0)
    env.close()


def test_short_squeeze_bankruptcy_terminates_episode_and_is_reported():
    env = _market("short", short_squeeze=True)
    _, _, terminated, truncated, info = env.step(np.array([0.5, 1.0, 0.0], dtype=np.float32))
    assert bool(terminated) is True
    assert bool(truncated) is False
    assert info["ruined"] is True
    assert info["daily_return"] == pytest.approx(-1.0)
    metrics = performance_metrics(pd.DataFrame([{
        "daily_return": info["daily_return"],
        "equity": info["equity"],
        "turnover": info["turnover"],
        "drawdown": info["drawdown"],
    }]))
    assert metrics["ruined"] is True
    assert metrics["ruin_observation"] == 1
    env.close()


def test_manager_cycle_stops_after_short_squeeze_bankruptcy():
    market = _market("short", short_squeeze=True)
    env = ManagerCycleEnv(market, cycle_days=5, exposure=0.75)
    env.reset(seed=3, options={"start_index": 140})

    _, _, terminated, truncated, info = env.step(np.array([1, 0], dtype=np.int8))

    assert bool(terminated) is True
    assert bool(truncated) is False
    assert info["daily_steps"] == 1
    assert info["daily_infos"][0]["ruined"] is True
    env.close()
