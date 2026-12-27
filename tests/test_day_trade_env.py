import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.hierarchy import ManagerCycleEnv


def _market(side, borrow_apr=0.0, min_dollar_adv=0.0, short_squeeze=False,
            rule201_trigger_drop_pct=None):
    dates = pd.bdate_range("2021-01-04", periods=200)
    close = pd.DataFrame({
        "A": np.full(200, 100.0),
        "B": np.full(200, 100.0),
        "SPY": np.linspace(300.0, 400.0, 200),
    }, index=dates)
    opens = close.copy()
    lows = close.copy()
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
        lows=lows,
        start_index=140, stop_index=145, episode_steps=2,
        fee_bps=0.0, side=side, borrow_apr=borrow_apr,
        rule201_trigger_drop_pct=rule201_trigger_drop_pct,
        min_dollar_adv=min_dollar_adv, seed=3,
    )
    env.reset(seed=3, options={"start_index": 140})
    return env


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


def test_short_side_rejects_long_only_intraday_stop_logic():
    dates = pd.bdate_range("2021-01-04", periods=200)
    close = pd.DataFrame({"A": np.full(200, 100.0), "SPY": np.linspace(300.0, 400.0, 200)},
                         index=dates)
    membership = pd.DataFrame({
        "security_id": ["A"], "ticker": ["A"], "company_name": ["A"],
        "snapshot_date": [dates[0] - pd.Timedelta(days=1)],
        "known_from": [dates[0] - pd.Timedelta(days=1)],
    })
    with pytest.raises(ValueError, match="short-side intraday stops require high-price data"):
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
