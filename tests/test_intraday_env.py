import numpy as np
import pandas as pd

from stockfish_homonym.env.intraday_env import (
    IntradayPortfolioEnv,
    make_static_membership,
)


def _intraday_market(*, episode_steps=100):
    sessions = pd.bdate_range("2021-01-04", periods=45)
    timestamps = pd.DatetimeIndex([
        day + pd.Timedelta(hours=9, minutes=minute)
        for day in sessions
        for minute in (30, 45, 60)
    ])
    trend = np.linspace(100.0, 120.0, len(timestamps))
    close = pd.DataFrame({"A": trend, "SPY": trend * 3.0}, index=timestamps)
    volume = np.tile(
        1_000_000.0 + np.arange(len(timestamps), dtype=np.float64) * 100.0,
        (close.shape[1], 1),
    ).T
    bars = {
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": pd.DataFrame(volume, index=timestamps, columns=close.columns),
    }
    env = IntradayPortfolioEnv(
        close,
        bars,
        make_static_membership(["A"], timestamps[0]),
        train_end=80,
        capacity=2,
        start_index=0,
        stop_index=len(timestamps) - 1,
        episode_steps=episode_steps,
        fee_bps=0.0,
        seed=1,
    )
    env.reset(seed=1, options={"start_index": 0})
    # These tests isolate the execution mask from feature warm-up eligibility.
    env._eligible[:] = True
    return env


def test_intraday_mask_blocks_the_last_bar_and_keeps_other_bars_eligible():
    env = _intraday_market()
    env._index = 0
    assert env._obs()["trade_eligible_mask"].tolist() == [1, 0]

    env._index = 1  # next fill is the session's final bar
    assert env._obs()["trade_eligible_mask"].tolist() == [0, 0]
    env.close()


def test_intraday_mask_blocks_actions_on_the_final_episode_transition():
    env = _intraday_market(episode_steps=2)
    obs = env._obs()
    assert obs["trade_eligible_mask"].tolist() == [1, 0]

    obs, _, terminated, _, first_info = env.step(np.asarray([0.0, 1.0, 0.0], dtype=np.float32))
    assert not terminated
    assert not first_info["forced_flatten"]
    assert obs["trade_eligible_mask"].tolist() == [0, 0]

    _, _, terminated, _, final_info = env.step(np.asarray([0.0, 1.0, 0.0], dtype=np.float32))
    assert terminated
    assert final_info["forced_flatten"]
    assert final_info["target_exposure"] == 0.0
    env.close()
