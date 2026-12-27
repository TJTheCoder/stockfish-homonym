import unittest

import gymnasium as gym
import numpy as np
import pandas as pd

from stockfish_homonym.data import MAGNIFICENT_7
from stockfish_homonym.env.market_env import DailyStockEnv, decode_exposure_preferences
from stockfish_homonym.rl.envs import MarketRLWrapper


class ExposureDecoderTest(unittest.TestCase):
    def assert_valid(self, action):
        exposure, weights, cash = decode_exposure_preferences(action)
        self.assertGreaterEqual(exposure, 0.0)
        self.assertLessEqual(exposure, 1.0)
        self.assertTrue(np.all(weights >= 0.0))
        self.assertLessEqual(float(weights.sum()), 1.0)
        self.assertGreaterEqual(cash, 0.0)
        self.assertAlmostEqual(float(weights.sum()) + cash, 1.0, places=14)
        return exposure, weights, cash

    def test_zero_exposure(self):
        exposure, weights, cash = self.assert_valid(np.r_[0.0, np.ones(7)])
        self.assertEqual(exposure, 0.0)
        np.testing.assert_array_equal(weights, np.zeros(7))
        self.assertEqual(cash, 1.0)

    def test_full_exposure(self):
        exposure, weights, cash = self.assert_valid(np.r_[1.0, np.ones(7)])
        self.assertEqual(exposure, 1.0)
        np.testing.assert_allclose(weights, np.full(7, 1 / 7))
        self.assertAlmostEqual(cash, 0.0, places=14)

    def test_partial_exposure(self):
        exposure, weights, cash = self.assert_valid(np.r_[0.4, [0.25, 0.5, 0.25, 0, 0, 0, 0]])
        self.assertEqual(exposure, 0.4)
        np.testing.assert_allclose(weights[:3], [0.1, 0.2, 0.1])
        self.assertAlmostEqual(cash, 0.6)

    def test_zero_preferences(self):
        exposure, weights, cash = self.assert_valid(np.r_[0.8, np.zeros(7)])
        self.assertEqual(exposure, 0.8)
        np.testing.assert_array_equal(weights, np.zeros(7))
        self.assertEqual(cash, 1.0)

    def test_concentrated_allocation(self):
        _, weights, cash = self.assert_valid(np.r_[0.75, [0, 0, 1, 0, 0, 0, 0]])
        np.testing.assert_allclose(weights, [0, 0, 0.75, 0, 0, 0, 0])
        self.assertAlmostEqual(cash, 0.25)

    def test_randomized_actions(self):
        rng = np.random.default_rng(143)
        actions = rng.uniform(-2.0, 3.0, size=(20_000, 8))
        for action in actions:
            self.assert_valid(action)

    def test_action_shape_and_finiteness(self):
        with self.assertRaises(ValueError):
            decode_exposure_preferences(np.zeros(7))
        invalid = np.ones(8)
        invalid[2] = np.nan
        with self.assertRaises(ValueError):
            decode_exposure_preferences(invalid)


class DailyStockEnvTest(unittest.TestCase):
    def make_prices(self):
        dates = pd.bdate_range("2019-01-01", periods=500)
        data = {ticker: 50.0 + i + np.arange(500) * (0.02 + i * 0.001)
                for i, ticker in enumerate(MAGNIFICENT_7)}
        data["SPY"] = 200.0 + np.arange(500) * 0.05
        return pd.DataFrame(data, index=dates)

    def test_eight_dimensional_box_and_trading_costs(self):
        env = DailyStockEnv(self.make_prices(), symbols=MAGNIFICENT_7,
                            start_index=200, stop_index=450, episode_steps=10)
        self.assertIsInstance(env.action_space, gym.spaces.Box)
        self.assertEqual(env.action_space.shape, (8,))
        self.assertTrue(np.all(env.action_space.low == 0.0))
        self.assertTrue(np.all(env.action_space.high == 1.0))
        obs, _ = env.reset(seed=4, options={"start_index": 210})
        self.assertEqual(obs.shape, env.observation_space.shape)
        _, _, _, _, info = env.step(np.r_[0.35, np.ones(7)].astype(np.float32))
        self.assertAlmostEqual(info["requested_exposure"], 0.35)
        self.assertAlmostEqual(sum(info[f"target_weight_{s}"] for s in MAGNIFICENT_7), 0.35)
        self.assertAlmostEqual(info["target_cash_weight"], 0.65)
        self.assertAlmostEqual(sum(info[f"weight_{s}"] for s in MAGNIFICENT_7) + info["cash_weight"], 1.0)
        self.assertGreater(info["turnover"], 0.0)
        self.assertGreater(info["daily_return"], -0.01)
        env.close()

    def test_rl_continuous_action_wrapper_maps_normalized_actions(self):
        env = MarketRLWrapper(DailyStockEnv(self.make_prices(), symbols=MAGNIFICENT_7,
                                     start_index=200, stop_index=450, episode_steps=10))
        self.assertEqual(env.action_space.shape, (8,))
        np.testing.assert_array_equal(env.action_space.low, np.full(8, -1.0))
        np.testing.assert_array_equal(env.action_space.high, np.full(8, 1.0))
        env.reset(seed=1, options={"start_index": 210})
        _, _, _, _, info = env.step(np.zeros(8, dtype=np.float32))
        self.assertAlmostEqual(info["requested_exposure"], 0.5)
        self.assertAlmostEqual(info["target_exposure"], 0.5)
        env.close()


if __name__ == "__main__":
    unittest.main()
