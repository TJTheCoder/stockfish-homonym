import unittest

import gymnasium as gym
import numpy as np
import pandas as pd

from stockfish_homonym.data import MAGNIFICENT_7
from stockfish_homonym.env.baseline_7d import BaselineSevenActionEnv as DailyStockEnv, project_portfolio_weights


class PortfolioWeightsTest(unittest.TestCase):
    def test_projection_preserves_allocations_below_budget(self):
        proposed = np.asarray([0.1, 0.2, 0.0, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
        actual = project_portfolio_weights(proposed)
        np.testing.assert_allclose(actual, proposed)
        self.assertAlmostEqual(float(actual.sum()), 0.35)
        self.assertLessEqual(float(actual.sum()), 1.0)

    def test_projection_scales_allocations_over_budget(self):
        proposed = np.asarray([0.8, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        actual = project_portfolio_weights(proposed)
        np.testing.assert_allclose(actual[:3], [0.5, 0.375, 0.125], rtol=1e-6)
        self.assertAlmostEqual(float(actual.sum()), 1.0)
        self.assertLessEqual(float(actual.sum()), 1.0)

    def test_projection_clips_to_box_bounds(self):
        proposed = np.asarray([-0.1, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        actual = project_portfolio_weights(proposed)
        np.testing.assert_allclose(actual, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_wrong_action_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            project_portfolio_weights(np.zeros(5, dtype=np.float32))


class DailyStockEnvTest(unittest.TestCase):
    def make_prices(self):
        rows = 500
        dates = pd.bdate_range("2019-01-01", periods=rows)
        data = {}
        for i, ticker in enumerate(MAGNIFICENT_7):
            data[ticker] = 50.0 + i + np.arange(rows) * (0.02 + i * 0.001)
        data["SPY"] = 200.0 + np.arange(rows) * 0.05
        return pd.DataFrame(data, index=dates)

    def test_seven_stock_box_action_and_residual_cash(self):
        env = DailyStockEnv(
            self.make_prices(), symbols=MAGNIFICENT_7,
            start_index=200, stop_index=450, episode_steps=10,
        )
        self.assertIsInstance(env.action_space, gym.spaces.Box)
        self.assertEqual(env.action_space.shape, (7,))
        self.assertTrue(np.all(env.action_space.low == 0.0))
        self.assertTrue(np.all(env.action_space.high == 1.0))

        observation, _ = env.reset(seed=4, options={"start_index": 210})
        self.assertEqual(observation.shape, env.observation_space.shape)
        _, _, _, _, info = env.step(np.asarray([0.1, 0.2, 0, 0, 0, 0, 0], dtype=np.float32))
        self.assertAlmostEqual(sum(info[f"target_weight_{ticker}"] for ticker in MAGNIFICENT_7), 0.3)
        self.assertLessEqual(sum(info[f"weight_{ticker}"] for ticker in MAGNIFICENT_7), 1.0)
        self.assertGreaterEqual(info["cash_weight"], 0.69)

        _, _, _, _, capped = env.step(np.asarray([0.8, 0.6, 0.2, 0, 0, 0, 0], dtype=np.float32))
        self.assertAlmostEqual(sum(capped[f"target_weight_{ticker}"] for ticker in MAGNIFICENT_7), 1.0)
        self.assertLessEqual(sum(capped[f"weight_{ticker}"] for ticker in MAGNIFICENT_7), 1.0)
        self.assertGreaterEqual(capped["cash_weight"], -1e-6)
        env.close()


if __name__ == "__main__":
    unittest.main()
