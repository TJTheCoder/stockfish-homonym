from __future__ import annotations

import unittest

import numpy as np

from stockfish_homonym.train.amago_action_replay import replay_target_weights


class AmagoActionReplayTests(unittest.TestCase):
    def test_replays_signed_long_short_returns_and_costs(self):
        targets = [{"AAA": 0.5, "BBB": -0.25}]
        returns, counts = replay_target_weights(
            targets,
            np.array([0]),
            np.array([1]),
            ["AAA", "BBB"],
            np.array([[10.0, 10.0], [10.0, 10.0]]),
            np.array([[10.0, 10.0], [11.0, 9.0]]),
            fee_bps_per_side=5.0,
            borrow_apr=0.05,
        )
        expected = 0.075 - 0.0007625 - 0.05 / 252.0 * 0.25
        self.assertAlmostEqual(float(returns[0]), expected, places=12)
        self.assertEqual(counts, {
            "proposed_positions": 2,
            "rejected_positions": 0,
            "executed_positions": 2,
        })

    def test_rejected_positions_stay_cash_without_side_rescaling(self):
        returns, counts = replay_target_weights(
            [{"AAA": 0.5, "BBB": -0.5}],
            np.array([0]),
            np.array([1]),
            ["AAA", "BBB"],
            np.array([[10.0, 10.0], [10.0, 10.0]]),
            np.array([[10.0, 10.0], [11.0, 9.0]]),
            eligibility=np.array([[True, False], [True, True]]),
            fee_bps_per_side=0.0,
            borrow_apr=0.0,
        )
        self.assertAlmostEqual(float(returns[0]), 0.05, places=12)
        self.assertEqual(counts["rejected_positions"], 1)
        self.assertEqual(counts["executed_positions"], 1)

    def test_reallocation_restores_requested_gross_by_side(self):
        returns, counts = replay_target_weights(
            [{"AAA": 0.25, "BBB": 0.25, "CCC": -0.5}],
            np.array([0]),
            np.array([1]),
            ["AAA", "BBB", "CCC"],
            np.full((2, 3), 10.0),
            np.array([[10.0, 10.0, 10.0], [12.0, 9.0, 8.0]]),
            eligibility=np.array([[True, False, True], [True, True, True]]),
            fee_bps_per_side=0.0,
            borrow_apr=0.0,
            reallocate_by_side=True,
        )
        # The surviving long is scaled from 0.25 to 0.50; the short stays 0.50.
        self.assertAlmostEqual(float(returns[0]), 0.5 * 0.2 - 0.5 * -0.2, places=12)
        self.assertEqual(counts["rejected_positions"], 1)
        self.assertEqual(counts["executed_positions"], 2)


if __name__ == "__main__":
    unittest.main()
