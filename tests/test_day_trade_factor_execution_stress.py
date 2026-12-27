from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stockfish_homonym.train.day_trade_factor_execution_stress import (
    _maximum_eligible_price,
    _future_split_factors,
    _split_aware_eligibility_inputs,
    _participation_summary,
    _returns_for_fills,
)


class DailyFactorExecutionStressTests(unittest.TestCase):
    def test_uncapped_price_screen_accepts_legacy_missing_or_null_limit(self):
        self.assertTrue(np.isinf(_maximum_eligible_price({})))
        self.assertTrue(np.isinf(_maximum_eligible_price({"max_price": None})))
        self.assertEqual(_maximum_eligible_price({"max_price": 10_000}), 10_000.0)

    def test_delay_uses_older_signal_ranking(self):
        opens = np.full((4, 4), 10.0)
        closes = np.full((4, 4), 10.0)
        # At fill day 2, the lag-zero ranking longs symbol 3 and shorts 0.
        closes[2] = [11.0, 10.0, 10.0, 9.0]
        # The older ranking on day 0 is reversed and earns a positive return.
        ranked = [np.array([3, 2, 1, 0]), np.array([0, 1, 2, 3]),
                  np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
        args = dict(
            fill_indices=np.array([2]), ranked_candidates=ranked,
            opens=opens, closes=closes, spy_close=np.full(4, 10.0),
            gate_window=0, top_k=1, gross_exposure=0.75,
            fee_bps_per_side=0.0, borrow_apr=0.0,
        )
        now = _returns_for_fills(**args, lag_sessions=0)[0]
        stale = _returns_for_fills(**args, lag_sessions=1)[0]
        self.assertLess(now, 0.0)
        self.assertGreater(stale, 0.0)

    def test_flat_round_trip_charges_entry_and_exit_costs(self):
        opens = np.full((2, 2), 10.0)
        closes = np.full((2, 2), 10.0)
        returns = _returns_for_fills(
            fill_indices=np.array([1]), ranked_candidates=[np.array([0, 1])]*2,
            opens=opens, closes=closes, spy_close=np.full(2, 10.0),
            gate_window=0, top_k=1, gross_exposure=0.75,
            fee_bps_per_side=5.0, borrow_apr=0.0, lag_sessions=0,
        )
        self.assertAlmostEqual(float(returns[0]), -0.00075, places=10)

    def test_borrow_fee_applies_to_short_leg(self):
        opens = np.full((2, 2), 10.0)
        closes = np.full((2, 2), 10.0)
        returns = _returns_for_fills(
            fill_indices=np.array([1]), ranked_candidates=[np.array([0, 1])]*2,
            opens=opens, closes=closes, spy_close=np.full(2, 10.0),
            gate_window=0, top_k=1, gross_exposure=0.75,
            fee_bps_per_side=0.0, borrow_apr=0.252, lag_sessions=0,
        )
        self.assertAlmostEqual(float(returns[0]), -0.000375, places=10)

    def test_short_only_uses_full_exposure_and_short_returns(self):
        opens = np.full((2, 2), 10.0)
        closes = np.array([[10.0, 10.0], [9.0, 11.0]])
        returns = _returns_for_fills(
            fill_indices=np.array([1]), ranked_candidates=[np.array([0, 1])]*2,
            opens=opens, closes=closes, spy_close=np.full(2, 10.0),
            gate_window=0, top_k=1, gross_exposure=0.75,
            fee_bps_per_side=5.0, borrow_apr=0.0, lag_sessions=0,
            portfolio_side="short_only",
        )
        self.assertAlmostEqual(float(returns[0]), 0.0742875, places=10)

    def test_long_only_uses_full_exposure_and_long_returns(self):
        opens = np.full((2, 2), 10.0)
        closes = np.array([[10.0, 10.0], [9.0, 11.0]])
        returns = _returns_for_fills(
            fill_indices=np.array([1]), ranked_candidates=[np.array([0, 1])]*2,
            opens=opens, closes=closes, spy_close=np.full(2, 10.0),
            gate_window=0, top_k=1, gross_exposure=0.75,
            fee_bps_per_side=5.0, borrow_apr=0.0, lag_sessions=0,
            portfolio_side="long_only",
        )
        self.assertAlmostEqual(float(returns[0]), 0.0742125, places=10)

    def test_participation_uses_position_notional_over_trailing_dollar_adv(self):
        fold = {"selected_validation_rule": {
            "spy_sma_sessions": 0, "gross_exposure": 0.75, "top_k_each_side": 1,
        }}
        summary = _participation_summary(
            baseline_folds=[fold], fill_arrays=[np.array([1])],
            ranked_by_fold=[[np.array([0, 1]), np.array([0, 1])]],
            opens=np.full((2, 2), 10.0), closes=np.full((2, 2), 10.0),
            spy_close=np.full(2, 10.0), adv=np.full((2, 2), 1_000.0),
            returns_by_fold=[np.array([0.0])], lag_sessions=0,
            capital_levels=(100_000.0,),
        )
        row = summary["100000"]
        self.assertEqual(row["orders"], 2)
        self.assertAlmostEqual(row["max_pct_of_trailing_20session_dollar_adv"], 3_750.0)

    def test_split_factors_apply_only_before_each_action_date(self):
        timestamps = pd.DatetimeIndex([
            "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05",
        ])
        actions = pd.DataFrame({
            "symbol": ["AAA", "BBB"],
            "date": ["2025-01-04", "2025-01-05"],
            "split_ratio": [0.1, 2.0],
        })
        factors = _future_split_factors(timestamps, ["AAA", "BBB"], actions)
        np.testing.assert_allclose(factors[:, 0], [0.1, 0.1, 1.0, 1.0])
        np.testing.assert_allclose(factors[:, 1], [2.0, 2.0, 2.0, 1.0])

    def test_split_price_proxy_does_not_rescale_split_adjusted_dollar_volume(self):
        # Both prices and share volumes are split-adjusted in the Yahoo bars.
        # A 10-for-1 forward split maps adjusted ($10, 10k shares) to as-traded
        # ($100, 1k shares); a 1-for-10 reverse split maps ($10, 1k shares) to
        # as-traded ($1, 10k shares). Dollar turnover is invariant in both.
        closes = np.array([[10.0, 10.0]])
        volumes = np.array([[10_000.0, 1_000.0]])
        factors = np.array([[10.0, 0.1]])

        eligibility_prices, dollar_volume = _split_aware_eligibility_inputs(
            closes, volumes, factors,
        )

        np.testing.assert_allclose(eligibility_prices, [[100.0, 1.0]])
        np.testing.assert_allclose(dollar_volume, [[100_000.0, 10_000.0]])

    def test_split_aware_inputs_reject_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            _split_aware_eligibility_inputs(
                np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 1)),
            )

    def test_short_only_participation_counts_one_leg_at_full_exposure(self):
        fold = {"selected_validation_rule": {
            "portfolio_side": "short_only", "spy_sma_sessions": 0,
            "gross_exposure": 0.75, "top_k_each_side": 1,
        }}
        summary = _participation_summary(
            baseline_folds=[fold], fill_arrays=[np.array([1])],
            ranked_by_fold=[[np.array([0, 1]), np.array([0, 1])]],
            opens=np.full((2, 2), 10.0), closes=np.full((2, 2), 10.0),
            spy_close=np.full(2, 10.0), adv=np.full((2, 2), 1_000.0),
            returns_by_fold=[np.array([0.0])], lag_sessions=0,
            capital_levels=(100_000.0,),
        )
        row = summary["100000"]
        self.assertEqual(row["orders"], 1)
        self.assertAlmostEqual(row["max_pct_of_trailing_20session_dollar_adv"], 7_500.0)


if __name__ == "__main__":
    unittest.main()
