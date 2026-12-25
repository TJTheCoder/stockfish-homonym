from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stockfish_homonym.train.intraday_execution_stress import (
    _feature_matrix,
    _scenario_metrics,
    _session_flat_spy_returns,
    _select_names,
    _simulate,
)


class IntradayExecutionStressTests(unittest.TestCase):
    def test_factor_features_do_not_change_when_future_prices_change(self):
        timestamps = pd.date_range("2025-01-02 09:30", periods=200, freq="h")
        symbols = ["AAA", "BBB"]
        base = np.exp(np.cumsum(np.full((200, 2), 0.0002), axis=0)) * np.array([10.0, 20.0])

        def panels(values):
            close = pd.DataFrame(values, index=timestamps, columns=symbols)
            high = close * 1.005
            low = close * 0.995
            volume = pd.DataFrame(10_000.0, index=timestamps, columns=symbols)
            return close, high, low, volume

        original = panels(base)
        changed = base.copy()
        changed[150:] *= np.array([2.0, 0.5])
        altered = panels(changed)
        _, _, scores_a = _feature_matrix(timestamps, *original, train_end=120)
        _, _, scores_b = _feature_matrix(timestamps, *altered, train_end=120)
        for name in scores_a:
            np.testing.assert_allclose(scores_a[name][:150], scores_b[name][:150], equal_nan=True)

    def test_name_selection_is_long_only_and_respects_top_k_exposure(self):
        weights = _select_names(
            np.array([-2.0, 3.0, 1.0, 4.0]), np.array([True, True, False, True]),
            top_k=2, exposure=0.75,
        )
        self.assertEqual(set(weights), {1, 3})
        self.assertTrue(all(value > 0 for value in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 0.75)

    def test_one_bar_latency_uses_older_signal_and_fills_after_decision(self):
        timestamps = pd.DatetimeIndex([
            "2025-01-02 09:30", "2025-01-02 10:30", "2025-01-02 11:30",
            "2025-01-03 09:30", "2025-01-03 10:30", "2025-01-03 11:30",
        ])
        opens = np.ones((6, 1))
        closes = np.ones((6, 1))
        valid = np.ones((6, 1), dtype=bool)
        scores = np.arange(6, dtype=float)[:, None]
        spy = np.ones(6)
        adv = np.full((6, 1), 1_000_000.0)
        _, events, _ = _simulate(
            timestamps, ["AAA"], opens, closes, valid, scores, spy, adv,
            fill_start=1, fill_stop=6, top_k=1, exposure=0.75,
            rebalance_mode="every_bar", spy_sma_bars=0, latency_bars=1,
            all_in_cost_bps_per_side=0.0,
        )
        filled = events.loc[events.selected_symbols == '["AAA"]']
        self.assertGreater(len(filled), 0)
        first = filled.iloc[0]
        self.assertEqual(int(first.fill_index) - int(first.signal_index), 2)
        self.assertLess(pd.Timestamp(first.signal_timestamp), pd.Timestamp(first.fill_timestamp))

    def test_flat_price_entry_and_forced_exit_pay_both_sides(self):
        timestamps = pd.DatetimeIndex([
            "2025-01-02 09:30", "2025-01-02 10:30", "2025-01-02 11:30",
        ])
        opens = np.ones((3, 1))
        closes = np.ones((3, 1))
        valid = np.ones((3, 1), dtype=bool)
        scores = np.ones((3, 1))
        spy = np.ones(3)
        adv = np.full((3, 1), 1_000_000.0)
        daily, events, _ = _simulate(
            timestamps, ["AAA"], opens, closes, valid, scores, spy, adv,
            fill_start=1, fill_stop=3, top_k=1, exposure=0.75,
            rebalance_mode="every_bar", spy_sma_bars=0, latency_bars=0,
            all_in_cost_bps_per_side=5.0,
        )
        self.assertTrue(bool(events.iloc[-1].forced_flatten))
        self.assertGreater(float(events.turnover.sum()), 1.49)
        self.assertLess(float(events.turnover.sum()), 1.5)
        self.assertAlmostEqual(float(events.transaction_cost.sum()) / 100_000.0, 0.00075, delta=1e-6)
        self.assertAlmostEqual(float(daily.daily_return.iloc[0]), -0.00075, delta=2e-6)

    def test_session_open_mode_holds_until_forced_end_of_session_exit(self):
        timestamps = pd.DatetimeIndex([
            "2025-01-02 09:30", "2025-01-02 10:30", "2025-01-02 11:30",
            "2025-01-03 09:30", "2025-01-03 10:30", "2025-01-03 11:30",
        ])
        opens = np.ones((6, 1))
        closes = np.ones((6, 1))
        valid = np.ones((6, 1), dtype=bool)
        scores = np.ones((6, 1))
        spy = np.ones(6)
        adv = np.full((6, 1), 1_000_000.0)
        _, events, _ = _simulate(
            timestamps, ["AAA"], opens, closes, valid, scores, spy, adv,
            fill_start=1, fill_stop=6, top_k=1, exposure=0.75,
            rebalance_mode="session_open", spy_sma_bars=0, latency_bars=0,
            all_in_cost_bps_per_side=5.0,
        )
        held_bar = events.loc[events.fill_index == 4].iloc[0]
        self.assertAlmostEqual(float(held_bar.turnover), 0.0)
        self.assertEqual(held_bar.selected_symbols, '["AAA"]')
        self.assertTrue(bool(events.loc[events.fill_index == 5, "forced_flatten"].iloc[0]))
        traded = events.loc[events.turnover > 0]
        self.assertEqual(traded.fill_index.astype(int).tolist(), [3, 5])

    def test_spy_reference_uses_same_session_flat_entry_and_exit_costs(self):
        timestamps = pd.DatetimeIndex([
            "2025-01-02 09:30", "2025-01-02 10:30", "2025-01-02 11:30",
        ])
        returns = _session_flat_spy_returns(
            timestamps, np.ones(3), fill_start=1, exposure=0.75,
            all_in_cost_bps_per_side=5.0,
        )
        self.assertAlmostEqual(float(returns.iloc[0]), -0.00075, delta=2e-6)

    def test_concentration_diagnostic_drops_only_positive_sessions(self):
        daily = pd.DataFrame({"daily_return": [0.10, -0.01, 0.04, 0.0, 0.02, -0.02], "turnover": 0.0})
        metrics = _scenario_metrics(daily, [])
        concentration = metrics["positive_session_concentration"]
        self.assertEqual(concentration["positive_sessions"], 3)
        self.assertAlmostEqual(concentration["top_5_positive_sessions_sum_pct"], 16.0)
        self.assertAlmostEqual(concentration["total_return_after_dropping_top_5_positive_sessions_pct"], -2.98)


if __name__ == "__main__":
    unittest.main()
