from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.train.day_trade_meta_selector import (
    _load_required_prices,
    _position_weights,
    load_candidate_panels,
    replay_candidate_positions,
    select_meta_policy,
)


class DayTradeMetaSelectorTests(unittest.TestCase):
    def test_position_symbols_normalize_and_collisions_fail_closed(self):
        self.assertEqual(_position_weights('{"brk.b": 0.5}'), {"BRK-B": 0.5})
        with self.assertRaisesRegex(ValueError, "duplicate normalized symbols"):
            _position_weights('{"BRK.B": 0.25, "BRK-B": 0.25}')

    def test_raw_position_price_loader_quarantines_impossible_ohlc(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bars = Path(temp_dir) / "bars.csv"
            pd.DataFrame([
                {"timestamp": "2025-01-02", "symbol": "AAA", "open": 10.0,
                 "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0},
                {"timestamp": "2025-01-03", "symbol": "AAA", "open": 10.0,
                 "high": 9.0, "low": 8.0, "close": 8.5, "volume": 100.0},
            ]).to_csv(bars, index=False)

            prices = _load_required_prices(
                bars, {"2025-01-02|AAA", "2025-01-03|AAA"},
            )

        self.assertEqual(prices, {"2025-01-02|AAA": (10.0, 10.5)})

    def test_raw_position_price_loader_rejects_duplicate_selected_bars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bars = Path(temp_dir) / "bars.csv"
            row = {"timestamp": "2025-01-02", "symbol": "AAA", "open": 10.0,
                   "high": 11.0, "low": 9.0, "close": 10.5}
            pd.DataFrame([row, row]).to_csv(bars, index=False)

            with self.assertRaisesRegex(ValueError, "duplicate selected symbol/date"):
                _load_required_prices(bars, {"2025-01-02|AAA"})

    def test_selection_uses_only_returns_before_current_session(self):
        dates = pd.date_range("2025-01-01", periods=6, freq="D")
        returns = pd.DataFrame({
            "steady": [0.009, 0.011, 0.010, 0.010, 0.01, -0.99],
            "noisy": [-0.1, 0.1, -0.1, 0.1, -0.1, 0.99],
        }, index=dates)
        turnovers = pd.DataFrame(1.0, index=dates, columns=returns.columns)
        selected = select_meta_policy(returns, turnovers, {}, window=4, threshold=-100.0)
        self.assertEqual(selected.iloc[4].selected_candidate, "steady")

        changed_future = returns.copy()
        changed_future.loc[dates[4], "steady"] = -0.75
        replay = select_meta_policy(changed_future, turnovers, {}, window=4, threshold=-100.0)
        self.assertEqual(replay.iloc[4].selected_candidate, selected.iloc[4].selected_candidate)

    def test_threshold_can_select_cash_without_changing_return_panel(self):
        dates = pd.date_range("2025-01-01", periods=4, freq="D")
        returns = pd.DataFrame({"a": [0.01, 0.02, 0.01, 0.02],
                                "b": [-0.01, -0.02, -0.01, -0.02]}, index=dates)
        turnovers = pd.DataFrame(1.0, index=dates, columns=returns.columns)
        selected = select_meta_policy(returns, turnovers, {}, window=2, threshold=100.0)
        self.assertEqual(set(selected.selected_candidate), {"CASH"})
        np.testing.assert_allclose(selected.daily_return.to_numpy(), 0.0)

    def test_empty_history_stays_in_cash(self):
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        returns = pd.DataFrame({"a": [0.2, -0.1, 0.1], "b": [-0.1, 0.2, 0.1]}, index=dates)
        turnovers = pd.DataFrame(1.0, index=dates, columns=returns.columns)
        selected = select_meta_policy(returns, turnovers, {}, window=3, threshold=-1.0)
        self.assertEqual(set(selected.selected_candidate), {"CASH"})

    def test_higher_fee_reprices_candidate_returns_from_turnover(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            candidate_cfg = {}
            for name, value in (("a", 0.01), ("b", 0.02)):
                candidate_cfg[name] = {}
                for part in ("train", "validation"):
                    path = root / f"{name}_{part}.csv"
                    pd.DataFrame({
                        "session": ["2025-01-02" if part == "train" else "2025-01-03"],
                        "daily_return": [value],
                        "turnover": [2.0], "transaction_cost": [0.0002],
                    }).to_csv(path, index=False)
                    candidate_cfg[name][part] = str(path)
            config_path = root / "candidates.json"
            config_path.write_text(json.dumps({
                "base_fee_bps_per_side": 1.0, "candidates": candidate_cfg,
            }))
            returns, turnovers, _, base_fee = load_candidate_panels(
                config_path, include_test=False, fee_bps=5.0,
            )
            self.assertAlmostEqual(base_fee, 1.0)
            np.testing.assert_allclose(returns.iloc[0].to_numpy(), [0.0092, 0.0192])
            np.testing.assert_allclose(turnovers.iloc[0].to_numpy(), [2.0, 2.0])

    def test_latency_replay_uses_older_position_on_current_fill_prices(self):
        dates = pd.date_range("2025-01-02", periods=2, freq="D")
        returns = pd.DataFrame({"a": [0.0, 0.0]}, index=dates)
        positions = {"a": pd.Series([
            '{"AAA": 0.75}', '{"BBB": 0.75}',
        ], index=dates)}
        prices = {
            "2025-01-02|AAA": (10.0, 10.0),
            "2025-01-02|BBB": (10.0, 10.0),
            "2025-01-03|AAA": (10.0, 11.0),
            "2025-01-03|BBB": (10.0, 9.0),
        }
        immediate, _, _, missing_now = replay_candidate_positions(
            returns, positions, prices, fee_bps=0.0, lag_sessions=0,
        )
        delayed, _, _, missing_delayed = replay_candidate_positions(
            returns, positions, prices, fee_bps=0.0, lag_sessions=1,
        )
        self.assertAlmostEqual(float(immediate.iloc[1, 0]), -0.075)
        self.assertAlmostEqual(float(delayed.iloc[1, 0]), 0.075)
        self.assertEqual(missing_now, 0)
        self.assertEqual(missing_delayed, 0)

    def test_excluded_symbols_are_removed_from_saved_baskets(self):
        dates = pd.date_range("2025-01-02", periods=2, freq="D")
        returns = pd.DataFrame({"a": [0.0, 0.0]}, index=dates)
        positions = {"a": pd.Series([
            '{"AAA": 0.75, "BBB": 0.75}',
            '{"AAA": 0.75, "BBB": 0.75}',
        ], index=dates)}
        prices = {
            "2025-01-02|AAA": (10.0, 10.0),
            "2025-01-02|BBB": (10.0, 10.0),
            "2025-01-03|AAA": (10.0, 11.0),
            "2025-01-03|BBB": (10.0, 9.0),
        }
        replay, _, shifted, missing = replay_candidate_positions(
            returns, positions, prices, fee_bps=0.0, lag_sessions=0,
            excluded_symbols={"AAA"},
        )
        self.assertAlmostEqual(float(replay.iloc[1, 0]), -0.075)
        self.assertNotIn("AAA", json.loads(shifted["a"].iloc[1]))
        self.assertAlmostEqual(json.loads(shifted["a"].iloc[1])["BBB"], 0.75)
        self.assertEqual(missing, 0)


if __name__ == "__main__":
    unittest.main()
