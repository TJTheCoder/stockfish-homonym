from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stockfish_homonym.train.frozen_portfolio_risk_sizing import (
    _load_warmup,
    evaluate_risk_target,
    intraday_adverse_excursion_summary,
    lagged_volatility_multipliers,
)


class FrozenPortfolioRiskSizingTests(unittest.TestCase):
    def test_initial_window_uses_base_exposure_and_has_no_estimate(self):
        returns = np.array([0.01, -0.01, 0.02, -0.02, 0.01])
        multipliers, estimates = lagged_volatility_multipliers(
            returns, lookback_days=3, target_annual_volatility=0.20,
        )
        np.testing.assert_array_equal(multipliers[:3], np.ones(3))
        self.assertTrue(np.isnan(estimates[:3]).all())

    def test_multiplier_for_session_uses_only_prior_returns(self):
        returns = np.array([0.01, -0.01, 0.20, -0.20])
        changed_current = returns.copy()
        changed_current[2] = -0.50
        first, _ = lagged_volatility_multipliers(
            returns, lookback_days=2, target_annual_volatility=0.10,
        )
        second, _ = lagged_volatility_multipliers(
            changed_current, lookback_days=2, target_annual_volatility=0.10,
        )
        expected_sigma = np.std(returns[:2], ddof=1) * np.sqrt(252.0)
        self.assertAlmostEqual(first[2], 0.10 / expected_sigma, places=12)
        self.assertAlmostEqual(first[2], second[2], places=12)

    def test_warmup_returns_size_first_test_session_without_using_test_future(self):
        warmup = np.array([0.01, -0.01, 0.02])
        returns = np.array([0.20, -0.20, 0.01])
        multipliers, estimates = lagged_volatility_multipliers(
            returns, lookback_days=3, target_annual_volatility=0.10,
            warmup_returns=warmup,
        )
        changed_future = returns.copy()
        changed_future[0] = -0.50
        changed_multipliers, _ = lagged_volatility_multipliers(
            changed_future, lookback_days=3, target_annual_volatility=0.10,
            warmup_returns=warmup,
        )
        expected_sigma = np.std(warmup, ddof=1) * np.sqrt(252.0)
        self.assertAlmostEqual(multipliers[0], 0.10 / expected_sigma, places=12)
        self.assertAlmostEqual(multipliers[0], changed_multipliers[0], places=12)
        self.assertTrue(np.isfinite(estimates[0]))

    def test_warmup_loader_rejects_calendar_gaps(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "warmup.csv"
            pd.DataFrame({
                "timestamp": ["2025-01-02", "2025-01-06"],
                "daily_return": [0.01, -0.01],
            }).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "contiguous run"):
                _load_warmup(
                    path, date_column="timestamp", return_column="daily_return",
                    first_test_date=pd.Timestamp("2025-01-07"),
                    market_dates=["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"],
                )

    def test_exposure_never_exceeds_base_and_metrics_include_both_folds(self):
        returns = np.array([0.02, -0.03, 0.01, 0.04, -0.05, 0.02])
        folds = np.array([1, 1, 1, 2, 2, 2])
        result = evaluate_risk_target(
            returns, lookback_days=3, target_annual_volatility=0.15,
            folds=folds,
        )
        self.assertLessEqual(result["multiplier"]["maximum"], 1.0)
        self.assertEqual(result["risk_targeted"]["sessions"], len(returns))
        self.assertEqual(set(result["folds"]), {"1", "2"})
        self.assertLess(result["risk_targeted"]["annualized_volatility_pct"],
                        result["base"]["annualized_volatility_pct"])

    def test_invalid_lookback_and_target_are_rejected(self):
        values = np.array([0.01, -0.01, 0.02])
        with self.assertRaises(ValueError):
            lagged_volatility_multipliers(
                values, lookback_days=3, target_annual_volatility=0.2,
            )
        with self.assertRaises(ValueError):
            lagged_volatility_multipliers(
                values, lookback_days=2, target_annual_volatility=0.0,
            )

    def test_intraday_adverse_summary_applies_rule201_and_sizing(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            positions = root / "positions.csv"
            bars = root / "bars.csv"
            pd.DataFrame({
                "fill_timestamp": ["2025-01-06"], "symbol": ["AAA"],
                "side": ["short"], "weight": [0.5],
            }).to_csv(positions, index=False)
            pd.DataFrame({
                "timestamp": ["2025-01-02", "2025-01-03", "2025-01-06"],
                "symbol": ["AAA"] * 3,
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 11.0, 12.0],
                "low": [9.5, 9.0, 9.5],
                "close": [10.0, 10.0, 10.0],
            }).to_csv(bars, index=False)
            args = dict(
                positions_path=positions, bars_path=bars,
                session_dates=["2025-01-02", "2025-01-03", "2025-01-06"],
                multipliers=np.array([1.0, 1.0, 0.5]),
            )
            allowed = intraday_adverse_excursion_summary(
                **args, rule201_trigger_drop_pct=None,
            )
            screened = intraday_adverse_excursion_summary(
                **args, rule201_trigger_drop_pct=10.0,
            )
            test_window_only = intraday_adverse_excursion_summary(
                positions_path=positions, bars_path=bars,
                session_dates=["2025-01-06"], multipliers=np.array([0.5]),
                rule201_trigger_drop_pct=10.0,
            )
            self.assertAlmostEqual(allowed["base_size"]["maximum_pct"], 10.0)
            self.assertAlmostEqual(allowed["risk_targeted_size"]["maximum_pct"], 5.0)
            self.assertEqual(screened["rule201_proxy_rejected_positions"], 1)
            self.assertEqual(screened["accepted_positions"], 0)
            self.assertEqual(test_window_only["rule201_proxy_rejected_positions"], 1)

    def test_intraday_adverse_summary_shifts_positions_for_stale_signals(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            positions = root / "positions.csv"
            bars = root / "bars.csv"
            pd.DataFrame({
                "fill_timestamp": ["2025-01-02"], "symbol": ["AAA"],
                "side": ["short"], "weight": [0.5],
            }).to_csv(positions, index=False)
            pd.DataFrame({
                "timestamp": ["2025-01-02", "2025-01-03", "2025-01-06"],
                "symbol": ["AAA"] * 3,
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 11.0, 12.0],
                "low": [9.5, 9.5, 9.5],
                "close": [10.0, 10.0, 10.0],
            }).to_csv(bars, index=False)
            result = intraday_adverse_excursion_summary(
                positions, bars,
                session_dates=["2025-01-02", "2025-01-03", "2025-01-06"],
                multipliers=np.ones(3), rule201_trigger_drop_pct=None,
                position_lag_sessions=1,
            )
            self.assertAlmostEqual(result["base_size"]["maximum_pct"], 5.0)
            self.assertEqual(result["position_lag_sessions"], 1)

    def test_intraday_adverse_summary_rejects_duplicate_selected_bars(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            positions = root / "positions.csv"
            bars = root / "bars.csv"
            pd.DataFrame({
                "fill_timestamp": ["2025-01-02"], "symbol": ["AAA"],
                "side": ["short"], "weight": [0.5],
            }).to_csv(positions, index=False)
            row = {
                "timestamp": "2025-01-02", "symbol": "AAA", "open": 10.0,
                "high": 11.0, "low": 9.0, "close": 10.0,
            }
            pd.DataFrame([row, row]).to_csv(bars, index=False)

            with self.assertRaisesRegex(ValueError, "duplicate selected symbol/date"):
                intraday_adverse_excursion_summary(
                    positions, bars, session_dates=["2025-01-02"],
                    multipliers=np.ones(1), rule201_trigger_drop_pct=None,
                )

    def test_intraday_adverse_summary_rejects_invalid_position_weights(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            positions = root / "positions.csv"
            bars = root / "bars.csv"
            pd.DataFrame({
                "fill_timestamp": ["2025-01-02"], "symbol": ["AAA"],
                "side": ["short"], "weight": [float("nan")],
            }).to_csv(positions, index=False)

            with self.assertRaisesRegex(ValueError, "finite and positive"):
                intraday_adverse_excursion_summary(
                    positions, bars, session_dates=["2025-01-02"],
                    multipliers=np.ones(1), rule201_trigger_drop_pct=None,
                )


if __name__ == "__main__":
    unittest.main()
