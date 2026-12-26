from __future__ import annotations

import unittest

from stockfish_homonym.train.summarize_amago_action_replays import summarize_audits


def make_audit(*, score_offset: float) -> dict:
    scenario_names = {
        "logged_targets_reconciled": 1.0 + score_offset,
        "split_proxy_mask_rejected_positions_to_cash": 1.6 + score_offset,
        "split_proxy_mask_rescale_survivors_by_side": 1.4 + score_offset,
        "exclude_all_symbols_with_observed_reverse_split": 0.2 + score_offset,
    }
    scenarios = {}
    for name, score in scenario_names.items():
        scenarios[name] = {
            "sessions": 502,
            "annualized_sharpe": score,
            "terminal_return_pct": 10.0,
            "max_drawdown_pct": -20.0,
            "ruined": False,
            "counts": {
                "proposed_positions": 20,
                "rejected_positions": 3,
            },
            "sharpe_block_bootstrap_5session_95pct": [0.1, 2.1],
        }
    return {
        "reconciliation": {
            "max_abs_daily_return_difference": 1e-12,
            "tolerance": 1e-8,
        },
        "scenarios": scenarios,
    }


class SummarizeAmagoActionReplayTests(unittest.TestCase):
    def test_reports_scenario_hit_rates_and_per_seed_values(self):
        result = summarize_audits([(70, make_audit(score_offset=0.0)),
                                   (71, make_audit(score_offset=-0.2))])
        aggregate = result["aggregate_scenarios"]
        self.assertEqual(aggregate["raw"]["sharpe_at_or_above_target_count"], 0)
        self.assertEqual(aggregate["cash_mask"]["sharpe_at_or_above_target_count"], 1)
        self.assertEqual(aggregate["side_rescaled"]["sharpe_at_or_above_target_count"], 0)
        self.assertEqual(result["seeds"][0]["cash_mask_rejected_positions"], 3)
        self.assertEqual(result["seeds"][1]["cash_mask_bootstrap_low"], 0.1)

    def test_rejects_duplicate_seed_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_audits([(70, make_audit(score_offset=0.0)),
                              (70, make_audit(score_offset=-0.2))])

    def test_rejects_unreconciled_seed(self):
        audit = make_audit(score_offset=0.0)
        audit["reconciliation"]["max_abs_daily_return_difference"] = 0.1
        with self.assertRaisesRegex(ValueError, "did not reconcile"):
            summarize_audits([(70, audit)])


if __name__ == "__main__":
    unittest.main()
