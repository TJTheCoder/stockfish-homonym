import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from stockfish_homonym.train.candidate_matrix_evidence import (
    _family,
    _read_candidate,
    analyze_candidate_files,
    cscv_pbo,
)


class CandidateMatrixEvidenceTests(unittest.TestCase):
    def test_rl_family_detection_does_not_depend_on_legacy_run_names(self):
        self.assertEqual(_family("results/rl_seed3/test_daily_policy.csv"),
                         "reinforcement_learning")
        self.assertEqual(_family("results/old_seed3/test_daily_policy.csv"),
                         "reinforcement_learning")

    def test_candidate_loader_rejects_non_chronological_returns(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shuffled_test_daily.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["date", "daily_return"])
                writer.writerows([
                    ("2025-01-02", 0.01),
                    ("2025-01-01", -0.01),
                ])

            with self.assertRaisesRegex(ValueError, "strictly chronological"):
                _read_candidate(path)

    def test_cscv_stable_is_winner_ranks_above_oos_median(self):
        positive = [0.010, 0.009, 0.011, 0.010] * 4
        negative = [-value for value in positive]
        result = cscv_pbo([positive, negative], block_count=4)
        self.assertEqual(result["partitions"], 6)
        self.assertEqual(result["pbo_selected_is_winner_below_oos_median"], 0.0)
        self.assertGreater(result["median_selected_oos_annualized_sharpe"], 0.0)

    def test_cscv_averages_exact_in_sample_winner_ties(self):
        first = [0.010, 0.009, 0.011, 0.010]
        second = [0.010, 0.009, -0.050, -0.050]

        result = cscv_pbo([first, second], block_count=4)

        self.assertGreater(result["in_sample_tie_partition_count"], 0)
        self.assertEqual(
            result["in_sample_tie_policy"], "equal weight over exact in-sample Sharpe ties",
        )

    def test_loader_aligns_dates_and_collapses_duplicate_return_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary)
            dates = [f"2025-01-{day:02d}" for day in range(1, 9)]
            streams = {
                "run_a_test_daily.csv": [0.010, 0.009, 0.011, 0.010] * 2,
                "run_b_test_daily.csv": [-0.010, -0.009, -0.011, -0.010] * 2,
            }
            for name, values in streams.items():
                with (results / name).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["session", "daily_return"])
                    writer.writerows(zip(dates, values))
            with gzip.open(results / "run_a_clone_test_daily.csv.gz", "wt", newline="",
                           encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["session", "daily_return"])
                writer.writerows(zip(dates, streams["run_a_test_daily.csv"]))
            with (results / "short_test_daily.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["session", "daily_return"])
                writer.writerows(zip(dates[-2:], [0.01, -0.01]))
            with (results / "multi_scenario_test_daily.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["session", "daily_return"])
                writer.writerows([(dates[-1], 0.01), (dates[-1], -0.01)])

            report = analyze_candidate_files(results, block_counts=(4,), tail_sessions=4)

        self.assertEqual(report["raw_candidate_file_count"], 4)
        self.assertEqual(report["common_date_candidate_file_count"], 3)
        self.assertEqual(report["unique_candidate_stream_count"], 2)
        self.assertEqual(report["duplicate_file_count_collapsed"], 1)
        self.assertEqual(report["common_panel"]["sessions"], 4)
        self.assertEqual(report["cscv"][0]["partitions"], 6)
        self.assertEqual(report["candidate_family_summaries"]["other"]["candidate_count"], 2)
        self.assertEqual(report["rejected_file_count"], 1)
        self.assertEqual(report["rejected_candidates"][0]["path"], "multi_scenario_test_daily.csv")


if __name__ == "__main__":
    unittest.main()
