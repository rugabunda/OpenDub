import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_overlap_benchmark import combine_summaries, format_report  # noqa: E402


class OverlapBenchmarkTests(unittest.TestCase):
    def test_combine_summaries_weights_by_boundaries(self):
        payloads = [
            {"summary": {
                "0.0": {"boundaries": 2, "mean_f1": 0.5, "mean_recall": 0.4, "mean_precision": 0.6,
                        "mean_leading_recall": 0.3, "mean_elapsed_s": 1.0, "empty": 1, "retry_used": 0,
                        "skipped_low_speech": 0, "exact_matches": 0, "vs_baseline_f1_improved": 0,
                        "vs_baseline_f1_worse": 0, "vs_baseline_f1_tied": 0},
                "0.3": {"boundaries": 2, "mean_f1": 0.7, "mean_recall": 0.6, "mean_precision": 0.8,
                        "mean_leading_recall": 0.5, "mean_elapsed_s": 1.2, "empty": 0, "retry_used": 1,
                        "skipped_low_speech": 0, "exact_matches": 0, "vs_baseline_f1_improved": 2,
                        "vs_baseline_f1_worse": 0, "vs_baseline_f1_tied": 0},
            }},
            {"summary": {
                "0.0": {"boundaries": 6, "mean_f1": 0.6, "mean_recall": 0.5, "mean_precision": 0.7,
                        "mean_leading_recall": 0.4, "mean_elapsed_s": 2.0, "empty": 0, "retry_used": 1,
                        "skipped_low_speech": 1, "exact_matches": 1, "vs_baseline_f1_improved": 0,
                        "vs_baseline_f1_worse": 0, "vs_baseline_f1_tied": 0},
                "0.3": {"boundaries": 6, "mean_f1": 0.8, "mean_recall": 0.7, "mean_precision": 0.9,
                        "mean_leading_recall": 0.6, "mean_elapsed_s": 2.2, "empty": 0, "retry_used": 2,
                        "skipped_low_speech": 1, "exact_matches": 1, "vs_baseline_f1_improved": 5,
                        "vs_baseline_f1_worse": 1, "vs_baseline_f1_tied": 0},
            }},
        ]
        c = combine_summaries(payloads, [0.0, 0.3])
        self.assertEqual(c["0.0"]["boundaries"], 8)
        self.assertEqual(c["0.3"]["mean_f1"], 0.775)
        self.assertEqual(c["0.3"]["vs_baseline_f1_improved"], 7)
        self.assertEqual(c["0.3"]["vs_baseline_f1_worse"], 1)
        self.assertEqual(c["0.3"]["empty"], 0)

    def test_report_contains_overlap_rows(self):
        payload = {"captures": [{"capture_dir": "/tmp/cap"}], "candidate_boundaries": 3,
                   "analyzed_boundaries": 2, "skipped": [], "_out_name": "x.json",
                   "summary": {"0.0": {"boundaries": 2, "mean_f1": 0.5, "mean_recall": 0.4,
                                       "mean_precision": 0.6, "mean_leading_recall": 0.3,
                                       "mean_elapsed_s": 1.0, "empty": 0, "retry_used": 0,
                                       "exact_matches": 0, "vs_baseline_f1_improved": 0,
                                       "vs_baseline_f1_worse": 0, "vs_baseline_f1_tied": 0}}}
        combined = combine_summaries([payload], [0.0])
        meta = {"created_utc": "now", "model": "small", "device": "cpu", "compute_type": "int8",
                "deterministic": True, "policy": "B4", "wide_overlap_s": 1.5, "minutes": 30,
                "boundaries": 30, "analyzed_boundaries": 2}
        md = format_report([payload], combined, meta)
        self.assertIn("| 0.0 | 2 | 0.5000", md)
        self.assertIn("Overlap study batch report", md)


if __name__ == "__main__":
    unittest.main()
