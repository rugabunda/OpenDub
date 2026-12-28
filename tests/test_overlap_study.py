import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from overlap_study import (  # noqa: E402
    boundaries_from_chunks, score_boundary_text, select_boundaries, trim_overlap_text,
)


class OverlapStudyTests(unittest.TestCase):
    def test_select_boundaries_is_even_and_deterministic(self):
        items = [{"capture_dir": "a", "cut_s": float(i)} for i in range(10)]
        picked = select_boundaries(items, 4)
        self.assertEqual([x["cut_s"] for x in picked], [1.0, 3.0, 6.0, 8.0])

    def test_boundaries_filter_by_max_cut_gap_and_rms(self):
        chunks = [
            {"start_s": 0.0, "end_s": 9.0, "dur_s": 9.0, "max_cut": True, "rms": 0.01,
             "ranges": [[0, 144000]]},
            {"start_s": 9.0, "end_s": 18.0, "dur_s": 9.0, "max_cut": False, "rms": 0.01,
             "ranges": [[144000, 288000]]},
            {"start_s": 19.0, "end_s": 28.0, "dur_s": 9.0, "max_cut": True, "rms": 0.01,
             "ranges": [[304000, 448000]]},
            {"start_s": 28.0, "end_s": 37.0, "dur_s": 9.0, "max_cut": False, "rms": 0.0001,
             "ranges": [[448000, 592000]]},
        ]
        out = boundaries_from_chunks("/tmp/cap", chunks)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["cut_s"], 9.0)

    def test_trim_overlap_and_score(self):
        prev = "the Russian ship was hit"
        raw = "ship was hit by drones in the Gulf. Thank you for watching."
        text, nrep, removed = trim_overlap_text(prev, raw, 0.3)
        self.assertIn("drones", text)
        self.assertTrue(text.startswith("by drones"))
        sc = score_boundary_text("hit by drones in the Gulf", text)
        self.assertGreater(sc["recall"], 0.5)
        self.assertGreater(sc["leading_recall"], 0.5)
        self.assertFalse(sc["exact"])


if __name__ == "__main__":
    unittest.main()
