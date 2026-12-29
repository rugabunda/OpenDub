import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exact_audit_map as eam  # noqa: E402
import replay_pipeline as rp  # noqa: E402


class ExactAuditMapTests(unittest.TestCase):
    def test_anchor_and_range_matching_units(self):
        chunks = [
            {"start_s": 15.52, "end_s": 24.52, "dur_s": 9.0, "ranges": [(248320, 392320)]},
            {"start_s": 24.52, "end_s": 33.82, "dur_s": 9.3, "ranges": [(392320, 541120)]},
        ]
        c, meta = eam.match_chunk_for_anchor(chunks, 25.03, 9.0)
        self.assertIsNotNone(c)
        self.assertEqual(c["start_s"], 15.52)  # matches both end proximity and logged 9.0 s duration
        self.assertAlmostEqual(meta["end_delta_s"], 0.51, places=2)
        bad, _ = eam.match_chunk_for_anchor(chunks, 25.03, 99.0)
        self.assertIsNone(bad)  # logged duration mismatch rejected, never guessed
        self.assertEqual(len(eam.chunks_in_window(chunks, 16.0, 30.0)), 2)
        self.assertEqual(eam.match_exact_range(chunks, 15.53, 24.51)["start_s"], 15.52)
        self.assertIsNone(eam.match_exact_range(chunks, 20.0, 29.0))

    def test_build_exact_index_synthetic_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rec = root / "recordings"
            rec.mkdir()
            # Minimal review manifest group session + saved/targeted + manual + overlap study.
            cap = rec / "debug-live3-test"
            cap.mkdir()
            (rec / "live3-review-test").mkdir()
            (rec / "live-review-20261227").mkdir()
            (rec / "refinement-bench-test").mkdir()
            (rec / "live-review-test").mkdir()
            # Capture for manifest slices and manual review session.
            cap_live = rec / "debug-live-20261227-1536"
            cap_live.mkdir()
            (rec / "manifest-cap").mkdir()

            synthetic_chunks = [
                {"start_s": 10.0, "end_s": 19.0, "dur_s": 9.0, "ranges": [(160000, 304000)]},
                {"start_s": 19.0, "end_s": 28.0, "dur_s": 9.0, "ranges": [(304000, 448000)]},
                {"start_s": 858.0, "end_s": 867.0, "dur_s": 9.0, "ranges": [(13728000, 13872000)]},
                {"start_s": 867.0, "end_s": 876.0, "dur_s": 9.0, "ranges": [(13872000, 14016000)]},
            ]
            fake_raw = [{"dummy": True}]
            collect_fn = lambda sd: fake_raw
            # merge_fn returns chunks based on call context; use single shared list covering ranges we read.
            all_chunks = [
                {"start_s": 858.0, "end_s": 867.0, "dur_s": 9.0, "ranges": [(160000, 304000)]},
                {"start_s": 867.0, "end_s": 876.0, "dur_s": 9.0, "ranges": [(304000, 448000)]},
                {"start_s": 876.0, "end_s": 885.0, "dur_s": 9.0, "ranges": [(448000, 592000)]},
            ]

            # Real WAV segment so read_absolute_ranges works for arbitrary slices.
            for cdir in (cap, cap_live):
                x = np.zeros(16000 * 20, dtype=np.float32)
                rp.write_wav16(cdir / "s0.wav", x)
                (cdir / "session.json").write_text(json.dumps(
                    {"started_epoch": 1000.0, "sample_rate": 16000, "state": "finished"}), encoding="utf-8")
                (cdir / "segments.jsonl").write_text(json.dumps(
                    {"file": "s0.wav", "start_epoch": 1000.0, "frames": len(x), "sr": 16000}) + "\n",
                    encoding="utf-8")
            # Overwrite ranges on all_chunks to lie inside 20 s WAV via merge_fn closure varying by dir? Simpler:
            # use read override monkeypatch on rp.read_absolute_ranges to return synthetic audio of exact length.
            orig_read = rp.read_absolute_ranges
            rp.read_absolute_ranges = lambda sd, ranges: np.zeros(max(1600, sum(b - a for a, b in ranges)), dtype=np.float32)
            try:
                mdir = rec / "refinement-bench-20261227"
                mdir.mkdir()
                (mdir / "clips").mkdir()
                rp.write_wav16(mdir / "clips" / "c0001.wav", np.zeros(144000, dtype=np.float32))
                (mdir / "manifest.json").write_text(json.dumps({
                    "clips": [{"id": "c0001", "wav": "clips/c0001.wav", "dur_s": 9.0, "source_ranges": [[0, 144000]]}]
                }), encoding="utf-8")

                (cap / "manifest_src.json").write_text("{}", encoding="utf-8")
                rm = {
                    "session_dir": str(cap),
                    "saved": [{"file": "review-a.wav", "anchor_s": 877.5, "lines": ["18:00:00 in 9.0s → ..."], "clock": "18:00:00"}],
                    "targeted": [
                        {"file": "t-exact.wav", "note": "replay chunk 858.0-867.0 text"},
                        {"file": "t-wide.wav", "note": "wide 75s window without bounds"},
                    ],
                }
                # Note 858-867 matches first chunk in all_chunks; anchor 877.5 matches 876-885 (dur 9.0, end 885 -> delta -7.5 out of tol)
                rm["saved"][0]["anchor_s"] = 885.5  # end_delta 0.5 for chunk 876-885
                rm["saved"].append({"file": "review-a-dup.wav", "anchor_s": 885.5, "lines": ["18:00:00 in 9.0s → ..."]})
                (rec / "live3-review-test" / "manifest.json").write_text(json.dumps(rm), encoding="utf-8")

                items = [
                    {"section": "disputed_manifest", "group": "m", "id": "c0001", "relative_audio": "../refinement-bench-20261227/clips/c0001.wav",
                     "clock": "00:00", "duration_s": 9, "flags": "", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                    {"section": "review_clip", "group": "g", "id": "review-a.wav", "relative_audio": "../live3-review-test/review-a.wav",
                     "clock": "18:00:00", "duration_s": 25, "flags": "no_speech_gate", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                    {"section": "review_clip", "group": "g", "id": "review-a-dup.wav", "relative_audio": "../live3-review-test/review-a-dup.wav",
                     "clock": "18:00:00", "duration_s": 25, "flags": "", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                    {"section": "review_clip", "group": "g", "id": "t-exact.wav", "relative_audio": "../live3-review-test/t-exact.wav",
                     "clock": "18:00:00", "duration_s": 25, "flags": "", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                    {"section": "review_clip", "group": "g", "id": "t-wide.wav", "relative_audio": "../live3-review-test/t-wide.wav",
                     "clock": "18:00:00", "duration_s": 25, "flags": "", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                    {"section": "review_clip", "group": "manual", "id": "03_x_858-876s.wav", "relative_audio": "../live-review-20261227/03_x_858-876s.wav",
                     "clock": "x", "duration_s": 18, "flags": "", "existing_note_or_verdict": "", "question": "", "evidence": "e", "status": "s"},
                ]
                idx = rec / "review_index.json"
                idx.write_text(json.dumps(items), encoding="utf-8")
                out = root / "out"
                s = eam.build_exact_index(rec, idx, mdir / "manifest.json", out,
                                          collect_fn=lambda sd: fake_raw,
                                          merge_fn=lambda raw: all_chunks)
                self.assertEqual(s["unmapped_items"], 1)
                self.assertEqual(s["unmapped_by_reason"] if "unmapped_by_reason" in s else s["by_unmapped_reason"],
                                 {"wide_targeted_window_no_explicit_chunk_range": 1})
                # 1 manifest + 1 anchor + 1 explicit + 2 subchunks from 858-876 (centers 862.5, 871.5 inside) = 5 rows
                self.assertEqual(s["mapped_rows"], 5)
                self.assertEqual(s["same_range_rows_merged"], 1)  # duplicate anchor deduplicated
                self.assertEqual(s["independent_exact_chunks"], 5)
                ex = json.loads((out / "exact_index.json").read_text(encoding="utf-8"))
                self.assertEqual(len(ex), 5)
                # Every relative_audio resolves to an existing WAV under out.
                for row in ex:
                    self.assertTrue((out / row["relative_audio"]).is_file())
                # Compatible with bench_audit_150_mt.load_items
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
                import bench_audit_150_mt as bam
                loaded = bam.load_items(out / "exact_index.json")
                self.assertEqual(len(loaded), 5)
                self.assertTrue(all(it["audio_ok"] for it in loaded))
            finally:
                rp.read_absolute_ranges = orig_read


if __name__ == "__main__":
    unittest.main()
