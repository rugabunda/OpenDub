import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_clips import inquiry_groups, review_session_clips  # noqa: E402


class ReviewClipsTests(unittest.TestCase):
    def _make_session(self, root: Path, seconds=30):
        with wave.open(str(root / "stream-000.wav"), "wb") as z:
            z.setnchannels(1)
            z.setsampwidth(2)
            z.setframerate(16000)
            z.writeframes(b"\x00\x00" * (seconds * 16000))
        (root / "session.json").write_text(json.dumps({
            "started_epoch": 1000000.0, "sample_rate": 16000, "channels": 1,
            "bits": 16, "state": "recording",
        }), encoding="utf-8")
        (root / "segments.jsonl").write_text(json.dumps({
            "file": "stream-000.wav", "start_epoch": 1000000.0, "frames": seconds * 16000,
            "sr": 16000, "duration_s": seconds,
        }) + "\n", encoding="utf-8")
        events = [
            {"offset_s": 10.0, "log_time": "18:00:10", "flags": ["repetition_collapsed"],
             "line": "18:00:10 whisper repetition collapsed (2 repeated) | hello hello"},
            {"offset_s": 10.5, "log_time": "18:00:10", "flags": ["no_speech_gate"],
             "line": "18:00:10 whisper no-speech gate hit on a 9.3s chunk — recovered on retry"},
            {"offset_s": 28.0, "log_time": "18:00:28", "flags": ["no_speech_gate"],
             "line": "18:00:28 whisper no-speech gate hit — retry rejected (low_confidence) | text"},
            {"offset_s": 20.0, "log_time": "18:00:20", "flags": [],
             "line": "18:00:20 in 9.3s → normal line"},
        ]
        (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n",
                                           encoding="utf-8")

    def test_inquiry_groups_merges_nearby_flags(self):
        events = [
            {"offset_s": 10.0, "flags": ["repetition_collapsed"], "line": "a", "log_time": "18:00:10"},
            {"offset_s": 10.5, "flags": ["no_speech_gate"], "line": "b", "log_time": "18:00:10"},
            {"offset_s": 20.0, "flags": [], "line": "normal", "log_time": "18:00:20"},
        ]
        groups = inquiry_groups(events)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["flags"], ["no_speech_gate", "repetition_collapsed"])
        self.assertEqual(len(groups[0]["lines"]), 2)

    def test_extracts_closed_and_marks_pending(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "capture"
            sd.mkdir()
            self._make_session(sd, seconds=30)
            out = Path(td) / "review"
            res = review_session_clips(sd, out, before_s=5, after_s=5)
            self.assertEqual(len(res["saved"]), 1)
            self.assertEqual(len(res["pending"]), 1)
            wav = out / res["saved"][0]["file"]
            self.assertTrue(wav.is_file())
            with wave.open(str(wav), "rb") as z:
                self.assertAlmostEqual(z.getnframes() / 16000.0, 10.0, places=2)
            self.assertTrue((out / "README.txt").is_file())
            self.assertEqual(res["pending"][0]["clock"], "18:00:28")


if __name__ == "__main__":
    unittest.main()
