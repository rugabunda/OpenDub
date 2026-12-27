import json
import sys
import tempfile
import unittest
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import replay_capture as rc  # noqa: E402


def write_seg(path: Path, samples: np.ndarray, sr: int = 16000):
    with wave.open(str(path), "wb") as z:
        z.setnchannels(1)
        z.setsampwidth(2)
        z.setframerate(sr)
        z.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


class ReplayCaptureTests(unittest.TestCase):
    def make_session(self, td: str):
        root = Path(td)
        sr = 16000
        start = 1700000000.0
        (root / "session.json").write_text(json.dumps({
            "state": "finished", "started_epoch": start, "sample_rate": sr, "pid": 1, "process_name": "test.exe",
        }), encoding="utf-8")
        seg1, seg2 = "stream-000.wav", "stream-001.wav"
        write_seg(root / seg1, np.full(2 * sr, 0.1, dtype=np.float32), sr)
        write_seg(root / seg2, np.full(2 * sr, 0.2, dtype=np.float32), sr)
        with open(root / "segments.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"file": seg1, "start_epoch": start, "frames": 2 * sr, "sr": sr}) + "\n")
            f.write(json.dumps({"file": seg2, "start_epoch": start + 2, "frames": 2 * sr, "sr": sr}) + "\n")
        with open(root / "events.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"offset_s": 1.0, "flags": ["duplicate_skipped"], "line": "x"}) + "\n")
        return root

    def test_extract_clip_across_segments(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_session(td)
            out = root / "clip.wav"
            res = rc.extract_clip(root, 1.5, 2.0, out)
            self.assertTrue(res["ok"])
            self.assertAlmostEqual(res["duration_s"], 2.0, places=2)
            with wave.open(str(out), "rb") as z:
                self.assertEqual(z.getnframes(), 32000)
                raw = np.frombuffer(z.readframes(32000), dtype="<i2").astype(np.float32) / 32767.0
            self.assertAlmostEqual(float(raw[0]), 0.1, delta=0.01)
            self.assertAlmostEqual(float(raw[7999]), 0.1, delta=0.01)
            self.assertAlmostEqual(float(raw[8000]), 0.2, delta=0.01)
            self.assertAlmostEqual(float(raw[-1]), 0.2, delta=0.01)

    def test_summarize_and_clock(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.make_session(td)
            summary = rc.summarize_session(root)
            self.assertEqual(summary["segments"], 2)
            self.assertAlmostEqual(summary["audio_s"], 4.0, places=2)
            self.assertEqual(summary["event_counts"].get("duplicate_skipped"), 1)
            start = 1700000000.0
            day = datetime.fromtimestamp(start).date()
            expected = datetime(day.year, day.month, day.day, 15, 30, 0).timestamp()
            c = rc.clock_to_epoch("15:30:00", start, 3600)
            self.assertEqual(c, expected)


if __name__ == "__main__":
    unittest.main()
