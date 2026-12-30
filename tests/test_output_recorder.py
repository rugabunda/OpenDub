import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from output_recorder import OutputRecorder  # noqa: E402


class OutputRecorderTests(unittest.TestCase):
    def test_preroll_cues_and_sidecars(self):
        with tempfile.TemporaryDirectory() as td:
            logs = []
            rec = OutputRecorder(td, preroll_seconds=1.0, log=logs.append)
            rec.reset()
            sr = 16000
            rec.feed(np.full(8000, 0.1, dtype=np.float32), sr)       # timeline 0.0-0.5
            rec.cue_begin("first cue")
            rec.feed(np.full(8000, 0.2, dtype=np.float32), sr)       # 0.5-1.0
            rec.cue_end()
            rec.feed(np.full(8000, 0.05, dtype=np.float32), sr)      # 1.0-1.5
            res = rec.start(meta={"version": "test"}, include_preroll=True)
            self.assertTrue(res["ok"])
            self.assertAlmostEqual(res["included_preroll_s"], 1.0, places=2)
            self.assertTrue(rec.is_active())
            rec.cue_begin("second cue")
            rec.feed(np.full(8000, 0.3, dtype=np.float32), sr)       # 1.5-2.0
            rec.cue_end()
            info = rec.stop("unit test")
            self.assertTrue(info["ok"])
            self.assertFalse(rec.is_active())
            wav_path = Path(info["path"])
            self.assertTrue(wav_path.is_file())
            with wave.open(str(wav_path), "rb") as z:
                self.assertEqual(z.getframerate(), sr)
                self.assertAlmostEqual(z.getnframes() / sr, 1.5, places=2)
            data = json.loads(Path(info["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["file"], wav_path.name)
            self.assertEqual(data["sample_rate"], sr)
            self.assertAlmostEqual(data["preroll_s"], 1.0, places=2)
            self.assertEqual([c["text"] for c in data["cues"]], ["first cue", "second cue"])
            self.assertAlmostEqual(data["cues"][0]["start"], 0.0, places=2)
            self.assertAlmostEqual(data["cues"][1]["start"], 1.0, places=2)
            srt = Path(info["srt_path"]).read_text(encoding="utf-8")
            vtt = Path(info["vtt_path"]).read_text(encoding="utf-8")
            self.assertIn("first cue", srt)
            self.assertIn("00:00:00,000 --> 00:00:00,500", srt)
            self.assertIn("second cue", srt)
            self.assertTrue(vtt.startswith("WEBVTT"))
            self.assertIn("00:00:01.000 --> 00:00:01.500", vtt)
            self.assertTrue(any("record output: on" in s for s in logs))
            self.assertTrue(any("record output: off" in s for s in logs))

    def test_pending_start_and_no_preroll(self):
        with tempfile.TemporaryDirectory() as td:
            logs = []
            rec = OutputRecorder(td, preroll_seconds=1.0, log=logs.append)
            rec.reset()
            res = rec.start(meta={"version": "test"}, include_preroll=False)
            self.assertTrue(res.get("pending"))
            self.assertFalse(rec.is_active())
            rec.tick()  # no sample rate yet
            rec.cue_begin("hello before sr")
            rec.feed(np.full(8000, 0.1, dtype=np.float32), 16000)
            rec.cue_end()
            self.assertTrue(rec.is_active())
            info = rec.stop()
            self.assertTrue(info["ok"])
            self.assertAlmostEqual(info["duration_s"], 0.5, places=2)
            self.assertEqual(info["preroll_s"], 0.0)
            self.assertEqual(info["cues"], 1)
            data = json.loads(Path(info["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["cues"][0]["text"], "hello before sr")
            self.assertAlmostEqual(data["cues"][0]["end"], 0.5, places=2)
            self.assertTrue(any("record output: on" in s for s in logs))

    def test_what_you_hear_label_in_logs(self):
        with tempfile.TemporaryDirectory() as td:
            logs = []
            rec = OutputRecorder(td, preroll_seconds=0.0, log=logs.append)
            rec.reset()
            rec.start(meta={"version": "test"}, include_preroll=False, label="what you hear")
            rec.feed(np.full(8000, 0.1, dtype=np.float32), 16000)
            rec.stop("unit test")
            self.assertTrue(any("what you hear: on" in s for s in logs))
            self.assertTrue(any("what you hear: off" in s for s in logs))

    def test_cancel_pending_start(self):
        with tempfile.TemporaryDirectory() as td:
            logs = []
            rec = OutputRecorder(td, log=logs.append)
            rec.reset()
            rec.start()
            info = rec.stop()
            self.assertFalse(info["stopped"])
            self.assertTrue(info["pending_cancelled"])
            self.assertFalse(rec.is_pending())
            self.assertIn("nothing recorded", " ".join(logs))


if __name__ == "__main__":
    unittest.main()
