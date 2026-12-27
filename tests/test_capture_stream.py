import json
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_stream as cs  # noqa: E402


class CaptureStreamTests(unittest.TestCase):
    def test_classify_line_flags(self):
        self.assertEqual(cs.classify_line("23:23:15 whisper no-speech gate hit on a 6.4s chunk — recovered on retry"),
                         ["no_speech_gate"])
        self.assertIn("duplicate_skipped", cs.classify_line("23:25:02 skipped duplicate | Thank you!"))
        self.assertIn("overlap_only_skipped", cs.classify_line("23:25:11 in 9.3s → overlap-only speech (skipped)"))
        self.assertIn("repetition_collapsed", cs.classify_line("23:26:36 whisper repetition collapsed (1 repeated) | ..."))
        self.assertEqual(cs.classify_line("23:22:55 chunk 2.7s (ramp 1/4)"), [])

    def test_wav_writer_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            w = cs.WavWriter(p)
            w.write(np.linspace(-0.5, 0.5, 1600, dtype=np.float32))
            w.sync(force=True)
            w.write(np.zeros(800, dtype=np.float32))
            w.close()
            with wave.open(str(p), "rb") as z:
                self.assertEqual(z.getframerate(), 16000)
                self.assertEqual(z.getnchannels(), 1)
                self.assertEqual(z.getsampwidth(), 2)
                self.assertEqual(z.getnframes(), 2400)

    def test_session_rotation_metadata_and_status(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            sess = cs.CaptureSession(out, segment_seconds=5.0, base_name="stream", start_epoch=1700000000.0,
                                     meta={"pid": 123, "process_name": "test.exe"})
            for _ in range(6):
                sess.write_audio(np.full(16000, 0.1, dtype=np.float32))
            sess.pad_silence(1.0)
            sess.write_status({"events_seen": 3}, force=True)
            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "recording")
            self.assertEqual(status["events_seen"], 3)
            self.assertAlmostEqual(status["audio_s"], 7.0, places=2)
            res = sess.finish()
            self.assertEqual(res["segments"], 2)
            self.assertAlmostEqual(res["duration_s"], 7.0, places=3)
            self.assertAlmostEqual(res["padded_s"], 1.0, places=3)
            segs = [json.loads(x) for x in (out / "segments.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(segs), 2)
            self.assertEqual(segs[0]["frames"], 5 * 16000)
            self.assertEqual(segs[1]["frames"], 2 * 16000)
            for s in segs:
                self.assertTrue((out / s["file"]).is_file())
                with wave.open(str(out / s["file"]), "rb") as z:
                    self.assertEqual(z.getnframes(), s["frames"])
            session = json.loads((out / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(session["state"], "finished")
            self.assertEqual(session["pid"], 123)
            self.assertIn("ended_at", session)
            final_status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(final_status["state"], "finished")

    def test_log_follower_tails_events(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = root / "session.log"
            log.write_text("old line ignored\n", encoding="utf-8")
            stop = threading.Event()
            counts, lock = {}, threading.Lock()
            ev_path = root / "events.jsonl"
            fol = cs.LogFollower(log, ev_path, 1700000000.0, stop, counts, lock)
            fol.start()
            time.sleep(0.1)
            with open(log, "a", encoding="utf-8") as f:
                f.write("23:25:02 skipped duplicate | Thank you for watching!\n")
                f.flush()
            deadline = time.time() + 3.0
            while time.time() < deadline and fol.events_seen < 1:
                time.sleep(0.05)
            stop.set()
            fol.join(timeout=2.0)
            lines = ev_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["log_time"], "23:25:02")
            self.assertIn("duplicate_skipped", rec["flags"])
            self.assertIn("offset_s", rec)
            self.assertEqual(counts.get("duplicate_skipped"), 1)


if __name__ == "__main__":
    unittest.main()
