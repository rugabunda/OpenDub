import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from speech_guide import (  # noqa: E402
    SpeechGuide, is_speech_active, merge_segment_meta,
)
from incident_ring import (  # noqa: E402
    AudioRing, IncidentRecorder, SpeechNoChunkTrigger, SustainedCondition,
)


class SpeechGuideTests(unittest.TestCase):
    def test_publish_stats_and_active(self):
        g = SpeechGuide()
        self.assertIsNone(g.active(1000))
        probs = np.tile(np.array([0.9, 0.1, 0.1], dtype=np.float32), (25, 1))
        g.publish(0, probs)
        st = g.stats(0, 4000)
        self.assertEqual(st["frames"], 25)
        self.assertAlmostEqual(st["speech_frac"], 1.0)
        self.assertAlmostEqual(st["speech_mean"], 0.9, places=3)
        self.assertTrue(is_speech_active(st))
        self.assertTrue(g.active(4000, lookback_s=0.6))
        # Music/singing-only window: inactive speech.
        g.publish(4000, np.tile(np.array([0.02, 0.8, 0.95], dtype=np.float32), (25, 1)))
        self.assertFalse(g.active(8000, lookback_s=0.25))
        st2 = g.stats(4000, 8000)
        self.assertEqual(st2["frames"], 25)
        self.assertAlmostEqual(st2["music_frac"], 1.0)
        self.assertAlmostEqual(st2["singing_frac"], 1.0)
        self.assertFalse(is_speech_active(st2))

    def test_capacity_trims_oldest_frames(self):
        g = SpeechGuide(capacity_frames=8)
        probs = np.ones((10, 3), dtype=np.float32) * 0.9
        g.publish(0, probs)
        self.assertEqual(g.stats(0, 160)["frames"], 0)
        st = g.stats(2 * 160, 10 * 160)
        self.assertEqual(st["frames"], 8)
        self.assertGreater(st["speech_frac"], 0.99)

    def test_reset_and_missing_data_active_none(self):
        g = SpeechGuide()
        g.publish(0, np.ones((10, 3), dtype=np.float32) * 0.9)
        self.assertTrue(g.active(1600))
        g.reset()
        self.assertIsNone(g.active(1600))

    def test_merge_segment_meta_weighted_and_range(self):
        a = {"start_sample": 1600, "end_sample": 3200, "dur_s": 0.1,
             "speech_frac": 0.2, "speech_mean": 0.2, "music_frac": 0.1, "music_mean": 0.1,
             "guide_frames": 10, "guided": False, "rms_dbfs": -40.0}
        b = {"start_sample": 3200, "end_sample": 6400, "dur_s": 0.2,
             "speech_frac": 0.8, "speech_mean": 0.7, "music_frac": 0.4, "music_mean": 0.5,
             "guide_frames": 20, "guided": True, "rms_dbfs": -40.0}
        m = merge_segment_meta(a, b)
        self.assertEqual(m["start_sample"], 1600)
        self.assertEqual(m["end_sample"], 6400)
        self.assertAlmostEqual(m["dur_s"], 0.3)
        self.assertAlmostEqual(m["speech_frac"], (0.1 * 0.2 + 0.2 * 0.8) / 0.3)
        self.assertAlmostEqual(m["speech_mean"], (0.1 * 0.2 + 0.2 * 0.7) / 0.3)
        self.assertEqual(m["guide_frames"], 30)
        self.assertTrue(m["guided"])
        self.assertIsNone(merge_segment_meta(None, None))
        self.assertEqual(merge_segment_meta(None, b)["end_sample"], 6400)


class TriggerAndRingTests(unittest.TestCase):
    def test_speech_no_chunk_trigger_requires_sustained_high_speech(self):
        tr = SpeechNoChunkTrigger(8.0, 0.30)
        self.assertFalse(tr.on_window(0.0, 0.8))
        self.assertFalse(tr.on_window(4.0, 0.5))
        self.assertFalse(tr.on_window(7.9, 0.9))
        self.assertTrue(tr.on_window(8.0, 0.9))
        self.assertFalse(tr.on_window(9.0, 0.9))      # latched until a chunk resets it
        tr.on_chunk()
        self.assertFalse(tr.on_window(10.0, 0.8))
        self.assertFalse(tr.on_window(11.0, 0.1))     # low speech resets streak
        self.assertFalse(tr.on_window(12.0, 0.8))
        self.assertFalse(tr.on_window(15.0, 0.8))

    def test_sustained_condition_rearms(self):
        s = SustainedCondition(2.0)
        self.assertFalse(s.update(True, 0.0))
        self.assertFalse(s.update(True, 1.9))
        self.assertTrue(s.update(True, 2.0))
        self.assertFalse(s.update(True, 5.0))
        self.assertFalse(s.update(False, 6.0))
        self.assertFalse(s.update(True, 7.0))
        self.assertTrue(s.update(True, 9.0))

    def test_audio_ring_wrap_and_snapshot(self):
        r = AudioRing(1, 16000, 0.001)     # 16 samples
        self.assertEqual(r.snapshot().shape, (0, 1))
        r.append(np.arange(10, dtype=np.float32))
        np.testing.assert_array_equal(r.snapshot()[:, 0], np.arange(10))
        r.append(np.arange(10, 20, dtype=np.float32))
        np.testing.assert_array_equal(r.snapshot()[:, 0], np.arange(4, 20))
        r.append(np.arange(100, 120, dtype=np.float32))   # larger than cap -> newest tail
        np.testing.assert_array_equal(r.snapshot()[:, 0], np.arange(104, 120))
        r2 = AudioRing(2, 48000, 1.0)
        r2.append(np.ones((3, 2), dtype=np.float32))
        self.assertEqual(r2.snapshot().shape, (3, 2))

    def test_incident_recorder_sync_bundle_rate_limit_and_keep(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "incidents"
            logs = []
            rec = IncidentRecorder(root, log=logs.append, ring_seconds=1.0, min_interval_s=60.0,
                                   keep=1, stereo_sr=8000, mono_sr=4000,
                                   metadata_fn=lambda: {"commit": "abc", "model": "test"},
                                   sync=True)
            rec.push_stereo(np.linspace(-0.1, 0.1, 8000 * 2, dtype=np.float32).reshape(-1, 2))
            rec.push_mono16k(np.linspace(-0.1, 0.1, 4000, dtype=np.float32))
            rec.record_event("gate_window", speech=0.8, music=0.1)
            p1 = rec.flush("speech_high_no_chunks")
            self.assertIsNotNone(p1)
            self.assertTrue((p1 / "source_stereo.wav").is_file())
            self.assertTrue((p1 / "source_mono16k.wav").is_file())
            self.assertTrue((p1 / "events.jsonl").is_file())
            self.assertTrue((p1 / "metadata.json").is_file())
            ev = [json.loads(x) for x in (p1 / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ev[0]["kind"], "gate_window")
            self.assertEqual(ev[0]["speech"], 0.8)
            meta = json.loads((p1 / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["reason"], "speech_high_no_chunks")
            self.assertEqual(meta["commit"], "abc")
            self.assertEqual(meta["stereo_frames"], 8000)
            self.assertEqual(meta["mono_frames"], 4000)
            import soundfile as sf
            x, sr = sf.read(str(p1 / "source_stereo.wav"), always_2d=True)
            self.assertEqual(sr, 8000)
            self.assertEqual(x.shape, (8000, 2))
            # Rate limit blocks a second automatic flush.
            self.assertIsNone(rec.flush("again"))
            time.sleep(0.05)
            p2 = rec.flush("again", force=True)
            self.assertIsNotNone(p2)
            self.assertNotEqual(p1, p2)
            time.sleep(0.05)
            p3 = rec.flush("third", force=True)
            self.assertIsNotNone(p3)
            time.sleep(0.05)
            rec._prune()
            dirs = [d for d in root.iterdir() if d.is_dir()]
            self.assertEqual(len(dirs), 1)


if __name__ == "__main__":
    unittest.main()
