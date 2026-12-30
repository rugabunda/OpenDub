import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from harmochrono_live import HarmoChronoStream, rms_db, should_process_harmochrono  # noqa: E402


class _FakeSep:
    def __init__(self):
        self.calls = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def step_10ms(self, frame):
        self.calls += 1
        x = np.asarray(frame, dtype=np.float32)
        return x * 0.25, x * 0.75


class HarmoChronoLiveTests(unittest.TestCase):
    def test_stream_accumulates_frames_and_carries_remainder(self):
        sep = _FakeSep()
        st = HarmoChronoStream(sep)
        x = np.ones((1000, 2), dtype=np.float32)
        acc, voc = st.process(x)
        self.assertEqual(acc.shape, (960, 2))
        self.assertEqual(voc.shape, (960, 2))
        self.assertTrue(np.allclose(acc, 0.75))
        self.assertTrue(np.allclose(voc, 0.25))
        self.assertEqual(sep.calls, 2)
        # 1000 % 480 = 40 carried; + 100 new = 140 < 480 -> still no new frame.
        acc2, _ = st.process(np.ones((100, 2), dtype=np.float32))
        self.assertEqual(acc2.shape, (0, 2))
        self.assertEqual(sep.calls, 2)

    def test_stream_carry_does_not_emit_under_one_hop(self):
        sep = _FakeSep()
        st = HarmoChronoStream(sep)
        acc, _ = st.process(np.ones((100, 2), dtype=np.float32))
        self.assertEqual(acc.shape, (0, 2))
        acc2, _ = st.process(np.ones((380, 2), dtype=np.float32))
        self.assertEqual(acc2.shape, (480, 2))
        self.assertEqual(sep.calls, 1)

    def test_mono_input_is_duplicated_stereo(self):
        sep = _FakeSep()
        st = HarmoChronoStream(sep)
        acc, _ = st.process(np.ones((480,), dtype=np.float32))
        self.assertEqual(acc.shape, (480, 2))

    def test_harmochrono_only_runs_when_bed_is_needed(self):
        self.assertTrue(should_process_harmochrono(True, True, True, False, True))
        # Original music layer active or still fading: do not burn the audio-thread budget.
        self.assertFalse(should_process_harmochrono(True, True, True, True, True))
        self.assertFalse(should_process_harmochrono(True, True, True, False, False))
        self.assertFalse(should_process_harmochrono(True, False, True, False, True))
        self.assertFalse(should_process_harmochrono(True, True, False, False, True))
        self.assertFalse(should_process_harmochrono(False, True, True, False, True))
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("should_process_harmochrono(", src)
        self.assertIn("not hc_wanted and hc_was_running", src)

    def test_rms_db_silence_and_level(self):
        self.assertEqual(rms_db(np.zeros((480, 2), dtype=np.float32)), -120.0)
        self.assertAlmostEqual(rms_db(np.ones((480, 2), dtype=np.float32)), 0.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
