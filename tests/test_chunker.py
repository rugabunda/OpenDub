import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from chunker import (  # noqa: E402
    CHUNK_RAMP_IDLE_RESET_S, OverlapState, _VadChunker, chunk_overlap_seconds,
    chunk_ramp_limits, effective_overlap_seconds,
)

SPEECH = np.full(320, 0.2, dtype=np.float32)
SILENCE = np.zeros(320, dtype=np.float32)


def make_chunker(ev=None, maxseg=9.0, silence=2.0):
    emitted, logs = [], []
    ch = _VadChunker(0.05, silence, maxseg, 0.8, lambda v: None,
                     lambda seg, max_cut: emitted.append((len(seg) / 16000.0, bool(max_cut))),
                     log=logs.append, ramp=chunk_ramp_limits(maxseg, silence),
                     ramp_reset_ev=ev)
    return ch, emitted, logs


def feed_until_emit(ch, emitted, limit=3000):
    start = len(emitted)
    for _ in range(limit):
        ch.push(SPEECH)
        if len(emitted) > start:
            return emitted[-1]
    raise AssertionError("no chunk emitted")


class ChunkerTests(unittest.TestCase):
    def test_overlap_defaults_and_clamp(self):
        self.assertEqual(chunk_overlap_seconds({}), 0.3)
        self.assertEqual(chunk_overlap_seconds({"chunk_overlap": 0.0}), 0.1)
        self.assertEqual(chunk_overlap_seconds({"chunk_overlap": 9.0}), 0.85)
        self.assertEqual(chunk_overlap_seconds({"chunk_overlap": "bad"}), 0.3)
        self.assertEqual(effective_overlap_seconds({"use_overlap": False, "chunk_overlap": 0.5}), 0.0)
        self.assertEqual(effective_overlap_seconds({"use_overlap": True, "chunk_overlap": 0.45}), 0.45)

    def test_ramp_limits(self):
        self.assertEqual(chunk_ramp_limits(9.0, 2.0), (2.7, 4.1, 6.1))
        self.assertEqual(chunk_ramp_limits(12.0, 2.0), (3.6, 5.4, 8.1, 9.6))
        self.assertEqual(chunk_ramp_limits(15.0, 2.0), (4.0, 6.0, 9.0, 12.0))
        self.assertEqual(chunk_ramp_limits(3.0, 2.0), ())
        self.assertEqual(chunk_ramp_limits(11.0, 2.0), (3.3, 4.9, 7.4))

    def test_fresh_ramp_sequence(self):
        ch, emitted, logs = make_chunker()
        for want, note in ((2.7, "chunk 2.7s (ramp 1/4)"), (4.1, "chunk 4.1s (ramp 2/4)"),
                           (6.1, "chunk 6.1s (ramp 3/4)"), (9.0, "chunk 9.0s")):
            got = feed_until_emit(ch, emitted)
            self.assertAlmostEqual(got[0], want, delta=0.06)
            self.assertEqual(logs[-1], note)

    def test_no_speech_gap_restarts_chunk_ramp(self):
        self.assertEqual(CHUNK_RAMP_IDLE_RESET_S, 5.0)
        ch, emitted, logs = make_chunker()
        for _ in range(4):
            feed_until_emit(ch, emitted)
        self.assertEqual(ch.ramp_idx, 3)     # saturation at 9.0 s limit
        for _ in range(260):                 # 5.2 s of music/silence (no detected speech)
            ch.push(SILENCE)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 2.7, delta=0.06)
        self.assertEqual(logs[-2], "chunk ramp reset after 5.2s without speech")
        self.assertEqual(logs[-1], "chunk 2.7s (ramp 1/4)")

    def test_short_pause_does_not_restart_chunk_ramp(self):
        ch, emitted, logs = make_chunker()
        for _ in range(4):
            feed_until_emit(ch, emitted)
        self.assertEqual(ch.ramp_idx, 3)
        for _ in range(200):                 # 4.0 s gap (< 5 s)
            ch.push(SILENCE)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 9.0, delta=0.08)
        self.assertEqual(ch.ramp_idx, 3)

    def test_after_music_disabled_keeps_ramp_across_gap(self):
        ch, emitted, logs = make_chunker()
        for _ in range(4):
            feed_until_emit(ch, emitted)
        self.assertEqual(ch.ramp_idx, 3)
        ch.update_config(idle_ramp_reset_s=0.0)
        for _ in range(260):
            ch.push(SILENCE)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 9.0, delta=0.08)
        self.assertEqual(ch.ramp_idx, 3)
        self.assertFalse(any("ramp reset" in s for s in logs))

    def test_idle_reset_restarts_ramp(self):
        ev = threading.Event()
        ch, emitted, logs = make_chunker(ev)
        feed_until_emit(ch, emitted)
        self.assertEqual(ch.ramp_idx, 1)
        ev.set()
        ch.push(SILENCE)
        self.assertFalse(ev.is_set())
        self.assertEqual(ch.ramp_idx, 0)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 2.7, delta=0.06)
        self.assertEqual(logs[-1], "chunk 2.7s (ramp 1/4)")

    def test_mid_speech_reset_applies_to_next_chunk(self):
        ev = threading.Event()
        ch, emitted, logs = make_chunker(ev)
        feed_until_emit(ch, emitted)
        before = len(emitted)
        for _ in range(20):
            ch.push(SPEECH)
        self.assertTrue(ch.in_speech)
        self.assertEqual(len(emitted), before)
        ev.set()
        ch.push(SPEECH)
        self.assertTrue(ch.ramp_restart_pending)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 4.1, delta=0.06)
        self.assertEqual(logs[-1], "chunk 4.1s (ramp 2/4)")
        self.assertEqual(ch.ramp_idx, 0)
        got2 = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got2[0], 2.7, delta=0.06)
        self.assertEqual(logs[-1], "chunk 2.7s (ramp 1/4)")

    def test_reset_clears_pending_restart(self):
        ev = threading.Event()
        ch, emitted, logs = make_chunker(ev)
        for _ in range(20):
            ch.push(SPEECH)
        ev.set()
        ch.push(SPEECH)
        self.assertTrue(ch.ramp_restart_pending)
        ch.reset()
        self.assertEqual(ch.ramp_idx, 0)
        self.assertFalse(ch.ramp_restart_pending)
        got = feed_until_emit(ch, emitted)
        self.assertAlmostEqual(got[0], 2.7, delta=0.06)

    def test_live_maxseg_update_cuts_current_speech(self):
        emitted = []
        ch = _VadChunker(0.05, 2.0, 9.0, 0.8, lambda v: None,
                         lambda seg, max_cut: emitted.append((len(seg) / 16000.0, bool(max_cut))))
        for _ in range(230):          # ~4.6 s of continuous speech, under 9 s
            ch.push(SPEECH)
        self.assertEqual(emitted, [])
        self.assertTrue(ch.in_speech)
        ch.update_config(maxseg=4.0, ramp=())
        ch.push(SPEECH)
        self.assertEqual(len(emitted), 1)
        self.assertGreaterEqual(emitted[0][0], 4.0)
        self.assertLess(emitted[0][0], 5.0)
        self.assertTrue(emitted[0][1])

    def test_update_config_clamps_ramp_index_and_limits(self):
        ch, emitted, logs = make_chunker()
        feed_until_emit(ch, emitted)
        self.assertEqual(ch.ramp_idx, 1)
        ch.update_config(maxseg=3.0, ramp=chunk_ramp_limits(3.0, 2.0))
        self.assertEqual(ch.maxseg, 3.0)
        self.assertEqual(ch.ramp_limits, ())
        self.assertEqual(ch.ramp_idx, 0)
        ch.update_config(maxseg=12.0, ramp=chunk_ramp_limits(12.0, 2.0))
        self.assertEqual(ch.ramp_limits[-1], 12.0)
        self.assertLess(ch.ramp_idx, len(ch.ramp_limits))

    def test_live_silence_update_ends_chunk_sooner(self):
        ch, emitted, logs = make_chunker(silence=2.0)
        for _ in range(20):
            ch.push(SPEECH)
        for _ in range(15):
            ch.push(SILENCE)
        self.assertEqual(emitted, [])
        ch.update_config(silence=0.2)
        ch.push(SILENCE)
        self.assertEqual(len(emitted), 1)
        self.assertFalse(ch.in_speech)
        self.assertEqual(ch.silence, 0.2)

    def test_live_vad_floor_update(self):
        ch, emitted, logs = make_chunker()
        ch.update_config(threshold=0.02)
        self.assertEqual(ch.threshold, 0.02)

    def test_overlap_state_resize_clears_tail(self):
        st = OverlapState(3)
        st.commit(np.ones(5, dtype=np.float32), "hello")
        self.assertTrue(st.active)
        st.resize(3)
        self.assertTrue(st.active)
        st.resize(4)
        self.assertEqual(st.max_samples, 4)
        self.assertFalse(st.active)
        self.assertEqual(st.take(), (None, ""))
        st.commit(np.ones(6, dtype=np.float32), "ok")
        st.resize(0)
        self.assertEqual(st.max_samples, 0)
        self.assertFalse(st.active)


class OverlapStateTests(unittest.TestCase):
    def test_commit_take_pairs_audio_with_text_and_clears(self):
        st = OverlapState(4)
        self.assertEqual(st.take(), (None, ""))
        a = np.arange(10, dtype=np.float32)
        st.commit(a, " hello boundary ")
        self.assertTrue(st.active)
        tail, text = st.take()
        self.assertEqual(text, "hello boundary")
        np.testing.assert_array_equal(tail, a[-4:])
        self.assertFalse(st.active)
        self.assertEqual(st.take(), (None, ""))
        # committed tail is a snapshot; mutating source array must not alter saved copy
        st.commit(a, "again")
        a[:] = -1
        tail2, text2 = st.take()
        np.testing.assert_array_equal(tail2, np.array([6, 7, 8, 9], dtype=np.float32))
        self.assertEqual(text2, "again")

    def test_skip_clear_and_empty_commit_never_carry_tail(self):
        st = OverlapState(3)
        st.commit(np.ones(5, dtype=np.float32), "")
        self.assertFalse(st.active)
        self.assertEqual(st.take(), (None, ""))
        st.commit(np.ones(5, dtype=np.float32), "ok")
        st.clear()
        self.assertEqual(st.take(), (None, ""))
        st2 = OverlapState(0)
        st2.commit(np.ones(5, dtype=np.float32), "ok")
        self.assertEqual(st2.take(), (None, ""))


if __name__ == "__main__":
    unittest.main()
