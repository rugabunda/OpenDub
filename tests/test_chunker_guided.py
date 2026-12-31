import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from chunker import _VadChunker  # noqa: E402
from speech_guide import SpeechGuide  # noqa: E402

SR = 16000
BLOCK = 320
QUIET_SPEECH = np.full(BLOCK, 0.0025, dtype=np.float32)   # ~-52 dBFS
SILENCE = np.zeros(BLOCK, dtype=np.float32)


def make_guided(guide, threshold=0.003, silence=0.6, maxseg=1.0, ramp=()):
    emitted, logs = [], []

    def emit(seg, max_cut, meta=None):
        emitted.append({"seg": np.array(seg, copy=True), "max_cut": bool(max_cut),
                        "meta": dict(meta or {})})

    ch = _VadChunker(threshold, silence, maxseg, 0.8, lambda _v: None, emit=emit,
                     log=logs.append, ramp=ramp, speech_guide=guide)
    return ch, emitted, logs


def publish_speech(guide, start_frame, nframes, speech=0.9, singing=0.05, music=0.05):
    probs = np.tile(np.array([speech, singing, music], dtype=np.float32), (nframes, 1))
    guide.publish(start_frame * 160, probs)


class GuidedChunkerTests(unittest.TestCase):
    def test_quiet_speech_legacy_floor_blocks_without_guide(self):
        emitted = []
        ch = _VadChunker(0.003, 0.6, 1.0, 0.8, lambda _v: None,
                         lambda seg, max_cut, meta=None: emitted.append(meta),
                         ramp=())
        for _ in range(250):       # 5 s of -52 dBFS speech, below legacy 0.003 floor
            ch.push(QUIET_SPEECH)
        self.assertEqual(emitted, [])
        self.assertFalse(ch.in_speech)

    def test_guided_quiet_speech_chunks_with_metadata(self):
        guide = SpeechGuide()
        publish_speech(guide, 0, 1000)
        ch, emitted, _ = make_guided(guide, maxseg=1.0)
        for _ in range(60):        # 1.2 s
            ch.push(QUIET_SPEECH)
        self.assertGreaterEqual(len(emitted), 1)
        item = emitted[0]
        meta = item["meta"]
        self.assertTrue(meta.get("guided"))
        self.assertAlmostEqual(meta["active_rms_dbfs"], -52.0, delta=0.6)
        self.assertEqual(meta["end_sample"] - meta["start_sample"], len(item["seg"]))
        self.assertGreater(meta.get("speech_frac", 0.0), 0.9)
        self.assertEqual(meta.get("guide_frames", 0), int(1.0 / 0.01))  # ~100 frames in 1 s
        self.assertAlmostEqual(meta["dur_s"], len(item["seg"]) / 16000.0, places=3)

    def test_guided_onset_preroll_recovers_audio_while_firered_catches_up(self):
        guide = SpeechGuide()
        ch, emitted, _ = make_guided(guide, maxseg=1.0)
        for _ in range(15):        # 0.3 s of quiet speech before FireRed frames exist
            ch.push(QUIET_SPEECH)
        publish_speech(guide, 0, 200)   # frame timeline now confirms speech from sample 0
        for _ in range(45):
            ch.push(QUIET_SPEECH)
        self.assertGreaterEqual(len(emitted), 1)
        meta = emitted[0]["meta"]
        self.assertTrue(meta.get("guided"))
        # Pre-roll keeps the true onset, not only the post-confirmation tail.
        self.assertEqual(meta["start_sample"], 0)
        self.assertGreaterEqual(len(emitted[0]["seg"]), int(0.9 * SR))

    def test_music_only_negative_not_segmented_as_speech(self):
        guide = SpeechGuide()
        probs = np.tile(np.array([0.02, 0.85, 0.95], dtype=np.float32), (600, 1))
        guide.publish(0, probs)
        ch, emitted, _ = make_guided(guide, maxseg=1.0)
        noise = np.full(BLOCK, 0.002, dtype=np.float32)  # quiet music bed above guided floor, below legacy floor
        for _ in range(250):
            ch.push(noise)
        self.assertEqual(emitted, [])

    def test_guided_silence_gap_still_cuts(self):
        guide = SpeechGuide()
        publish_speech(guide, 0, 2000)
        ch, emitted, _ = make_guided(guide, silence=0.3, maxseg=9.0)
        for _ in range(30):
            ch.push(QUIET_SPEECH)
        self.assertTrue(ch.in_speech)
        for _ in range(20):        # 0.4 s silence > 0.3 s gap
            ch.push(SILENCE)
        self.assertGreaterEqual(len(emitted), 1)
        self.assertFalse(ch.in_speech)


if __name__ == "__main__":
    unittest.main()
