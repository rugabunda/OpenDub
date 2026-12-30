import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from music_gate import (  # noqa: E402
    MusicGateDecision, MusicGateStream, kaldi_fbank_int16, DEFAULT_WINDOW_S, DEFAULT_HOP_S,
)


class _FakeGate:
    def __init__(self):
        self.windows = []
        self.state = "normal"

    def reset(self):
        self.state = "normal"

    def evaluate_window(self, win):
        self.windows.append((len(win), float(win[0]) if len(win) else 0.0))
        return {"state": self.state, "prev_state": self.state, "changed": False}


class MusicGateTests(unittest.TestCase):
    def test_music_hysteresis_and_speech_priority(self):
        d = MusicGateDecision()
        self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "normal")
        self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "normal")
        r = d.update(0.0, 0.0, 1.0)
        self.assertEqual(r["state"], "bypass")
        self.assertTrue(r["changed"])
        # plausible speech immediately wins over music
        r = d.update(0.30, 0.0, 1.0)
        self.assertEqual(r["state"], "dub")
        self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "dub")  # streak restarted, not bypass yet
        d.update(0.0, 0.0, 1.0)
        self.assertEqual(d.state, "dub")
        self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "bypass")
        # neutral must hold twice to leave bypass
        self.assertEqual(d.update(0.0, 0.0, 0.1)["state"], "bypass")
        self.assertEqual(d.update(0.0, 0.0, 0.1)["state"], "normal")

    def test_vocal_and_mixed_windows_do_not_bypass(self):
        d = MusicGateDecision()
        for _ in range(5):
            d.update(0.0, 0.40, 1.0)   # singing present -> not clear music
        self.assertEqual(d.state, "normal")
        for _ in range(5):
            d.update(0.20, 0.0, 1.0)   # too much speech -> not clear music
        self.assertEqual(d.state, "normal")
        for _ in range(5):
            d.update(0.50, 0.0, 0.0)   # speech
        self.assertEqual(d.state, "dub")

    def test_stream_cadence_and_arbitrary_block_sizes(self):
        gate = _FakeGate()
        stream = MusicGateStream(gate, window_s=DEFAULT_WINDOW_S, hop_s=DEFAULT_HOP_S)
        sr = 16000
        self.assertEqual(stream.feed(np.zeros(16000, dtype=np.float32)), [])  # 1.0s < 1.5s
        # remaining 1.6s in one block -> evaluations at 1.5,1.75,2.0,2.25,2.5s = 5
        r = stream.feed(np.full(int(1.6 * sr), 0.25, dtype=np.float32))
        self.assertEqual(len(r), 5)
        self.assertEqual([w[0] for w in gate.windows], [int(1.5 * sr)] * 5)
        self.assertAlmostEqual(gate.windows[-1][1], 0.25, places=6)
        self.assertEqual(len(stream.feed(np.zeros(2399, dtype=np.float32))), 0)
        self.assertEqual(len(stream.feed(np.zeros(1, dtype=np.float32))), 1)  # 2.75s boundary reached

    def test_fbank_shape_and_determinism(self):
        audio = (np.sin(np.arange(8000) * 0.05) * 16000).astype(np.int16)
        means = np.zeros(80, dtype=np.float32)
        istd = np.ones(80, dtype=np.float32)
        f1 = kaldi_fbank_int16(audio, means, istd)
        f2 = kaldi_fbank_int16(audio, means, istd)
        self.assertEqual(f1.shape, (1 + (8000 - 400) // 160, 80))
        self.assertTrue(np.isfinite(f1).all())
        np.testing.assert_array_equal(f1, f2)
        self.assertEqual(kaldi_fbank_int16(np.zeros(100, dtype=np.int16), means, istd).shape, (0, 80))


if __name__ == "__main__":
    unittest.main()
