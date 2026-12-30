import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audio_level import active_rms, tts_level_gain  # noqa: E402


class AudioLevelTests(unittest.TestCase):
    def test_active_rms_ignores_pauses(self):
        sr = 16000
        speech = np.full(sr, 0.1, dtype=np.float32)
        sil = np.full(sr * 2, 0.0001, dtype=np.float32)
        x = np.concatenate([sil, speech, sil])
        self.assertAlmostEqual(active_rms(x, sr), 0.1, places=3)

    def test_tts_gain_matches_quiet_source(self):
        sr = 16000
        src = np.full(sr, 0.0025, dtype=np.float32)       # ~-52 dBFS
        tts = np.full(48000, 0.08, dtype=np.float32)      # ~-22 dBFS
        gain, sr_rms, tts_rms = tts_level_gain(tts, src, 48000, sr)
        self.assertAlmostEqual(sr_rms, 0.0025, places=4)
        self.assertAlmostEqual(tts_rms, 0.08, places=3)
        self.assertAlmostEqual(gain, 0.0025 / 0.08, places=4)
        self.assertAlmostEqual(tts_rms * gain, sr_rms, places=5)

    def test_tts_gain_clamped_and_silence_fallback(self):
        gain, _, _ = tts_level_gain(np.full(48000, 1e-4, np.float32),
                                    np.full(16000, 0.1, np.float32), 48000, 16000)
        self.assertLessEqual(gain, 4.0)
        gain, _, _ = tts_level_gain(np.zeros(48000, np.float32),
                                    np.zeros(16000, np.float32), 48000, 16000)
        self.assertEqual(gain, 1.0)


if __name__ == "__main__":
    unittest.main()
