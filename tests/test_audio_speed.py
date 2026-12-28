import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audio_speed import (  # noqa: E402
    DEFAULT_SPEED, SPEED_MAX, SPEED_MIN, SPEED_STEP, clamp_playback_speed,
    pitch_preserve_speed,
)


class AudioSpeedTests(unittest.TestCase):
    def test_speed_bounds_and_steps(self):
        self.assertEqual(clamp_playback_speed(1.0), 1.0)
        self.assertEqual(clamp_playback_speed(0.5), SPEED_MIN)
        self.assertEqual(clamp_playback_speed(3.0), SPEED_MAX)
        self.assertEqual(clamp_playback_speed(1.03), 1.025)
        self.assertEqual(clamp_playback_speed(1.0625), 1.05)
        self.assertEqual(clamp_playback_speed("bad"), DEFAULT_SPEED)
        self.assertEqual(SPEED_STEP, 0.025)

    def test_speed_one_is_identical(self):
        x = np.sin(2 * np.pi * 440 * np.arange(48000, dtype=np.float32) / 48000).astype(np.float32)
        y = pitch_preserve_speed(x, 1.0, 48000)
        np.testing.assert_array_equal(y, x)

    def test_duration_and_pitch_preserved(self):
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        x = (0.4 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 1100 * t)).astype(np.float32)
        for speed in (1.025, 1.25, 1.5, 2.0):
            y = pitch_preserve_speed(x, speed, sr)
            self.assertEqual(len(y), int(round(len(x) / speed)))
            self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
            self.assertGreater(float(np.sqrt(np.mean(y ** 2))), 0.1)
            # FFT peak stays at the original frequencies (440 / 1100 Hz).
            n = min(len(y), sr)
            spec = np.abs(np.fft.rfft(y[:n] * np.hanning(n)))
            freqs = np.fft.rfftfreq(n, 1.0 / sr)
            peak1 = freqs[(spec > 0.4 * spec.max()) & (freqs < 700)]
            self.assertGreater(len(peak1), 0)
            self.assertLess(abs(float(np.median(peak1)) - 440.0), 25.0)

    def test_empty_and_short_inputs(self):
        empty = np.zeros(0, dtype=np.float32)
        self.assertEqual(pitch_preserve_speed(empty, 1.5).size, 0)
        short = np.ones(64, dtype=np.float32)
        self.assertEqual(pitch_preserve_speed(short, 1.5).size, int(round(64 / 1.5)))


if __name__ == "__main__":
    unittest.main()
