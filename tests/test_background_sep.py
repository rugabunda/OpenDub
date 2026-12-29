import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import background_sep as bs  # noqa: E402


class _FakeOrtSession:
    def __init__(self):
        self.calls = 0

    def run(self, outputs, feed):
        self.calls += 1
        mix = feed["mix"]  # (1, 2, N)
        n = mix.shape[-1]
        stems = np.zeros((1, 4, 2, n), dtype=np.float32)
        stems[0, bs.VOCALS_ROW] = mix[0] * 0.25
        return [stems]


class BackgroundSeparatorTests(unittest.TestCase):
    def _make_sep(self):
        sep = object.__new__(bs.BackgroundSeparator)
        sep._sess = _FakeOrtSession()
        sep.device = "cpu"
        return sep

    def test_separate_returns_both_stems_from_one_run(self):
        sep = self._make_sep()
        x = np.linspace(-0.2, 0.2, bs.SEG_16K, dtype=np.float32)
        voc, inst = sep.separate(x)
        self.assertEqual(len(voc), len(x))
        self.assertEqual(len(inst), len(x))
        self.assertEqual(sep._sess.calls, 1)
        inst2 = sep.instrumental(x)
        self.assertEqual(sep._sess.calls, 2)  # one session run per instrumental() call, not two
        np.testing.assert_allclose(inst, inst2, atol=1e-6)
        # Instrumental = mix - 0.25*mix = 0.75*mix; vocals = 0.25*mix (up to 16k resampling).
        self.assertLess(float(np.mean(np.abs(inst - 3 * voc))), 1e-4)  # 0.75*mix == 3*(0.25*mix)

    def test_short_window_output_length_matches_input(self):
        sep = self._make_sep()
        x = np.zeros(50000, dtype=np.float32)
        voc, inst = sep.separate(x)
        self.assertEqual(len(voc), 50000)
        self.assertEqual(len(inst), 50000)


if __name__ == "__main__":
    unittest.main()
