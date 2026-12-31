import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_stage2_stem_bus import _FakeDelaySep, _run_soak, _synth_source  # noqa: E402


class Stage2HarnessTests(unittest.TestCase):
    def test_fake_soak_zero_underruns_and_startup_reset(self):
        sep = _FakeDelaySep(2528)
        x = _synth_source(2.0)
        st = _run_soak(sep, x, 2528, 0.35, prefill_seconds=0.12, block_frames=960)
        self.assertEqual(st["mixer_underruns"], 0)
        self.assertEqual(st["dropped_blocks"], 0)
        self.assertEqual(st["discontinuities"], 0)
        self.assertEqual(st["separator_resets"], 1)
        self.assertEqual(st["render_errors"], 0)
        self.assertGreater(st["hops"], 10)
        self.assertLess(st["hop_ms_p95"], 10.0)


if __name__ == "__main__":
    unittest.main()
