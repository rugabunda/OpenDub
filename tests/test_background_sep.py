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


    def test_stem_streamer_aligned_pairs_one_call_per_hop(self):
        class FakeSep:
            def __init__(self):
                self.calls = 0

            def separate(self, window):
                self.calls += 1
                return window * 0.25, window * 0.75  # (vocals, bed) = ratio 1:3

        fs = FakeSep()
        st = bs.StemStreamer(fs)
        x = np.random.RandomState(7).randn(bs.HOP_16K * 4 + bs.SEG_16K).astype(np.float32) * 0.1
        pairs = st.feed(x)
        self.assertGreaterEqual(len(pairs), 3)
        self.assertEqual(fs.calls, len(pairs))  # one separation per emitted hop
        for bed_seg, voc_seg in pairs:
            self.assertEqual(len(bed_seg), bs.HOP_16K)
            self.assertEqual(len(voc_seg), bs.HOP_16K)
            np.testing.assert_allclose(bed_seg, 3.0 * voc_seg, atol=1e-5)
        st.reset()
        self.assertEqual(st.feed(np.zeros(100, dtype=np.float32)), [])

    def test_cuda_request_calls_preload_dlls_before_providers(self):
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.onnx"
            model.write_bytes(b"x")
            saved = sys.modules.get("onnxruntime")
            calls = {"preload": 0, "providers": 0}

            class FakeOrt:
                class SessionOptions:
                    def __init__(self):
                        self.intra_op_num_threads = 1
                        self.inter_op_num_threads = 1
                        self.graph_optimization_level = 0
                        self.log_severity_level = 0

                class GraphOptimizationLevel:
                    ORT_ENABLE_ALL = 99

                class _Sess:
                    def __init__(self, *a, **k):
                        pass

                    def run(self, outputs, feed):
                        n = len(feed["mix"].reshape(-1)) // 2
                        return [np.zeros((1, 4, 2, 1), dtype=np.float32)]

                    def get_providers(self):
                        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

                @staticmethod
                def preload_dlls():
                    calls["preload"] += 1
                    assert calls["providers"] == 0  # preload must run before provider query

                @staticmethod
                def get_available_providers():
                    calls["providers"] += 1
                    return ["CUDAExecutionProvider", "CPUExecutionProvider"]

                @staticmethod
                def InferenceSession(*a, **k):
                    return FakeOrt._Sess()

            sys.modules["onnxruntime"] = FakeOrt
            try:
                sep = bs.BackgroundSeparator(model, threads=1, device="cuda")
                self.assertEqual(sep.device, "cuda")
                self.assertEqual(calls["preload"], 1)
                self.assertEqual(calls["providers"], 1)
            finally:
                if saved is None:
                    sys.modules.pop("onnxruntime", None)
                else:
                    sys.modules["onnxruntime"] = saved


if __name__ == "__main__":
    unittest.main()
