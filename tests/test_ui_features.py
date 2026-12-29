import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_server_cancel import mod as op_mod  # noqa: E402


class _FakeTxt:
    def __init__(self):
        self.calls = []

    def configure(self, **kw):
        self.calls.append(("configure", kw.get("state")))

    def delete(self, a, b):
        self.calls.append(("delete", a, b))


class _DummyApp:
    def __init__(self):
        self.cfg = {}
        self.engine = SimpleNamespace(cfg={})
        self.logs = []
        self.saved = 0
        self.txt = _FakeTxt()
        self._log_lock = threading.Lock()
        self._session_log = ["line1", "line2"]

    def _ui_log(self, s):
        self.logs.append(s)

    def _save_cfg(self):
        self.saved += 1


class UIFeaturesTests(unittest.TestCase):
    def test_clear_log_button_handler(self):
        d = _DummyApp()
        op_mod.OpenDubApp._on_clear_log(d)
        self.assertEqual(d.txt.calls, [
            ("configure", "normal"), ("delete", "1.0", "end"), ("configure", "disabled"),
        ])
        self.assertEqual(d._session_log, [])

    def test_background_device_toggle_updates_cfg_and_live_engine(self):
        d = _DummyApp()
        op_mod.OpenDubApp._on_background_device_toggle(d, True)
        self.assertEqual(d.cfg["keep_background_device"], "cuda")
        self.assertEqual(d.engine.cfg["keep_background_device"], "cuda")
        self.assertEqual(d.saved, 1)
        self.assertIn("GPU", d.logs[-1])
        if not op_mod.background_cuda_available():
            self.assertIn("CPU fallback", d.logs[-1])
        op_mod.OpenDubApp._on_background_device_toggle(d, False)
        self.assertEqual(d.cfg["keep_background_device"], "cpu")
        self.assertEqual(d.engine.cfg["keep_background_device"], "cpu")
        self.assertEqual(d.logs[-1], "background voice remover device: CPU")
        self.assertEqual(d.saved, 2)
        self.assertIsInstance(op_mod.background_cuda_available(), bool)

    def test_normalize_background_device(self):
        self.assertEqual(op_mod.normalize_background_device("CUDA"), "cuda")
        self.assertEqual(op_mod.normalize_background_device("gpu"), "cuda")
        self.assertEqual(op_mod.normalize_background_device("cpu"), "cpu")
        self.assertEqual(op_mod.normalize_background_device(None), "cpu")
        self.assertEqual(op_mod.normalize_background_device("bogus"), "cpu")

    def test_ui_strings_present_for_new_controls(self):
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('text=_t("Clear")', src)
        self.assertIn("_on_clear_log", src)
        self.assertIn("Use GPU", src)
        self.assertIn("93.8%", src)
        self.assertIn("Whisper medium", src)
        self.assertIn("onnxruntime-gpu", src)


if __name__ == "__main__":
    unittest.main()
