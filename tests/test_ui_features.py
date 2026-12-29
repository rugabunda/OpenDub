import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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
        self.refreshed = 0
        self.txt = _FakeTxt()
        self._log_lock = threading.Lock()
        self._session_log = ["line1", "line2"]
        self.ui_q = queue.Queue()
        self._bg_gpu_install_state = "idle"

    def _ui_log(self, s):
        self.logs.append(s)

    def _save_cfg(self):
        self.saved += 1

    def _refresh_mt_manager(self):
        self.refreshed += 1

    def _start_bg_gpu_install(self):
        op_mod.OpenDubApp._start_bg_gpu_install(self)


def _fake_result(rc=0, out="", err=""):
    return SimpleNamespace(returncode=rc, stdout=out, stderr=err)


class UIFeaturesTests(unittest.TestCase):
    def test_clear_log_button_handler(self):
        d = _DummyApp()
        op_mod.OpenDubApp._on_clear_log(d)
        self.assertEqual(d.txt.calls, [
            ("configure", "normal"), ("delete", "1.0", "end"), ("configure", "disabled"),
        ])
        self.assertEqual(d._session_log, [])

    def test_background_device_toggle_cpu_and_ready_gpu(self):
        d = _DummyApp()
        old_avail = op_mod.background_cuda_available
        op_mod.background_cuda_available = lambda: True
        try:
            op_mod.OpenDubApp._on_background_device_toggle(d, True)
            self.assertEqual(d.cfg["keep_background_device"], "cuda")
            self.assertEqual(d.engine.cfg["keep_background_device"], "cuda")
            self.assertEqual(d.saved, 1)
            self.assertIn("GPU (CUDA)", d.logs[-1])
            op_mod.OpenDubApp._on_background_device_toggle(d, False)
            self.assertEqual(d.cfg["keep_background_device"], "cpu")
            self.assertEqual(d.engine.cfg["keep_background_device"], "cpu")
            self.assertEqual(d.logs[-1], "background voice remover device: CPU")
            self.assertEqual(d.saved, 2)
        finally:
            op_mod.background_cuda_available = old_avail

    def test_background_device_toggle_auto_installs_success(self):
        d = _DummyApp()
        saved_ort = sys.modules.pop("onnxruntime", None)
        done = threading.Event()
        old_avail, old_inst = op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu
        op_mod.background_cuda_available = lambda: False

        def fake_install(log=None):
            if callable(log):
                log("fake installing onnxruntime-gpu")
            done.set()
            return True, "onnxruntime-gpu installed (CUDAExecutionProvider available) — GPU ready"

        op_mod.install_onnxruntime_gpu = fake_install
        try:
            op_mod.OpenDubApp._on_background_device_toggle(d, True)
            self.assertTrue(d.logs and "installing onnxruntime-gpu automatically" in d.logs[0])
            self.assertTrue(done.wait(2.0))
            kind, val = d.ui_q.get(timeout=2.0)
            self.assertEqual(kind, "bg_gpu_install_done")
            self.assertTrue(val[0])
            op_mod.OpenDubApp._pump_one(d, kind, val)
            self.assertEqual(d._bg_gpu_install_state, "idle")
            self.assertEqual(d.cfg["keep_background_device"], "cuda")
            self.assertTrue(any("onnxruntime-gpu installed" in s for s in d.logs))
            self.assertTrue(any("device: GPU (CUDA)" in s for s in d.logs))
            self.assertGreaterEqual(d.refreshed, 2)
        finally:
            op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu = old_avail, old_inst
            sys.modules.pop("onnxruntime", None)
            if saved_ort is not None:
                sys.modules["onnxruntime"] = saved_ort

    def test_background_device_toggle_auto_install_failure_reverts_cpu(self):
        d = _DummyApp()
        saved_ort = sys.modules.pop("onnxruntime", None)
        done = threading.Event()
        old_avail, old_inst = op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu
        op_mod.background_cuda_available = lambda: False

        def fake_install(log=None):
            done.set()
            return False, "boom"

        op_mod.install_onnxruntime_gpu = fake_install
        try:
            op_mod.OpenDubApp._on_background_device_toggle(d, True)
            self.assertTrue(done.wait(2.0))
            kind, val = d.ui_q.get(timeout=2.0)
            self.assertEqual((kind, val[0], val[1]), ("bg_gpu_install_done", False, "boom"))
            op_mod.OpenDubApp._pump_one(d, kind, val)
            self.assertEqual(d._bg_gpu_install_state, "idle")
            self.assertEqual(d.cfg["keep_background_device"], "cpu")
            self.assertEqual(d.engine.cfg["keep_background_device"], "cpu")
            self.assertTrue(any("install failed: boom" in s for s in d.logs))
            self.assertTrue(any("CPU (GPU setup failed)" in s for s in d.logs))
        finally:
            op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu = old_avail, old_inst
            sys.modules.pop("onnxruntime", None)
            if saved_ort is not None:
                sys.modules["onnxruntime"] = saved_ort

    def test_background_device_toggle_refuses_when_ort_already_loaded(self):
        d = _DummyApp()
        saved_ort = sys.modules.get("onnxruntime")
        sys.modules["onnxruntime"] = object()
        old_avail, old_inst = op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu
        op_mod.background_cuda_available = lambda: False
        op_mod.install_onnxruntime_gpu = lambda log=None: (_ for _ in ()).throw(AssertionError("must not install"))
        try:
            op_mod.OpenDubApp._on_background_device_toggle(d, True)
            self.assertEqual(d.cfg["keep_background_device"], "cpu")
            self.assertEqual(d.engine.cfg["keep_background_device"], "cpu")
            self.assertTrue(any("already loaded in this session" in s for s in d.logs))
            self.assertTrue(d.ui_q.empty())
            self.assertGreaterEqual(d.refreshed, 1)
        finally:
            op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu = old_avail, old_inst
            sys.modules.pop("onnxruntime", None)
            if saved_ort is not None:
                sys.modules["onnxruntime"] = saved_ort

    def test_normalize_background_device(self):
        self.assertEqual(op_mod.normalize_background_device("CUDA"), "cuda")
        self.assertEqual(op_mod.normalize_background_device("gpu"), "cuda")
        self.assertEqual(op_mod.normalize_background_device("cpu"), "cpu")
        self.assertEqual(op_mod.normalize_background_device(None), "cpu")
        self.assertEqual(op_mod.normalize_background_device("bogus"), "cpu")

    def _mock_pip_flow(self, *, download_ok=True, install_ok=True, cuda_after=True):
        state = {"calls": [], "gpu": False}

        def fake_run(cmd, **kw):
            cmd = [str(c) for c in cmd]
            state["calls"].append(cmd)
            if "-c" in cmd:
                if state["gpu"] and cuda_after:
                    return _fake_result(0, "CUDAExecutionProvider,CPUExecutionProvider\n")
                return _fake_result(0, "AzureExecutionProvider,CPUExecutionProvider\n")
            if cmd[1:3] == ["-m", "pip"]:
                if "show" in cmd and "onnxruntime-gpu" in cmd:
                    return _fake_result(0 if state["gpu"] else 1, "Name: onnxruntime-gpu\n" if state["gpu"] else "")
                if "show" in cmd and "onnxruntime" in cmd:
                    return _fake_result(0, "Name: onnxruntime\n")
                if "download" in cmd:
                    if not download_ok:
                        return _fake_result(1, "", "network error")
                    dest = Path(cmd[cmd.index("--dest") + 1])
                    (dest / "onnxruntime_gpu-1.0.0-cp312-cp312-win_amd64.whl").write_bytes(b"wheel")
                    return _fake_result(0, "Saved wheel")
                if "uninstall" in cmd:
                    return _fake_result(0, "uninstalled")
                if "install" in cmd and "onnxruntime-gpu" in cmd:
                    if not install_ok:
                        return _fake_result(1, "", "install failed")
                    state["gpu"] = True
                    return _fake_result(0, "Successfully installed")
                if "install" in cmd and cmd[-1] == "onnxruntime":
                    return _fake_result(0, "restored cpu")
            return _fake_result(0, "")
        return state, fake_run

    def test_install_onnxruntime_gpu_success_and_cleanup(self):
        state, fake_run = self._mock_pip_flow()
        logs = []
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=logs.append, python_exe="py.exe", tmp_root=td)
            self.assertTrue(ok, msg)
            self.assertIn("CUDAExecutionProvider available", msg)
            self.assertEqual(list(Path(td).glob("ortgpu-*")), [])  # temp download dir cleaned
        pip_cmds = [c for c in state["calls"] if c[1:3] == ["-m", "pip"]]
        self.assertTrue(any("uninstall" in c for c in pip_cmds))
        self.assertTrue(any("install" in c and "--no-index" in c and "onnxruntime-gpu" in c for c in pip_cmds))
        self.assertTrue(any("downloading onnxruntime-gpu" in s for s in logs))
        self.assertTrue(any("ready (providers:" in s for s in logs))

    def test_install_onnxruntime_gpu_download_failure_keeps_cpu(self):
        state, fake_run = self._mock_pip_flow(download_ok=False)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe="py.exe", tmp_root=td)
            self.assertEqual(list(Path(td).glob("ortgpu-*")), [])
        self.assertFalse(ok)
        self.assertIn("pip download failed", msg)
        self.assertFalse(any("uninstall" in c for c in state["calls"]))
        self.assertFalse(any("--no-index" in c for c in state["calls"]))

    def test_install_onnxruntime_gpu_install_failure_restores_cpu(self):
        state, fake_run = self._mock_pip_flow(install_ok=False)
        logs = []
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=logs.append, python_exe="py.exe", tmp_root=td)
            self.assertEqual(list(Path(td).glob("ortgpu-*")), [])
        self.assertFalse(ok)
        self.assertIn("pip install onnxruntime-gpu failed", msg)
        self.assertTrue(any("restoring CPU onnxruntime" in s for s in logs))
        pip_installs = [c for c in state["calls"] if c[1:3] == ["-m", "pip"] and "install" in c]
        self.assertTrue(any(c[-1] == "onnxruntime" for c in pip_installs))

    def test_install_onnxruntime_gpu_installed_but_cuda_unavailable(self):
        state, fake_run = self._mock_pip_flow(cuda_after=False)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe="py.exe", tmp_root=td)
        self.assertFalse(ok)
        self.assertIn("CUDAExecutionProvider is unavailable", msg)
        self.assertIn("CPU fallback remains", msg)

    def test_probe_and_background_cuda_available(self):
        with mock.patch.object(op_mod.subprocess, "run",
                               return_value=_fake_result(0, "CPUExecutionProvider,CUDAExecutionProvider\n")):
            self.assertTrue(op_mod.background_cuda_available())
        with mock.patch.object(op_mod.subprocess, "run",
                               return_value=_fake_result(0, "CPUExecutionProvider\n")):
            self.assertFalse(op_mod.background_cuda_available())
        py = op_mod._app_python_exe()
        self.assertIsInstance(py, str)
        self.assertTrue(py.endswith("python.exe") or py.endswith("python"))

    def test_ui_strings_present_for_new_controls(self):
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('text=_t("Clear")', src)
        self.assertIn("_on_clear_log", src)
        self.assertIn("Use GPU", src)
        self.assertIn("93.8%", src)
        self.assertIn("Whisper medium", src)
        self.assertIn("install_onnxruntime_gpu", src)
        self.assertIn("installing onnxruntime-gpu", src)


if __name__ == "__main__":
    unittest.main()
