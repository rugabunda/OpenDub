import json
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


def _layout(td: Path):
    base_site = td / "base_site"
    venv = td / "venv"
    site = venv / "Lib" / "site-packages"
    scripts = venv / "Scripts"
    for d in (base_site, site, scripts):
        d.mkdir(parents=True, exist_ok=True)
    py = scripts / "python.exe"
    py.write_bytes(b"")
    tmp_root = td / "tmp_work"
    tmp_root.mkdir()
    return base_site, venv, site, py, tmp_root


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

    def _mock_flow(self, td: Path, *, download_ok=True, install_ok=True, cuda_after=True,
                   already_local=False, already_cuda=False):
        base_site, venv, site, py, tmp_root = _layout(td)
        state = {
            "calls": [],
            "installed": already_local,
            "probe": {
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"] if (already_cuda or (already_local and False)) else ["AzureExecutionProvider", "CPUExecutionProvider"],
                "version": "1.32.0",
                "file": str((site if already_local else base_site) / "onnxruntime" / "__init__.py"),
                "error": "", "preload_error": "",
                "gpu_dist": "1.32.0" if already_local else "1.22.0",
                "gpu_dist_path": str(site if already_local else base_site),
                "cpu_dist": "1.32.0", "cpu_dist_path": str(base_site),
                "purelib": str(site),
            },
        }

        def fake_run(cmd, **kw):
            cmd = [str(c) for c in cmd]
            state["calls"].append(cmd)
            if "-c" in cmd:
                self.assertIn("preload_dlls", cmd[2])
                probe = dict(state["probe"])
                if state["installed"]:
                    probe["providers"] = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                                          if cuda_after else ["AzureExecutionProvider", "CPUExecutionProvider"])
                    probe["file"] = str(site / "onnxruntime" / "__init__.py")
                    probe["gpu_dist"] = "1.32.0"
                    probe["gpu_dist_path"] = str(site)
                return _fake_result(0, json.dumps(probe) + "\n")
            if cmd[1:3] == ["-m", "pip"]:
                if "download" in cmd:
                    if not download_ok:
                        return _fake_result(1, "", "network error")
                    dest = Path(cmd[cmd.index("--dest") + 1])
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / "onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl").write_bytes(b"wheel")
                    return _fake_result(0, "Saved wheel")
                if "install" in cmd and "onnxruntime-gpu" in cmd:
                    target = Path(cmd[cmd.index("--target") + 1])
                    (target / "onnxruntime").mkdir(parents=True, exist_ok=True)
                    (target / "onnxruntime" / "__init__.py").write_text("partial", encoding="utf-8")
                    if not install_ok:
                        return _fake_result(1, "", "install failed")
                    state["installed"] = True
                    return _fake_result(0, "Successfully installed onnxruntime-gpu")
            return _fake_result(0, "")
        return state, fake_run, py, site, base_site, tmp_root

    def test_install_onnxruntime_gpu_stale_base_conflict_reinstalls_to_venv(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, _base, tmp_root = self._mock_flow(Path(td))
            logs = []
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=logs.append, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertTrue(ok, msg)
            self.assertIn("CUDAExecutionProvider available", msg)
            pip_cmds = [c for c in state["calls"] if c[1:3] == ["-m", "pip"]]
            install_cmds = [c for c in pip_cmds if "install" in c]
            self.assertEqual(len(install_cmds), 1)
            cmd = install_cmds[0]
            self.assertIn("--target", cmd)
            self.assertEqual(cmd[cmd.index("--target") + 1], str(site))
            self.assertIn("--no-index", cmd)
            self.assertIn("--no-deps", cmd)
            self.assertTrue(any("downloading onnxruntime-gpu" in s for s in logs))
            self.assertTrue(any("onnxruntime-gpu 1.32.0 ready" in s for s in logs))
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])

    def test_install_onnxruntime_gpu_download_failure_no_install(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, _base, tmp_root = self._mock_flow(Path(td), download_ok=False)
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("pip download failed", msg)
            self.assertFalse((site / "onnxruntime").exists())
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])
            self.assertFalse(any("--target" in c for c in state["calls"]))

    def test_install_onnxruntime_gpu_install_failure_rolls_back_new_files(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, _base, tmp_root = self._mock_flow(Path(td), install_ok=False)
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("pip install onnxruntime-gpu failed", msg)
            self.assertFalse((site / "onnxruntime").exists())  # rolled back partial shadow package
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])

    def test_install_onnxruntime_gpu_local_but_cuda_unavailable_does_not_redownload(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, _base, tmp_root = self._mock_flow(
                Path(td), already_local=True, cuda_after=False)
            state["probe"]["preload_error"] = "CUDA driver missing"
            state["probe"]["providers"] = ["AzureExecutionProvider", "CPUExecutionProvider"]
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("installed in the app environment", msg)
            self.assertIn("CUDAExecutionProvider is unavailable", msg)
            self.assertIn("CPU fallback remains", msg)
            self.assertFalse(any(c[1:3] == ["-m", "pip"] for c in state["calls"]))  # no pip download/install
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])

    def test_probe_and_background_cuda_available(self):
        info = {"providers": ["CPUExecutionProvider", "CUDAExecutionProvider"], "version": "1.32.0",
                "file": "x", "gpu_dist": "1.32.0", "gpu_dist_path": "y", "purelib": "y"}
        with mock.patch.object(op_mod.subprocess, "run",
                               return_value=_fake_result(0, json.dumps(info) + "\n")) as m:
            self.assertTrue(op_mod.background_cuda_available())
            self.assertIn("preload_dlls", m.call_args[0][0][2])
        info2 = dict(info, providers=["AzureExecutionProvider", "CPUExecutionProvider"])
        with mock.patch.object(op_mod.subprocess, "run",
                               return_value=_fake_result(0, json.dumps(info2) + "\n")):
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
        self.assertIn("preload_dlls", src)
        bgsep = (ROOT / "scripts" / "background_sep.py").read_text(encoding="utf-8")
        self.assertIn("preload_dlls", bgsep)


if __name__ == "__main__":
    unittest.main()
