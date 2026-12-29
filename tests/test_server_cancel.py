import importlib.machinery
import importlib.util
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load_opendub():
    loader = importlib.machinery.SourceFileLoader("opendub_cancel_test", str(ROOT / "opendub.pyw"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = mod
    loader.exec_module(mod)
    return mod


mod = _load_opendub()


class _FakeProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self.running = True
        self.returncode = None
        self._err_tail = []

    def poll(self):
        return None if self.running else self.returncode

    def terminate(self):
        self.running = False
        self.returncode = -15

    def wait(self, timeout=None):
        self.running = False
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.terminate()


class _SlowServer(mod._LlamaServer):
    PORT = 59999

    def __init__(self):
        super().__init__()
        self.healthy = False

    def HEALTH(self, timeout=1.5):
        return self.healthy

    def _args(self, ldir):
        return []


class ServerCancelTests(unittest.TestCase):
    def test_ensure_aborts_promptly_when_cancelled(self):
        fake = _FakeProc()
        old = (mod.find_llama_dir, mod._llama_popen, mod._kill_llama_server_on_port)
        try:
            mod.find_llama_dir = lambda: ROOT
            mod._llama_popen = lambda ldir, args, log: (fake, None)
            mod._kill_llama_server_on_port = lambda port: False
            srv = _SlowServer()
            logs = []
            t = threading.Thread(target=lambda: logs.append(srv.ensure(logs.append)), daemon=True)
            t.start()
            for _ in range(30):
                if fake.running:
                    break
                time.sleep(0.05)
            self.assertTrue(fake.running)
            self.assertTrue(srv.stop(logs.append, own_only=False))
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
            self.assertIs(logs[-1], False)
            self.assertTrue(any("cancelled" in str(x).lower() for x in logs))
            # A later start (after clear_cancel) can run again.
            fake2 = _FakeProc(4243)
            mod._llama_popen = lambda ldir, args, log: (fake2, None)
            srv2 = _SlowServer()
            srv2.clear_cancel()
            result = []
            done = threading.Event()

            def run():
                for _ in range(40):
                    if fake2.running:
                        srv2.healthy = True
                        break
                    time.sleep(0.03)
                result.append(srv2.ensure(lambda s: None))
                done.set()

            threading.Thread(target=run, daemon=True).start()
            self.assertTrue(done.wait(2.0))
            self.assertEqual(result, [True])
        finally:
            mod.find_llama_dir, mod._llama_popen, mod._kill_llama_server_on_port = old

    def test_ui_click_cancels_during_startup_and_sets_manual_stop(self):
        class DummyUI:
            def __init__(self):
                self._server_starting = True
                self._tts_manual_stop = False
                self.logs = []
                self.ui_q = queue.Queue()
                outer = self

                class _Srv:
                    def stop(self, log, own_only=False):
                        log("fake-stop")
                        outer._server_starting = False
                        return True

                self.server = _Srv()

            def _ui_log(self, s):
                self.logs.append(s)

            def _ensure_server(self):
                return True

        old_healthy = mod.tts_healthy
        try:
            mod.tts_healthy = lambda timeout=1.5: False
            ui = DummyUI()
            mod.OpenDubApp._server_btn_click(ui)
            for _ in range(50):
                if not ui._server_starting and not ui.ui_q.empty():
                    break
                time.sleep(0.05)
            self.assertIs(ui._tts_manual_stop, True)
            self.assertTrue(any("cancelling TTS server startup" in x for x in ui.logs))
            self.assertEqual(ui.ui_q.get_nowait(), ("server", False))
        finally:
            mod.tts_healthy = old_healthy

    def test_ui_click_starts_when_idle_and_clears_manual_stop(self):
        class DummyUI:
            _server_starting = False
            _tts_manual_stop = True
            ui_q = queue.Queue()

            def __init__(self):
                self.called = False

            def _ui_log(self, s):
                pass

            def _ensure_server(self):
                self.called = True
                return True

        old_healthy = mod.tts_healthy
        try:
            mod.tts_healthy = lambda timeout=1.5: False
            ui = DummyUI()
            mod.OpenDubApp._server_btn_click(ui)
            for _ in range(30):
                if ui.called:
                    break
                time.sleep(0.05)
            self.assertTrue(ui.called)
            self.assertIs(ui._tts_manual_stop, False)
        finally:
            mod.tts_healthy = old_healthy

    def test_stop_label_is_translated(self):
        from ui_i18n import _t, set_ui_lang
        set_ui_lang("es")
        try:
            self.assertEqual(_t("Stop TTS Server"), "Detener servidor TTS")
        finally:
            set_ui_lang("en")

    def test_info_body_markup_blocks(self):
        blocks = mod._info_body_blocks(
            "Intro line.\n\n## Optional larger builds:\n\n- 7B Q4_K_M: fast.\n- 30B-A3B: hybrid.")
        self.assertEqual(blocks, [
            ("text", "Intro line."), ("gap", ""), ("heading", "Optional larger builds:"),
            ("gap", ""), ("bullet", "7B Q4_K_M: fast."), ("bullet", "30B-A3B: hybrid."),
        ])


if __name__ == "__main__":
    unittest.main()
