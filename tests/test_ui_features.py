import inspect
import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_server_cancel import mod as op_mod  # noqa: E402


class _FakeTxt:
    def __init__(self):
        self.calls = []
        self.content = ""

    def configure(self, **kw):
        self.calls.append(("configure", kw.get("state")))

    def delete(self, a, b):
        self.calls.append(("delete", a, b))
        self.content = ""

    def insert(self, index, text):
        self.content += text

    def see(self, index):
        pass

    def yview(self, *args):
        return (0.0, 1.0)

    def index(self, spec):
        return "1.0"


class _DummyApp:
    def __init__(self):
        self.cfg = {}
        self.engine = None
        self.logs = []
        self.saved = 0
        self.refreshed = 0
        self.txt = _FakeTxt()
        self._log_lock = threading.Lock()
        self._session_log = ["line1", "line2"]
        self.ui_q = queue.Queue()
        self._bg_gpu_install_state = "idle"
        self.dialog_ok = True

    def _ui_log(self, s):
        self.logs.append(s)

    def _save_cfg(self):
        self.saved += 1

    def _refresh_mt_manager(self):
        self.refreshed += 1

    def _dialog(self, *a, **k):
        return self.dialog_ok

    def _start_bg_gpu_install(self):
        op_mod.OpenDubApp._start_bg_gpu_install(self)

    def _bg_gpu_compatible(self):
        return True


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
    def test_mt_same_lang_bypass_checkbox_updates_engine_and_clears_on_off(self):
        cleared = []
        d = SimpleNamespace(
            cfg={"mt_same_lang_bypass": "bypass"},
            engine=SimpleNamespace(cfg={"mt_same_lang_bypass": "bypass"},
                                   clear_mt_bypass=lambda: cleared.append(1)),
            logs=[], saved=0,
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )

        def choose(on):
            d.v_mt_same_lang_bypass = SimpleNamespace(get=lambda: on)
            op_mod.OpenDubApp._on_mt_same_lang_bypass_toggle(d)

        choose(False)
        self.assertEqual(d.cfg["mt_same_lang_bypass"], "off")
        self.assertEqual(d.engine.cfg["mt_same_lang_bypass"], "off")
        self.assertEqual(cleared, [1])
        choose(True)
        self.assertEqual(d.cfg["mt_same_lang_bypass"], "bypass")
        self.assertEqual(d.engine.cfg["mt_same_lang_bypass"], "bypass")
        self.assertEqual(cleared, [1])
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("bypass transcript |", src)
        self.assertIn("chk_mt_same_lang_bypass", src)
        self.assertNotIn("cb_mt_same_lang_bypass", src)

    def test_mt_bypass_mutes_background_bed_player(self):
        import threading
        eng = object.__new__(op_mod.DubEngine)
        eng.cfg = {"keep_background": True}
        eng._target = {"mode": "app"}
        eng._mt_bypass_ev = threading.Event()
        self.assertTrue(op_mod.DubEngine._bed_active(eng))
        eng._mt_bypass_ev.set()
        self.assertFalse(op_mod.DubEngine._bed_active(eng))
        eng._mt_bypass_ev.clear()
        self.assertTrue(op_mod.DubEngine._bed_active(eng))

    def test_music_gate_also_mutes_bed_and_keeps_combined_bypass(self):
        import threading
        eng = object.__new__(op_mod.DubEngine)
        eng.cfg = {"keep_background": True}
        eng._target = {"mode": "app"}
        eng._mt_bypass_ev = threading.Event()
        eng._music_gate_ev = threading.Event()
        self.assertTrue(op_mod.DubEngine._bed_active(eng))
        eng._music_gate_ev.set()
        self.assertFalse(op_mod.DubEngine._bed_active(eng))
        self.assertTrue(op_mod.DubEngine.audio_bypass_active(eng))
        eng._mt_bypass_ev.set()
        eng._music_gate_ev.clear()
        self.assertTrue(op_mod.DubEngine.audio_bypass_active(eng))  # same-language bypass still active
        eng._mt_bypass_ev.clear()
        self.assertFalse(op_mod.DubEngine.audio_bypass_active(eng))
        self.assertTrue(op_mod.DubEngine._bed_active(eng))

    def test_passthrough_gain_uses_bg_volume_only_for_music_layer(self):
        import threading
        eng = object.__new__(op_mod.DubEngine)
        eng._mt_bypass_ev = threading.Event()
        eng._music_gate_ev = threading.Event()
        eng.bed_volume = 0.35
        self.assertEqual(op_mod.DubEngine._passthrough_gain(eng), 1.0)
        eng._music_gate_ev.set()
        self.assertAlmostEqual(op_mod.DubEngine._passthrough_gain(eng), 0.35)
        eng.bed_volume = 0.0
        self.assertEqual(op_mod.DubEngine._passthrough_gain(eng), 0.0)
        eng.bed_volume = 0.8
        eng._mt_bypass_ev.set()       # same-language bypass plays full original programme
        self.assertEqual(op_mod.DubEngine._passthrough_gain(eng), 1.0)

    def test_setup_background_note_below_row_and_wrapped(self):
        src = inspect.getsource(op_mod.OpenDubApp._refresh_mt_manager)
        self.assertIn("tk.Label(row_frame, text=bg_note", src)
        self.assertIn("wraplength=600", src)
        self.assertNotIn('Label(inner, text="GPU Demucs needs ~8.4 GB free VRAM', src)

    def test_bed_segment_freshness_trim_and_stale_drop(self):
        bed = np.arange(10, dtype=np.float32)
        # stale segment entirely before handoff -> None
        self.assertIsNone(op_mod.DubEngine._bed_segment_fresh((bed, 100, 110), 110))
        self.assertIsNone(op_mod.DubEngine._bed_segment_fresh((bed, 100, 110), 115))
        # crossing segment trimmed to the handoff sample (105)
        trimmed = op_mod.DubEngine._bed_segment_fresh((bed, 100, 110), 105)
        np.testing.assert_array_equal(trimmed, bed[5:])
        # fresh segment unchanged; legacy raw array unchanged
        np.testing.assert_array_equal(op_mod.DubEngine._bed_segment_fresh((bed, 110, 120), 105), bed)
        np.testing.assert_array_equal(op_mod.DubEngine._bed_segment_fresh(bed, 105), bed)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("self.bed_q.put((s, src_start, src_end))", src)
        self.assertIn("fresh_after = int(self._bg_captured_total)", src)
        self.assertIn("bed_fade = ExponentialGainRamp(1.5)", src)
        self.assertIn("fresh Demucs bed ready — crossfading 1.5 s", src)
        self.assertIn("def _begin_music_handoff", src)

    def test_raw_bypass_toggle_app_mode_gate_and_engine_gain(self):
        class _W:
            def __init__(self):
                self.last = None
            def state(self, spec):
                self.last = tuple(spec)

        class _V:
            def __init__(self, v):
                self.v = v
            def get(self):
                return self.v
            def set(self, v):
                self.v = v

        calls = []
        d = SimpleNamespace(
            cfg={"raw_bypass": False},
            engine=SimpleNamespace(set_raw_bypass=lambda on: calls.append(bool(on))),
            logs=[], saved=0, v_mode=_V("app"), chk_raw_bypass=_W(),
            v_raw_bypass=_V(True),
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )
        op_mod.OpenDubApp._on_raw_bypass_toggle(d)
        self.assertTrue(d.cfg["raw_bypass"])
        self.assertEqual(calls, [True])
        self.assertIn("original audio", d.logs[-1])
        d.v_raw_bypass.set(False)
        op_mod.OpenDubApp._on_raw_bypass_toggle(d)
        self.assertFalse(d.cfg["raw_bypass"])
        self.assertEqual(calls, [True, False])
        self.assertIn("normal dubbing resumed", d.logs[-1])
        # Non-App capture modes disable/clear bypass.
        d.v_mode.set("loopback")
        d.v_raw_bypass.set(True)
        op_mod.OpenDubApp._on_raw_bypass_toggle(d)
        self.assertFalse(d.v_raw_bypass.get())
        self.assertFalse(d.cfg["raw_bypass"])
        self.assertEqual(calls, [True, False])
        op_mod.OpenDubApp._update_raw_bypass_ui(d)
        self.assertEqual(d.chk_raw_bypass.last, ("disabled",))
        d.v_mode.set("app")
        op_mod.OpenDubApp._update_raw_bypass_ui(d)
        self.assertEqual(d.chk_raw_bypass.last, ("!disabled",))

        # Engine gain: raw bypass plays selected-app audio at Vol %, ignoring Bg/music gate.
        eng = op_mod.DubEngine.__new__(op_mod.DubEngine)
        eng.cfg = {}
        eng._raw_bypass_ev = threading.Event()
        eng._mt_bypass_ev = threading.Event()
        eng._music_gate_ev = threading.Event()
        eng.volume = 0.42
        eng.bed_volume = 0.5
        routes = []
        eng._apply_bypass_audio_route = lambda active: routes.append(bool(active))
        eng._raw_bypass_ev.set()
        self.assertTrue(op_mod.DubEngine.raw_bypass_active(eng))
        self.assertTrue(op_mod.DubEngine.audio_bypass_active(eng))
        self.assertAlmostEqual(op_mod.DubEngine._passthrough_gain(eng), 0.42)
        eng._mt_bypass_ev.set()
        op_mod.DubEngine.set_raw_bypass(eng, True)
        self.assertFalse(op_mod.DubEngine.mt_bypass_active(eng))
        self.assertFalse(op_mod.DubEngine.set_raw_bypass(eng, False))
        self.assertEqual(routes[-1], False)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('byrow.grid(row=1, column=0', src)
        self.assertIn('recrow.grid(row=2, column=0', src)
        # Raw Bypass only mutes the player; it must not discard chunks in the worker.
        worker_src = src[src.index("def _worker(self):"):src.index("    def _bed_active")]
        self.assertNotIn("if self.raw_bypass_active():", worker_src)
        self.assertIn("if self.raw_bypass_active() or self.mt_bypass_active():", src)

    def test_source_label_speech_veto_retry(self):
        import time as _time
        eng = op_mod.DubEngine.__new__(op_mod.DubEngine)
        eng._gate_last_speech_frac = 1.0
        eng._gate_last_t = _time.monotonic()
        self.assertTrue(op_mod.DubEngine._recent_gate_speech(eng))
        eng._gate_last_speech_frac = 0.10
        self.assertFalse(op_mod.DubEngine._recent_gate_speech(eng))
        eng._gate_last_speech_frac = 1.0
        eng._gate_last_t = _time.monotonic() - 5.0
        self.assertFalse(op_mod.DubEngine._recent_gate_speech(eng))
        # Exact segment speech-overlap veto: guide fraction wins, metadata fraction next,
        # legacy recent-window fallback only when neither exists.
        self.assertTrue(op_mod.DubEngine._segment_has_speech(eng, None, 0.60))
        self.assertFalse(op_mod.DubEngine._segment_has_speech(eng, None, 0.10))
        self.assertTrue(op_mod.DubEngine._segment_has_speech(eng, {"speech_frac": 0.50}, None))
        self.assertFalse(op_mod.DubEngine._segment_has_speech(eng, {"speech_frac": 0.05}, None))
        eng._gate_last_t = _time.monotonic()
        self.assertTrue(op_mod.DubEngine._segment_has_speech(eng, None, None))
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("source_label_kind(text) and self._segment_has_speech(seg_meta, seg_speech_frac)", src)
        self.assertIn("no-VAD retry recovered speech", src)
        self.assertIn("self._gate_last_speech_frac = speech_frac", src)
        self.assertIn("def _segment_has_speech", src)

    def test_music_handoff_hold_timeout_and_layer_gain(self):
        eng = op_mod.DubEngine.__new__(op_mod.DubEngine)
        eng.cfg = {"music_passthrough": True, "keep_background": True}
        eng._target = {"mode": "app", "pid": 1}
        eng._raw_bypass_ev = threading.Event()
        eng._mt_bypass_ev = threading.Event()
        eng._music_gate_ev = threading.Event()
        eng._music_handoff_ev = threading.Event()
        eng._bg_ready_ev = threading.Event()
        eng._music_handoff_deadline = 0.0
        eng.bed_volume = 0.5
        eng.volume = 0.37
        logs = []
        eng.log = logs.append
        # Bed not ready yet -> no hold.
        self.assertFalse(op_mod.DubEngine._begin_music_handoff(eng))
        eng._bg_ready_ev.set()
        self.assertTrue(op_mod.DubEngine._begin_music_handoff(eng))
        self.assertTrue(op_mod.DubEngine.music_handoff_active(eng))
        self.assertTrue(op_mod.DubEngine.music_layer_active(eng))
        self.assertAlmostEqual(op_mod.DubEngine._passthrough_gain(eng), 0.5)
        # Fresh bed start clears hold and logs crossfade.
        op_mod.DubEngine._finish_music_handoff(eng, "fresh Demucs bed ready — crossfading 1.5 s")
        self.assertFalse(op_mod.DubEngine.music_handoff_active(eng))
        self.assertIn("crossfading 1.5 s", logs[-1])
        # Timeout releases the hold too.
        self.assertTrue(op_mod.DubEngine._begin_music_handoff(eng))
        eng._music_handoff_deadline = 0.0
        self.assertFalse(op_mod.DubEngine.music_handoff_active(eng))
        self.assertFalse(eng._music_handoff_ev.is_set())

    def test_record_mode_handler_and_loopback_matching(self):
        class Rec:
            def __init__(self):
                self.calls = []

            def stop(self, reason):
                self.calls.append(("stop", reason))

            def reset(self):
                self.calls.append(("reset",))

            def start(self, **kw):
                self.calls.append(("start", kw.get("label"), kw.get("include_preroll")))
                return {"ok": True, "pending": True, "path": ""}

        d = SimpleNamespace(
            cfg={"record_mode": "off"}, engine=None,
            _record_mode_disp_to_key={"Record off": "off", "Record output": "output", "What you Hear": "hear"},
            _output_recorder=Rec(), logs=[], saved=0,
            _recording_meta=lambda c: {},
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )

        d._record_mode_ui_key = lambda: d._record_mode_disp_to_key.get(d.v_record_mode.get(), "off")

        def choose(mode_disp):
            d.v_record_mode = SimpleNamespace(get=lambda: mode_disp)
            op_mod.OpenDubApp._on_record_mode_change(d)

        choose("What you Hear")
        self.assertEqual(d.cfg["record_mode"], "hear")
        self.assertTrue(d.cfg["record_output"])
        self.assertIn("what you hear: on", d.logs[-1])
        choose("Record off")
        self.assertEqual(d.cfg["record_mode"], "off")
        self.assertFalse(d.cfg["record_output"])

        class _P:
            def get_loopback_device_info_generator(self):
                return [{"name": "Other [Loopback]", "index": 1},
                        {"name": "Speakers (Realtek(R) Audio) [Loopback]", "index": 7}]

        lb = op_mod.DubEngine._find_output_loopback(_P(), {"name": "Speakers (Realtek(R) Audio)"})
        self.assertEqual(lb["index"], 7)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("def _hear_capture_worker", src)
        self.assertIn('record_mode") == "hear"', src)
        self.assertIn("what you hear: capturing output loopback", src)
        self.assertIn("recrow = ttk.Frame(leftbar)", src)
        self.assertIn('self._info_btn(recrow, *INFO_TIPS["recordmode"]).pack(side="left"', src)

    def test_what_you_hear_starts_on_start_click_and_survives_engine_start(self):
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("def _start_early_hear", src)
        self.assertIn("def _early_hear_worker", src)
        self.assertIn("def _stop_early_hear", src)
        self.assertIn("recording current output now (pre-dub source included)", src)
        i_toggle_early = src.index("self._start_early_hear(cfg)")
        i_engine_thread = src.index("threading.Thread(target=self._start_engine", i_toggle_early)
        self.assertLess(i_toggle_early, i_engine_thread)
        self.assertIn("keep_hear = False", src)
        self.assertIn("self.recorder.is_active() or self.recorder.is_pending()", src)
        self.assertIn("hand the already-running What you Hear stream to DubEngine", src)
        # raw/same-language bypass never stops the recorder; loopback captures it in the same file.
        self.assertIn("def _on_raw_bypass_toggle", src)
        self.assertIn("self._output_recorder.feed(x, sr)", src)
        self.assertIn("self._output_recorder.feed(x, sr)", src)

    def test_music_gate_component_in_setup_inventory(self):
        old_m, old_c = op_mod.MUSIC_GATE_MODEL, op_mod.MUSIC_GATE_CMVN
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                op_mod.MUSIC_GATE_MODEL = root / "fireredvad_aed.onnx"
                op_mod.MUSIC_GATE_CMVN = root / "firered_cmvn.ark"
                self.assertFalse(op_mod.music_gate_models_ok())
                st = op_mod.components_status("large-v3")
                self.assertIn("music_gate", st)
                self.assertFalse(st["music_gate"])
                with open(op_mod.MUSIC_GATE_MODEL, "wb") as f:
                    f.truncate(op_mod.MUSIC_GATE_MODEL_SIZE)
                self.assertFalse(op_mod.music_gate_models_ok())
                with open(op_mod.MUSIC_GATE_CMVN, "wb") as f:
                    f.truncate(op_mod.MUSIC_GATE_CMVN_SIZE)
                self.assertTrue(op_mod.music_gate_models_ok())
                self.assertTrue(op_mod.components_status("large-v3")["music_gate"])
                fake = SimpleNamespace(v_model=SimpleNamespace(get=lambda: "large-v3"))
                targets = op_mod.OpenDubApp._component_delete_targets(fake, "music_gate")
                self.assertEqual([Path(x) for x in targets],
                                 [op_mod.MUSIC_GATE_MODEL, op_mod.MUSIC_GATE_CMVN])
                logs = []
                self.assertTrue(op_mod.download_component("music_gate", "large-v3", logs.append))
                self.assertEqual(logs, [])
        finally:
            op_mod.MUSIC_GATE_MODEL, op_mod.MUSIC_GATE_CMVN = old_m, old_c
        src = inspect.getsource(op_mod.OpenDubApp._refresh_mt_manager)
        self.assertIn("FireRedVAD AED music/speech detector", src)
        self.assertIn('"music_gate"', src)

    def test_audio_buffers_and_gil_switch_tuned_for_chunk_jitter(self):
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("AUDIO_OUTPUT_BUFFER_FRAMES = 4096", src)
        self.assertIn("frames_per_buffer=AUDIO_OUTPUT_BUFFER_FRAMES", src)
        self.assertIn("sys.setswitchinterval(0.001)", src)

    def test_harmochrono_component_in_setup_inventory(self):
        old_cache, old_pkg = op_mod.HARMOCRONO_CACHE_DIR, op_mod.harmochrono_package_ok
        try:
            with tempfile.TemporaryDirectory() as td:
                cache = Path(td) / "harmochrono-hf"
                snap = cache / "models--VoVanPhuc--HarmoChrono" / "snapshots" / "rev1"
                op_mod.HARMOCRONO_CACHE_DIR = cache
                op_mod.harmochrono_package_ok = lambda: True
                self.assertFalse(op_mod.harmochrono_weights_ok())
                self.assertFalse(op_mod.components_status("large-v3")["harmochrono"])
                for rel in op_mod.HARMOCRONO_MODEL_FILES:
                    p = snap / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"abc")
                self.assertTrue(op_mod.harmochrono_weights_ok())
                self.assertTrue(op_mod.components_status("large-v3")["harmochrono"])
                fake = SimpleNamespace(v_model=SimpleNamespace(get=lambda: "large-v3"))
                targets = op_mod.OpenDubApp._component_delete_targets(fake, "harmochrono")
                self.assertEqual([Path(x) for x in targets],
                                 [cache / "models--VoVanPhuc--HarmoChrono"])
                logs = []
                self.assertTrue(op_mod.download_component("harmochrono", "large-v3", logs.append))
                self.assertEqual(logs, [])
                op_mod.harmochrono_package_ok = lambda: False
                self.assertFalse(op_mod.harmochrono_ready())
                st = op_mod.components_status("large-v3")
                self.assertFalse(st["harmochrono"])
        finally:
            op_mod.HARMOCRONO_CACHE_DIR, op_mod.harmochrono_package_ok = old_cache, old_pkg
        src = inspect.getsource(op_mod.OpenDubApp._refresh_mt_manager)
        self.assertIn("Background voice remover:", src)
        self.assertIn("HarmoChrono (default)", src)
        self.assertIn("Demucs", src)
        self.assertIn('component_key = ("harmochrono" if bg_backend_harmo else "background")', src)
        self.assertIn('"Install" if component_key == "harmochrono" else "Download"', src)
        self.assertIn("CC-BY-NC-SA-4.0", src)
        whole = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("def _ensure_optional_model", whole)
        self.assertIn("def _on_bg_backend_select", whole)
        self.assertIn("def _update_bg_backend_ui", whole)
        self.assertNotIn("v_harmochrono_bed", whole)
        self.assertNotIn("def _on_harmochrono_bed_toggle", whole)

    def test_after_music_toggle_tied_to_ramp_up(self):
        class _W:
            def __init__(self):
                self.last = None
            def state(self, spec):
                self.last = tuple(spec)

        d = SimpleNamespace(
            cfg={"ramp_up": True, "ramp_up_after_music": True},
            engine=SimpleNamespace(cfg={}, set_ramp_after_music=lambda on: d.engine.cfg.update(
                ramp_up_after_music=bool(on))),
            logs=[], saved=0,
            chk_ramp_after_music=_W(),
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )
        d._update_chunk_ramp_ui = lambda: op_mod.OpenDubApp._update_chunk_ramp_ui(d)
        d.v_ramp_up = SimpleNamespace(get=lambda: True)
        d.v_ramp_after_music = SimpleNamespace(get=lambda: False)
        op_mod.OpenDubApp._on_ramp_after_music_toggle(d)
        self.assertFalse(d.cfg["ramp_up_after_music"])
        self.assertFalse(d.engine.cfg["ramp_up_after_music"])
        d.v_ramp_after_music = SimpleNamespace(get=lambda: True)
        op_mod.OpenDubApp._on_ramp_after_music_toggle(d)
        self.assertTrue(d.cfg["ramp_up_after_music"])
        self.assertTrue(d.engine.cfg["ramp_up_after_music"])
        self.assertIn("chunk ramp after music: on", d.logs[-1])
        d.v_ramp_up = SimpleNamespace(get=lambda: False)
        op_mod.OpenDubApp._update_chunk_ramp_ui(d)
        self.assertEqual(d.chk_ramp_after_music.last, ("disabled",))
        op_mod.OpenDubApp._on_ramp_up_toggle(d)
        self.assertFalse(d.cfg["ramp_up"])
        self.assertEqual(d.chk_ramp_after_music.last, ("disabled",))
        d.v_ramp_up = SimpleNamespace(get=lambda: True)
        op_mod.OpenDubApp._on_ramp_up_toggle(d)
        self.assertEqual(d.chk_ramp_after_music.last, ("!disabled",))

    def test_music_ramp_handlers_update_cfg_and_engine(self):
        d = SimpleNamespace(
            cfg={"music_ramp_enabled": False, "music_ramp_start_percent": 10,
                 "music_ramp_hold_seconds": 15.0},
            engine=SimpleNamespace(cfg={}), logs=[], saved=0,
            lbl_music_ramp_start=SimpleNamespace(config=lambda **kw: setattr(d, "lbl", kw.get("text"))),
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )
        d.v_music_ramp = SimpleNamespace(get=lambda: True)
        op_mod.OpenDubApp._on_music_ramp_toggle(d)
        self.assertTrue(d.cfg["music_ramp_enabled"])
        self.assertTrue(d.engine.cfg["music_ramp_enabled"])
        self.assertIn("holds 15 s", d.logs[-1])
        d.v_music_ramp_start = SimpleNamespace(get=lambda: 37.6)
        op_mod.OpenDubApp._on_music_ramp_start_change(d)
        self.assertEqual(d.cfg["music_ramp_start_percent"], 38)
        self.assertEqual(d.engine.cfg["music_ramp_start_percent"], 38)
        self.assertEqual(d.lbl, "38%")

        class _SV:
            def __init__(self, s):
                self.s = s

            def get(self):
                return self.s

            def set(self, s):
                self.s = s

        d.v_music_ramp_hold = _SV("2.5")
        op_mod.OpenDubApp._on_music_ramp_hold_change(d)
        self.assertEqual(d.cfg["music_ramp_hold_seconds"], 2.5)
        self.assertEqual(d.engine.cfg["music_ramp_hold_seconds"], 2.5)
        d.v_music_ramp_hold = _SV("999")
        op_mod.OpenDubApp._on_music_ramp_hold_change(d)
        self.assertEqual(d.cfg["music_ramp_hold_seconds"], 120.0)
        self.assertEqual(d.v_music_ramp_hold.get(), "120")
        d.v_music_ramp_seconds = _SV("2.5")
        op_mod.OpenDubApp._on_music_ramp_seconds_change(d)
        self.assertEqual(d.cfg["music_ramp_seconds"], 2.5)
        self.assertEqual(d.engine.cfg["music_ramp_seconds"], 2.5)
        self.assertEqual(d.v_music_ramp_seconds.get(), "2.5")
        d.v_music_ramp_seconds = _SV("99")
        op_mod.OpenDubApp._on_music_ramp_seconds_change(d)
        self.assertEqual(d.cfg["music_ramp_seconds"], 8.0)
        self.assertEqual(d.v_music_ramp_seconds.get(), "8")
        d.v_music_ramp_seconds = _SV("0.01")
        op_mod.OpenDubApp._on_music_ramp_seconds_change(d)
        self.assertEqual(d.cfg["music_ramp_seconds"], 0.1)
        self.assertEqual(d.v_music_ramp_seconds.get(), "0.1")

    def test_music_ramp_requires_passthrough_and_restores_preference(self):
        class _W:
            def __init__(self):
                self.states = []
            def state(self, spec):
                self.states.append(tuple(spec))

        class _Var:
            def __init__(self, value):
                self.value = value
            def get(self):
                return self.value
            def set(self, value):
                self.value = value

        d = SimpleNamespace(
            cfg={"music_passthrough": False, "music_ramp_enabled": True,
                 "harmochrono_bed": False,
                 "music_ramp_start_percent": 10, "music_ramp_hold_seconds": 15.0},
            engine=SimpleNamespace(cfg={}, set_music_passthrough=lambda on: None),
            logs=[], saved=0, _music_ramp_pref=True,
            v_music_passthrough=_Var(False), v_music_ramp=_Var(False),
            chk_music_ramp=_W(), lbl_music_ramp_start_title=_W(),
            sc_music_ramp_start=_W(), lbl_music_ramp_start=_W(),
            lbl_music_ramp_hold_title=_W(), sp_music_ramp_hold=_W(),
            lbl_music_ramp_seconds_title=_W(), sp_music_ramp_seconds=_W(),
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )
        d._update_music_ramp_ui = lambda: op_mod.OpenDubApp._update_music_ramp_ui(d)

        # Pass-through off: ramp shown off, unchecked box and all ramp controls disabled.
        op_mod.OpenDubApp._update_music_ramp_ui(d)
        self.assertTrue(d.chk_music_ramp.states[-1] == ("disabled",))
        for w in (d.lbl_music_ramp_start_title, d.sc_music_ramp_start, d.lbl_music_ramp_start,
                  d.lbl_music_ramp_hold_title, d.sp_music_ramp_hold,
                  d.lbl_music_ramp_seconds_title, d.sp_music_ramp_seconds):
            self.assertEqual(w.states[-1], ("disabled",))

        # Enabling pass-through restores the remembered ramp-on preference.
        d.v_music_passthrough.set(True)
        op_mod.OpenDubApp._on_music_passthrough_toggle(d)
        self.assertTrue(d.v_music_ramp.get())
        self.assertTrue(d.engine.cfg["music_ramp_enabled"])
        self.assertEqual(d.chk_music_ramp.states[-1], ("!disabled",))
        self.assertEqual(d.sp_music_ramp_hold.states[-1], ("!disabled",))

        # Disabling pass-through unchecks/greys ramp but keeps the remembered preference on disk.
        d.v_music_passthrough.set(False)
        op_mod.OpenDubApp._on_music_passthrough_toggle(d)
        self.assertFalse(d.v_music_ramp.get())
        self.assertTrue(d.cfg["music_ramp_enabled"])
        self.assertFalse(d.engine.cfg["music_ramp_enabled"])
        self.assertEqual(d.chk_music_ramp.states[-1], ("disabled",))
        self.assertEqual(d.sp_music_ramp_hold.states[-1], ("disabled",))

        # Re-enabling pass-through brings Ramp up music back automatically.
        d.v_music_passthrough.set(True)
        op_mod.OpenDubApp._on_music_passthrough_toggle(d)
        self.assertTrue(d.v_music_ramp.get())
        self.assertTrue(d.engine.cfg["music_ramp_enabled"])
        self.assertEqual(d.sp_music_ramp_hold.states[-1], ("!disabled",))

        # With pass-through on, toggling Ramp up off disables only the dependent controls.
        d.v_music_ramp.set(False)
        op_mod.OpenDubApp._on_music_ramp_toggle(d)
        self.assertFalse(d.cfg["music_ramp_enabled"])
        self.assertFalse(d.engine.cfg["music_ramp_enabled"])
        self.assertEqual(d.chk_music_ramp.states[-1], ("!disabled",))
        self.assertEqual(d.sc_music_ramp_start.states[-1], ("disabled",))

        # HarmoChrono backend disables ramp even with pass-through on / saved preference.
        d.cfg["harmochrono_bed"] = True
        d.v_music_passthrough.set(True)
        d.v_music_ramp.set(True)
        d._music_ramp_pref = True
        op_mod.OpenDubApp._update_music_ramp_ui(d)
        self.assertFalse(d.v_music_ramp.get())
        self.assertEqual(d.chk_music_ramp.states[-1], ("disabled",))
        self.assertEqual(d.sc_music_ramp_start.states[-1], ("disabled",))
        # Switching back to Demucs restores the saved ramp preference.
        d.cfg["harmochrono_bed"] = False
        op_mod.OpenDubApp._update_music_ramp_ui(d)
        self.assertTrue(d.v_music_ramp.get())
        self.assertEqual(d.chk_music_ramp.states[-1], ("!disabled",))

    def test_music_passthrough_checkbox_updates_engine_and_var(self):
        calls = []
        d = SimpleNamespace(
            cfg={"music_passthrough": False},
            engine=SimpleNamespace(cfg={"music_passthrough": False},
                                   set_music_passthrough=lambda on: calls.append(bool(on))),
            logs=[], saved=0,
            _ui_log=lambda s: d.logs.append(s),
            _save_cfg=lambda: setattr(d, "saved", d.saved + 1),
        )

        def choose(on):
            d.v_music_passthrough = SimpleNamespace(get=lambda: on)
            op_mod.OpenDubApp._on_music_passthrough_toggle(d)

        choose(True)
        self.assertTrue(d.cfg["music_passthrough"])
        self.assertTrue(d.engine.cfg["music_passthrough"])
        self.assertEqual(calls, [True])
        choose(False)
        self.assertFalse(d.cfg["music_passthrough"])
        self.assertFalse(d.engine.cfg["music_passthrough"])
        self.assertEqual(calls, [True, False])
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("chk_music_passthrough", src)
        self.assertNotIn("music gate: skipping dubbing for", src)
        self.assertIn("def _music_gate_worker", src)
        self.assertIn("adding original app music under continuous dub", src)

    def test_bypass_keeps_silent_sink_and_uses_selected_pid_passthrough(self):
        calls = []
        eng = SimpleNamespace(
            cfg={}, _target={"mode": "app", "pid": 123}, _sink_switched=False,
            _switch_default_to_sink=lambda: (setattr(eng, "_sink_switched", True), calls.append("sink")),
            _restore_default_device=lambda: calls.append("restore"),
            _start_bypass_passthrough=lambda: calls.append("start"),
            _stop_bypass_passthrough=lambda: calls.append("stop"),
            log=lambda s: calls.append("log"),
        )
        with mock.patch.object(op_mod, "IS_WIN", True):
            op_mod.DubEngine._apply_bypass_audio_route(eng, True)
            self.assertIn("sink", calls)
            self.assertIn("start", calls)
            self.assertNotIn("restore", calls)
            calls.clear()
            op_mod.DubEngine._apply_bypass_audio_route(eng, False)
            self.assertEqual(calls, ["stop"])
        src = (ROOT / "scripts" / "procloop.py").read_text(encoding="utf-8")
        self.assertIn("preserve_channels", src)
        self.assertIn("48 kHz stereo", (ROOT / "opendub.pyw").read_text(encoding="utf-8"))

    def test_clear_log_button_handler(self):
        d = _DummyApp()
        op_mod.OpenDubApp._on_clear_log(d)
        self.assertEqual(d.txt.calls, [
            ("configure", "normal"), ("delete", "1.0", "end"), ("configure", "disabled"),
        ])
        self.assertEqual(d._session_log, [])

    def test_verbose_log_lines_hidden_but_persisted_and_revealed_on_toggle(self):
        class LogApp:
            def __init__(self):
                self.cfg = {"verbose_log": False, "log_to_file": False}
                self.txt = _FakeTxt()
                self._session_log = []
                self._log_lock = threading.RLock()
                self._log_fh = io.StringIO()
                self._log_path = "fake.log"
                self.saved = 0
                self.ui_logs = []
                self.engine = None
                self.v_verbose = SimpleNamespace(get=lambda: self.cfg["verbose_log"])

            def _log_at_bottom(self):
                return True

            def _save_cfg(self):
                self.saved += 1

            def _ui_log(self, s):
                self.ui_logs.append(s)

            def _is_verbose_log_line(self, line):
                return op_mod.OpenDubApp._is_verbose_log_line(line)

            def _show_log_line(self, line):
                return op_mod.OpenDubApp._show_log_line(self, line)

            def _insert_log_line(self, line):
                return op_mod.OpenDubApp._insert_log_line(self, line)

            def _refresh_log_view(self):
                return op_mod.OpenDubApp._refresh_log_view(self)

        d = LogApp()
        App = op_mod.OpenDubApp
        App._append_log(d, "normal startup line")
        App._append_log(d, "auto language candidate: en (confidence 0.86, 4.0s) - keeping ar; switch needs 0.95/2.5s")
        self.assertIn("normal startup line", d.txt.content)
        self.assertNotIn("auto language candidate", d.txt.content)
        # Session buffer and log file retain hidden verbose lines even with Verbose off.
        self.assertEqual(len(d._session_log), 2)
        self.assertIn("auto language candidate", d._session_log[1])
        self.assertIn("auto language candidate", d._log_fh.getvalue())
        # Enabling Verbose reveals older stored candidate events in the visible log.
        d.cfg["verbose_log"] = True
        d.v_verbose = SimpleNamespace(get=lambda: True)
        App._on_verbose_toggle(d)
        self.assertTrue(d.cfg["verbose_log"])
        self.assertEqual(d.saved, 1)
        self.assertIn("normal startup line", d.txt.content)
        self.assertIn("auto language candidate", d.txt.content)
        # Disabling hides them again from the UI, but they remain stored/logged.
        d.cfg["verbose_log"] = False
        d.v_verbose = SimpleNamespace(get=lambda: False)
        App._on_verbose_toggle(d)
        self.assertNotIn("auto language candidate", d.txt.content)
        self.assertIn("auto language candidate", d._session_log[1])
        self.assertIn("auto language candidate", d._log_fh.getvalue())
        # Music-gate window/duck diagnostics use the same hidden-until-Verbose tier.
        self.assertTrue(App._is_verbose_log_line(
            "05:00:00 music gate window: speech 0% / singing 0% / music 100% -> bypass | dub idle"))
        self.assertTrue(App._is_verbose_log_line(
            "05:00:00 music gate duck: on — dubbing overlaps music; pass-through layer at 25% of its ramp/Bg gain"))

    def test_background_device_toggle_cpu_and_ready_gpu(self):
        d = _DummyApp()
        d.engine = SimpleNamespace(cfg={})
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
            self.assertTrue(any("install failed: boom" in s for s in d.logs))
            self.assertTrue(any("CPU (GPU setup failed)" in s for s in d.logs))
        finally:
            op_mod.background_cuda_available, op_mod.install_onnxruntime_gpu = old_avail, old_inst
            sys.modules.pop("onnxruntime", None)
            if saved_ort is not None:
                sys.modules["onnxruntime"] = saved_ort

    def test_background_device_toggle_refuses_when_ort_already_loaded(self):
        d = _DummyApp()
        d.engine = SimpleNamespace(cfg={})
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

    def test_bg_ort_probe_async_cached_and_invalidated(self):
        d = _DummyApp()
        d._bg_ort_probe_info = None
        d._bg_ort_probe_started = False
        d._bg_ort_probe_gen = 0
        calls = []
        old_probe = op_mod._probe_ort_details

        def fake_probe(py, timeout=25.0):
            calls.append(py)
            return {"providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    "cuda_dlls_ok": True, "missing_dlls": []}

        op_mod._probe_ort_details = fake_probe
        try:
            t0 = time.perf_counter()
            op_mod.OpenDubApp._ensure_bg_ort_probe(d)
            self.assertLess(time.perf_counter() - t0, 0.25)  # does not block UI for probe
            kind, gen = d.ui_q.get(timeout=2.0)
            self.assertEqual(kind, "bg_ort_probe_done")
            self.assertEqual(gen, 0)
            self.assertTrue(d._bg_ort_probe_info["cuda_dlls_ok"])
            self.assertEqual(len(calls), 1)
            # Cached result: second call neither spawns nor waits.
            op_mod.OpenDubApp._ensure_bg_ort_probe(d)
            self.assertEqual(len(calls), 1)
            # Invalidate (install/remove) bumps generation and refreshes off-thread.
            d._ensure_bg_ort_probe = lambda force=False: op_mod.OpenDubApp._ensure_bg_ort_probe(d, force=force)
            op_mod.OpenDubApp._invalidate_bg_ort_probe(d)
            kind2, gen2 = d.ui_q.get(timeout=2.0)
            self.assertEqual(kind2, "bg_ort_probe_done")
            self.assertEqual(gen2, 1)
            self.assertEqual(len(calls), 2)
        finally:
            op_mod._probe_ort_details = old_probe

    def test_bg_ort_probe_done_refreshes_only_matching_generation(self):
        d = _DummyApp()
        d._bg_ort_probe_gen = 2
        d._bg_ort_probe_info = {"providers": ["CPUExecutionProvider"]}
        op_mod.OpenDubApp._pump_one(d, "bg_ort_probe_done", 1)
        self.assertEqual(d.refreshed, 0)
        op_mod.OpenDubApp._pump_one(d, "bg_ort_probe_done", 2)
        self.assertEqual(d.refreshed, 1)

    def test_background_device_toggle_uses_cached_probe(self):
        d = _DummyApp()
        d.engine = SimpleNamespace(cfg={})
        d._bg_ort_probe_info = {"providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                                "cuda_dlls_ok": True}
        old_avail = op_mod.background_cuda_available
        op_mod.background_cuda_available = lambda: (_ for _ in ()).throw(
            AssertionError("slow probe must not run when cached probe is ready"))
        try:
            op_mod.OpenDubApp._on_background_device_toggle(d, True)
            self.assertEqual(d.cfg["keep_background_device"], "cuda")
            self.assertEqual(d.saved, 1)
        finally:
            op_mod.background_cuda_available = old_avail

    def test_setup_refresh_no_sync_ort_probe(self):
        src = inspect.getsource(op_mod.OpenDubApp._refresh_mt_manager)
        self.assertNotIn("_probe_ort_details(", src)
        self.assertIn("_ensure_bg_ort_probe", src)

    def _mock_flow(self, td: Path, *, download_ok=True, install_ok=True, cuda_after=True,
                   already_overlay=False, already_cuda=False, need_cudnn=False, need_cuda=False,
                   preload_error=""):
        base_site, venv, site, py, tmp_root = _layout(td)
        overlay = site / op_mod._gpu_overlay_dir(site).name
        state = {"calls": [], "ort": already_overlay, "cudnn": False, "cuda_dlls": False}

        def probe():
            if state["ort"]:
                cuda_ok = already_cuda or (cuda_after and (not need_cudnn or state["cudnn"])
                                           and (not need_cuda or state["cuda_dlls"]))
                return {
                    "providers": (["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_ok
                                  else ["AzureExecutionProvider", "CPUExecutionProvider"]),
                    "version": "1.32.0",
                    "file": str(overlay / "onnxruntime" / "__init__.py"),
                    "error": "", "preload_error": "" if cuda_ok else preload_error,
                    "cuda_dlls_ok": bool(cuda_ok),
                    "missing_dlls": [] if cuda_ok else ["cudnn64_9.dll"],
                    "gpu_dist": "1.32.0", "gpu_dist_path": str(overlay),
                    "cpu_dist": "1.32.0", "cpu_dist_path": str(base_site),
                    "purelib": str(site),
                }
            return {
                "providers": ["AzureExecutionProvider", "CPUExecutionProvider"],
                "version": "1.32.0",
                "file": str(base_site / "onnxruntime" / "__init__.py"),
                "error": "", "preload_error": "",
                "cuda_dlls_ok": False, "missing_dlls": ["cudnn64_9.dll"],
                "gpu_dist": "1.22.0", "gpu_dist_path": str(base_site),
                "cpu_dist": "1.32.0", "cpu_dist_path": str(base_site),
                "purelib": str(site),
            }

        def fake_run(cmd, **kw):
            cmd = [str(c) for c in cmd]
            state["calls"].append(cmd)
            if "-c" in cmd:
                self.assertIn("activate_gpu_overlay", cmd[2])
                self.assertIn("preload_dlls", cmd[2])
                return _fake_result(0, json.dumps(probe()) + "\n")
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
                    self.assertEqual(target, overlay)
                    (target / "onnxruntime").mkdir(parents=True, exist_ok=True)
                    (target / "onnxruntime" / "__init__.py").write_text("ort", encoding="utf-8")
                    if not install_ok:
                        (target / "partial-marker").write_text("x", encoding="utf-8")
                        return _fake_result(1, "", "install failed")
                    state["ort"] = True
                    return _fake_result(0, "Successfully installed onnxruntime-gpu")
                if "install" in cmd and "nvidia-cudnn-cu13" in cmd:
                    target = Path(cmd[cmd.index("--target") + 1])
                    d = target / "nvidia" / "cudnn" / "bin"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "cudnn64_9.dll").write_bytes(b"cudnn")
                    state["cudnn"] = True
                    return _fake_result(0, "installed cudnn")
                if "install" in cmd and any("nvidia-cuda-runtime" in c for c in cmd):
                    target = Path(cmd[cmd.index("--target") + 1])
                    for pkg in ("cublas", "cuda_runtime"):
                        d = target / "nvidia" / pkg / "bin"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "x.dll").write_bytes(b"dll")
                    state["cuda_dlls"] = True
                    return _fake_result(0, "installed cuda runtime packages")
            return _fake_result(0, "")
        return state, fake_run, py, site, overlay, base_site, tmp_root

    def test_install_onnxruntime_gpu_overlay_success(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, overlay, _base, tmp_root = self._mock_flow(Path(td))
            logs = []
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=logs.append, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertTrue(ok, msg)
            self.assertIn("CUDAExecutionProvider available", msg)
            self.assertTrue((overlay / "onnxruntime" / "__init__.py").is_file())
            self.assertFalse((site / "onnxruntime").exists())  # CPU site-packages dir not created/modified
            pip_cmds = [c for c in state["calls"] if c[1:3] == ["-m", "pip"]]
            self.assertTrue(any("download" in c and "--no-deps" in c for c in pip_cmds))
            inst = [c for c in pip_cmds if "install" in c]
            self.assertEqual(len(inst), 1)
            self.assertIn("--target", inst[0])
            self.assertEqual(inst[0][inst[0].index("--target") + 1], str(overlay))
            self.assertIn("--no-index", inst[0])
            self.assertIn("--no-deps", inst[0])
            self.assertTrue(any("downloading onnxruntime-gpu" in s for s in logs))
            self.assertTrue(any("onnxruntime-gpu 1.32.0 ready" in s for s in logs))
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])

    def test_install_onnxruntime_gpu_fresh_machine_installs_cudnn_then_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, overlay, _base, tmp_root = self._mock_flow(
                Path(td), need_cudnn=True, need_cuda=True)
            logs = []
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=logs.append, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertTrue(ok, msg)
            self.assertTrue((overlay / "nvidia" / "cudnn").is_dir())
            pip_installs = [c for c in state["calls"] if c[1:3] == ["-m", "pip"] and "install" in c]
            self.assertTrue(any("nvidia-cudnn-cu13" in c for c in pip_installs))
            self.assertTrue(any("nvidia-cuda-runtime" in c and "nvidia-cublas" in c for c in pip_installs))
            self.assertTrue(all(str(overlay) in c for c in pip_installs))
            self.assertTrue(any("cuDNN 9" in s for s in logs))
            self.assertTrue(any("CUDA 13 runtime DLL" in s for s in logs))

    def test_install_onnxruntime_gpu_download_failure_no_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, overlay, _base, tmp_root = self._mock_flow(Path(td), download_ok=False)
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("pip download failed", msg)
            self.assertFalse(overlay.exists())
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])
            self.assertFalse(any("--target" in c for c in state["calls"]))

    def test_install_onnxruntime_gpu_install_failure_removes_partial_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, overlay, _base, tmp_root = self._mock_flow(Path(td), install_ok=False)
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("pip install onnxruntime-gpu failed", msg)
            self.assertFalse(overlay.exists())  # rollback removes partial overlay; CPU onnxruntime untouched
            self.assertEqual(list(tmp_root.glob("ortgpu-*")), [])

    def test_install_onnxruntime_gpu_overlay_complete_but_cuda_missing_no_redownload(self):
        with tempfile.TemporaryDirectory() as td:
            state, fake_run, py, site, overlay, _base, tmp_root = self._mock_flow(
                Path(td), already_overlay=True, cuda_after=False, preload_error="CUDA driver missing")
            # Overlay present + runtime packages already present: installer must not re-download.
            (overlay / "onnxruntime").mkdir(parents=True, exist_ok=True)
            (overlay / "onnxruntime" / "__init__.py").write_text("gpu", encoding="utf-8")
            for pkg in ("cudnn", "cublas"):
                (overlay / "nvidia" / pkg / "bin").mkdir(parents=True, exist_ok=True)
            state["cudnn"] = True
            state["cuda_dlls"] = True
            with mock.patch.object(op_mod.subprocess, "run", side_effect=fake_run):
                ok, msg = op_mod.install_onnxruntime_gpu(log=lambda _s: None, python_exe=str(py), tmp_root=str(tmp_root))
            self.assertFalse(ok)
            self.assertIn("CUDAExecutionProvider is unavailable", msg)
            self.assertIn("CPU fallback remains", msg)
            self.assertFalse(any(c[1:3] == ["-m", "pip"] for c in state["calls"]))

    def test_remove_onnxruntime_gpu_deletes_overlay_keeps_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            base_site, venv, site, py, _tmp = _layout(Path(td))
            overlay = site / "opendub_ort_gpu"
            (overlay / "onnxruntime").mkdir(parents=True)
            (overlay / "onnxruntime" / "__init__.py").write_bytes(b"x" * 2048)
            (overlay / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
            (overlay / "nvidia" / "cudnn" / "bin" / "cudnn64_9.dll").write_bytes(b"y" * 2048)
            (base_site / "onnxruntime").mkdir(parents=True)
            (base_site / "onnxruntime" / "__init__.py").write_text("cpu", encoding="utf-8")
            info = {"purelib": str(site), "providers": ["CPUExecutionProvider"], "version": "1.32.0"}
            logs = []
            with mock.patch.object(op_mod, "_probe_ort_details", return_value=info):
                ok, msg = op_mod.remove_onnxruntime_gpu(python_exe=str(py), log=logs.append)
            self.assertTrue(ok, msg)
            self.assertFalse(overlay.exists())
            self.assertTrue((base_site / "onnxruntime" / "__init__.py").is_file())  # CPU ORT untouched
            self.assertIn("MiB freed", msg)
            self.assertIn("CPU onnxruntime active", msg)
            with mock.patch.object(op_mod, "_probe_ort_details", return_value=info):
                ok2, msg2 = op_mod.remove_onnxruntime_gpu(python_exe=str(py), log=lambda _s: None)
            self.assertFalse(ok2)
            self.assertIn("not installed", msg2)

    def test_remove_gpu_runtime_app_handler(self):
        d = _DummyApp()
        d.cfg["keep_background_device"] = "cuda"
        old_remove = op_mod.remove_onnxruntime_gpu
        op_mod.remove_onnxruntime_gpu = lambda log=None: (True, "removed overlay (230 MiB freed)")
        try:
            op_mod.OpenDubApp._remove_onnxruntime_gpu(d)
            self.assertEqual(d.cfg["keep_background_device"], "cpu")
            self.assertEqual(d.saved, 1)
            self.assertGreaterEqual(d.refreshed, 1)
            self.assertTrue(any("removed overlay" in s for s in d.logs))
        finally:
            op_mod.remove_onnxruntime_gpu = old_remove
        # Refuses while an engine is running, without calling remove.
        d2 = _DummyApp()
        d2.engine = SimpleNamespace(cfg={})
        called = []
        op_mod.remove_onnxruntime_gpu = lambda log=None: called.append(1) or (True, "x")
        try:
            op_mod.OpenDubApp._remove_onnxruntime_gpu(d2)
            self.assertEqual(called, [])
        finally:
            op_mod.remove_onnxruntime_gpu = old_remove

    def test_probe_includes_overlay_activation_and_preload(self):
        info = {"providers": ["CPUExecutionProvider", "CUDAExecutionProvider"], "version": "1.32.0",
                "file": "x", "gpu_dist": "1.32.0", "gpu_dist_path": "y", "purelib": "z",
                "cuda_dlls_ok": True, "missing_dlls": []}
        with mock.patch.object(op_mod.subprocess, "run",
                               return_value=_fake_result(0, json.dumps(info) + "\n")) as m:
            self.assertTrue(op_mod.background_cuda_available())
            code = m.call_args[0][0][2]
            self.assertIn("activate_gpu_overlay", code)
            self.assertIn("preload_dlls", code)
            self.assertNotIn("__SCRIPTS_DIR__", code)
        info2 = dict(info, providers=["AzureExecutionProvider", "CPUExecutionProvider"], cuda_dlls_ok=False)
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
        self.assertIn("_build_setup_moe_cache_section", src)
        self.assertIn("Offload everything to GPU", src)
        self.assertIn("_apply_setup_moe_cache", src)
        self.assertIn("_on_setup_moe_full_gpu_toggle", src)
        self.assertIn("Use GPU", src)
        self.assertIn("93.8%", src)
        self.assertIn("Whisper medium", src)
        self.assertIn("install_onnxruntime_gpu", src)
        self.assertIn("installing onnxruntime-gpu", src)
        self.assertIn("preload_dlls", src)
        self.assertIn("Remove GPU runtime", src)
        self.assertIn("remove_onnxruntime_gpu", src)
        bgsep = (ROOT / "scripts" / "background_sep.py").read_text(encoding="utf-8")
        self.assertIn("activate_gpu_overlay", bgsep)
        self.assertIn("preload_dlls", bgsep)


if __name__ == "__main__":
    unittest.main()
