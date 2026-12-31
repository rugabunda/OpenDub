import inspect
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_server_cancel import mod as op_mod  # noqa: E402


def _engine(cfg=None):
    eng = object.__new__(op_mod.DubEngine)
    eng.cfg = {
        "harmo_scene_router": True, "harmochrono_bed": True,
        "harmo_stem_bus_v2": True, "music_passthrough": True,
    }
    if cfg:
        eng.cfg.update(cfg)
    eng._target = {"mode": "app", "pid": 1}
    eng._raw_bypass_ev = threading.Event()
    eng._mt_bypass_ev = threading.Event()
    eng._music_gate_ev = threading.Event()
    eng._scene_lock = threading.Lock()
    eng._scene_state = "speech_only"
    eng._scene_decision = {}
    eng._scene_t = 0.0
    eng._scene_router = op_mod.MusicSceneRouter()
    eng._speech_pending_ev = threading.Event()
    eng.playing = threading.Event()
    eng.chunks_q = queue.Queue()
    eng.audio_q = queue.Queue()
    eng._incidents = None
    eng.logs = []
    eng.log = lambda msg: eng.logs.append(msg)
    return eng


class SceneIntegrationTests(unittest.TestCase):
    def test_scene_router_enabled_requires_live_config_and_no_bypass(self):
        eng = _engine()
        self.assertTrue(eng.scene_router_enabled())
        eng.cfg["harmo_scene_router"] = False
        self.assertFalse(eng.scene_router_enabled())
        eng = _engine()
        eng._raw_bypass_ev.set()
        self.assertFalse(eng.scene_router_enabled())
        eng = _engine()
        eng._mt_bypass_ev.set()
        self.assertFalse(eng.scene_router_enabled())
        eng = _engine({"music_passthrough": False})
        self.assertFalse(eng.scene_router_enabled())

    def test_publish_scene_aligns_original_layer_event_and_tts_suppression(self):
        eng = _engine()
        now = time.monotonic()
        eng._publish_scene_decision({
            "scene": "speech_over_music", "prev": "speech_only", "changed": True,
            "reason": "music_bed_present", "metrics": {
                "speech_frac": 0.8, "singing_frac": 0.0, "music_frac": 0.9,
                "vocal_db": -22.0, "accompaniment_db": -28.0},
        })
        self.assertTrue(eng.music_gate_active())
        self.assertTrue(eng.scene_speech_over_music())
        self.assertFalse(eng.scene_suppresses_tts())
        self.assertTrue(eng.scene_decision_fresh())
        eng._publish_scene_decision({
            "scene": "music_performance", "prev": "speech_over_music", "changed": True,
            "reason": "performance_entered", "metrics": {
                "speech_frac": 0.0, "singing_frac": 0.95, "music_frac": 1.0,
                "vocal_db": -23.0, "accompaniment_db": -27.0},
        })
        self.assertTrue(eng.music_gate_active())       # original music layer stays on
        self.assertTrue(eng.scene_music_performance())
        self.assertTrue(eng.scene_suppresses_tts())
        self.assertTrue(any("speech_over_music -> music_performance" in x for x in eng.logs))
        eng._publish_scene_decision({
            "scene": "speech_only", "prev": "music_performance", "changed": True,
            "reason": "no_music_bed", "metrics": {},
        })
        self.assertFalse(eng.music_gate_active())
        self.assertFalse(eng.scene_suppresses_tts())
        self.assertFalse(eng.scene_music_performance())
        self.assertTrue(eng._scene_t >= now)

    def test_stale_scene_decision_does_not_suppress_speech(self):
        eng = _engine()
        eng._publish_scene_decision({"scene": "music_performance", "metrics": {}})
        self.assertTrue(eng.scene_suppresses_tts())
        eng._scene_t = time.monotonic() - 10.0
        self.assertFalse(eng.scene_decision_fresh())
        self.assertFalse(eng.scene_suppresses_tts())

    def test_speech_pending_hold_covers_playing_pending_queues(self):
        eng = _engine()
        self.assertFalse(eng.speech_pending_or_playing())
        eng.playing.set()
        self.assertTrue(eng.speech_pending_or_playing())
        eng.playing.clear()
        eng._speech_pending_ev.set()
        self.assertTrue(eng.speech_pending_or_playing())
        eng._speech_pending_ev.clear()
        eng.chunks_q.put(b"x")
        self.assertTrue(eng.speech_pending_or_playing())
        eng.chunks_q.get_nowait()
        eng.audio_q.put(("cue",))
        self.assertTrue(eng.speech_pending_or_playing())
        eng.audio_q.get_nowait()
        self.assertFalse(eng.speech_pending_or_playing())

    def test_reset_scene_router_returns_to_speech_only(self):
        eng = _engine()
        eng._publish_scene_decision({"scene": "music_performance", "metrics": {}})
        self.assertTrue(eng.music_gate_active())
        eng._reset_scene_router()
        self.assertEqual(eng.scene_state(), "speech_only")
        self.assertFalse(eng.scene_decision_fresh())
        self.assertFalse(eng.scene_suppresses_tts())

    def test_player_and_worker_contain_scene_suppression_logic(self):
        player_src = inspect.getsource(op_mod.DubEngine._player)
        worker_src = inspect.getsource(op_mod.DubEngine._worker)
        self.assertIn("music performance — queued TTS skipped", player_src)
        self.assertIn("fading current TTS out", player_src)
        self.assertIn("scene_suppresses_tts", worker_src)
        self.assertIn("tts_suppressed_scene", worker_src)
        self.assertIn("self._should_reset_ramp_on_skip()", worker_src)

    def test_collect_cfg_preserves_internal_routing_flags(self):
        src = inspect.getsource(op_mod.OpenDubApp._collect_cfg)
        for key in ("harmo_stem_bus_v2", "harmo_scene_router", "music_gate_early_speech_exit",
                    "tts_level_match", "speech_guided_vad", "incident_bundles"):
            self.assertIn(f'"{key}"', src)
        dispatch = inspect.getsource(op_mod.DubEngine._bypass_passthrough_worker)
        self.assertIn('self.cfg.get("harmo_stem_bus_v2", False)', dispatch)
        gate_src = inspect.getsource(op_mod.DubEngine._music_gate_worker)
        self.assertIn('self.cfg.get("music_gate_early_speech_exit", False)', gate_src)
        worker_src = inspect.getsource(op_mod.DubEngine._worker)
        self.assertIn("self._should_reset_ramp_on_skip()", worker_src)

    def test_skip_ramp_reset_disabled_under_harmochrono_or_guided_vad(self):
        eng = _engine({"harmochrono_bed": True, "speech_guided_vad": True, "ramp_up_after_music": True})
        self.assertFalse(eng._should_reset_ramp_on_skip())
        eng = _engine({"harmochrono_bed": False, "speech_guided_vad": True, "ramp_up_after_music": True})
        self.assertFalse(eng._should_reset_ramp_on_skip())
        eng = _engine({"harmochrono_bed": False, "speech_guided_vad": False, "ramp_up_after_music": True})
        self.assertTrue(eng._should_reset_ramp_on_skip())
        eng.cfg["ramp_up_after_music"] = False
        self.assertFalse(eng._should_reset_ramp_on_skip())


if __name__ == "__main__":
    unittest.main()
