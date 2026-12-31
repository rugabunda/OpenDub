import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config_store import (  # noqa: E402
    live_auto_reset_due, live_auto_reset_seconds, normalize_config, same_lang_bypass_mode,
    should_bypass_mt, target_uses_mt,
)

DEFAULTS = {
    "threshold": 0.003, "silence": 2.0, "maxseg": 9.0, "minseg": 0.8,
    "volume": 100, "background_volume": 100, "auto_update": False,
    "log_to_file": False, "ramp_up": True, "use_overlap": True,
    "chunk_overlap": 0.3, "warmup_whisper": True, "english_via_mt": True, "mt_model": "Q8_0", "update_repo": "",
    "update_target": "", "update_manifest_url": "", "ui_lang": "auto",
    "lang_lock": True, "capture_mode": "app", "mic_device": "",
    "mic_bleed_guard": False, "auto_reset_voices": False,
    "auto_reset_seconds": 240, "auto_reset_graceful": True,
}
UI_LANGS = {"es": "Español", "ar": "العربية"}


class ConfigStoreTests(unittest.TestCase):
    def test_empty_and_non_dict_use_defaults(self):
        cfg = normalize_config({}, DEFAULTS, UI_LANGS)
        self.assertEqual(cfg["threshold"], 0.003)
        self.assertEqual(cfg["silence"], 2.0)
        self.assertEqual(cfg["maxseg"], 9.0)
        self.assertEqual(cfg["chunk_overlap"], 0.3)
        self.assertTrue(cfg["ramp_up"])
        self.assertTrue(cfg["ramp_up_after_music"])
        self.assertFalse(normalize_config({"ramp_up_after_music": 0}, DEFAULTS, UI_LANGS)["ramp_up_after_music"])
        self.assertTrue(cfg["use_overlap"])
        self.assertFalse(cfg["harmo_scene_router"])
        self.assertTrue(normalize_config({"harmo_scene_router": True}, DEFAULTS, UI_LANGS)["harmo_scene_router"])
        self.assertFalse(normalize_config({"harmo_scene_router": False}, DEFAULTS, UI_LANGS)["harmo_scene_router"])
        self.assertFalse(cfg["harmo_stem_bus_v2"])
        self.assertFalse(cfg["music_gate_early_speech_exit"])
        self.assertEqual(cfg["music_gate_speech_exit_windows"], 10)
        self.assertEqual(normalize_config({"music_gate_speech_exit_windows": 99}, DEFAULTS, UI_LANGS)["music_gate_speech_exit_windows"], 40)
        self.assertTrue(cfg["tts_live_catchup"])
        self.assertEqual(cfg["tts_live_catchup_max_age_s"], 20.0)
        self.assertEqual(normalize_config({"tts_live_catchup_max_age_s": 1}, DEFAULTS, UI_LANGS)["tts_live_catchup_max_age_s"], 3.0)
        cfg2 = normalize_config(["not", "a", "dict"], DEFAULTS, UI_LANGS)
        self.assertEqual(cfg2["silence"], 2.0)

    def test_old_default_migrations_and_custom_preserved(self):
        cfg = normalize_config({"threshold": 0.012, "maxseg": 8.0, "silence": 0.5},
                               DEFAULTS, UI_LANGS)
        self.assertEqual((cfg["threshold"], cfg["maxseg"], cfg["silence"]), (0.003, 9.0, 2.0))
        cfg2 = normalize_config({"threshold": 0.01, "maxseg": 12.0, "silence": 1.5,
                                 "minseg": "bad"}, DEFAULTS, UI_LANGS)
        self.assertEqual(cfg2["threshold"], 0.01)
        self.assertEqual(cfg2["maxseg"], 12.0)
        self.assertEqual(cfg2["silence"], 1.5)
        self.assertEqual(cfg2["minseg"], 0.8)

    def test_clamps_and_coercions(self):
        cfg = normalize_config({
            "chunk_overlap": 9.0, "use_overlap": False, "volume": -20,
            "background_volume": "150", "ui_lang": "ES", "capture_mode": "BOGUS",
            "mic_device": "  Mic 1  ", "update_repo": "  /repo  ",
            "auto_reset_voices": 1, "auto_reset_seconds": 99999,
        }, DEFAULTS, UI_LANGS)
        self.assertEqual(cfg["chunk_overlap"], 0.85)
        self.assertFalse(cfg["use_overlap"])
        self.assertEqual(cfg["volume"], 0)
        self.assertEqual(cfg["background_volume"], 100)
        self.assertEqual(cfg["ui_lang"], "es")
        self.assertEqual(cfg["capture_mode"], "app")
        self.assertEqual(cfg["mic_device"], "Mic 1")
        self.assertEqual(cfg["update_repo"], "/repo")
        self.assertTrue(cfg["auto_reset_voices"])
        self.assertEqual(cfg["auto_reset_seconds"], 3600)
        cfg_bad = normalize_config({"ui_lang": "xx", "chunk_overlap": "bad", "auto_reset_seconds": 0},
                                   DEFAULTS, UI_LANGS)
        self.assertEqual(cfg_bad["ui_lang"], "auto")
        self.assertEqual(cfg_bad["chunk_overlap"], 0.3)
        self.assertEqual(cfg_bad["auto_reset_seconds"], 1)
        self.assertFalse(cfg_bad["record_output"])
        self.assertTrue(normalize_config({"record_output": 1}, DEFAULTS, UI_LANGS)["record_output"])
        legacy = normalize_config({"record_output": 1}, DEFAULTS, UI_LANGS)
        self.assertEqual(legacy["record_mode"], "output")
        self.assertEqual(normalize_config({}, DEFAULTS, UI_LANGS)["record_mode"], "off")
        hear = normalize_config({"record_mode": "hear"}, DEFAULTS, UI_LANGS)
        self.assertEqual(hear["record_mode"], "hear")
        self.assertTrue(hear["record_output"])
        self.assertEqual(normalize_config({"record_mode": "bogus"}, DEFAULTS, UI_LANGS)["record_mode"], "off")

    def test_stage1_speech_guide_and_incident_config(self):
        cfg = normalize_config({}, DEFAULTS, UI_LANGS)
        self.assertTrue(cfg["speech_guided_vad"])
        self.assertTrue(cfg["incident_bundles"])
        self.assertEqual(cfg["incident_ring_seconds"], 60.0)
        self.assertEqual(cfg["incident_min_interval_s"], 180.0)
        self.assertEqual(cfg["incident_keep"], 10)
        bad = normalize_config({"speech_guided_vad": 0, "incident_bundles": 0,
                                "incident_ring_seconds": 9999, "incident_min_interval_s": -5,
                                "incident_keep": 0}, DEFAULTS, UI_LANGS)
        self.assertFalse(bad["speech_guided_vad"])
        self.assertFalse(bad["incident_bundles"])
        self.assertEqual(bad["incident_ring_seconds"], 180.0)
        self.assertEqual(bad["incident_min_interval_s"], 5.0)
        self.assertEqual(bad["incident_keep"], 1)
        self.assertEqual(normalize_config({"record_mode": " What you Hear "}, DEFAULTS, UI_LANGS)["record_mode"], "hear")
        self.assertTrue(normalize_config({}, DEFAULTS, UI_LANGS)["english_via_mt"])
        self.assertFalse(normalize_config({"english_via_mt": 0}, DEFAULTS, UI_LANGS)["english_via_mt"])
        self.assertTrue(normalize_config({"english_via_mt": "yes"}, DEFAULTS, UI_LANGS)["english_via_mt"])
        self.assertEqual(normalize_config({}, DEFAULTS, UI_LANGS)["mt_same_lang_bypass"], "off")
        self.assertEqual(normalize_config({"mt_same_lang_bypass": True}, DEFAULTS, UI_LANGS)["mt_same_lang_bypass"], "bypass")
        self.assertEqual(normalize_config({"mt_same_lang_bypass": "Transcript with Bypass MT"},
                                          DEFAULTS, UI_LANGS)["mt_same_lang_bypass"], "bypass")
        self.assertFalse(normalize_config({}, DEFAULTS, UI_LANGS)["mt_30b_full_gpu"])
        self.assertTrue(normalize_config({"mt_30b_full_gpu": 1}, DEFAULTS, UI_LANGS)["mt_30b_full_gpu"])
        self.assertFalse(normalize_config({}, DEFAULTS, UI_LANGS)["raw_bypass"])
        self.assertTrue(normalize_config({"raw_bypass": 1}, DEFAULTS, UI_LANGS)["raw_bypass"])
        self.assertFalse(normalize_config({}, DEFAULTS, UI_LANGS)["music_passthrough"])
        self.assertTrue(normalize_config({"music_passthrough": 1}, DEFAULTS, UI_LANGS)["music_passthrough"])
        self.assertTrue(normalize_config({}, DEFAULTS, UI_LANGS)["harmochrono_bed"])
        self.assertFalse(normalize_config({"harmochrono_bed": 0}, DEFAULTS, UI_LANGS)["harmochrono_bed"])
        ramp = normalize_config({}, DEFAULTS, UI_LANGS)
        self.assertFalse(ramp["music_ramp_enabled"])
        self.assertEqual(ramp["music_ramp_start_percent"], 10)
        self.assertEqual(ramp["music_ramp_hold_seconds"], 15.0)
        self.assertEqual(ramp["music_ramp_seconds"], 2.0)
        ramp_bad = normalize_config({"music_ramp_start_percent": 150, "music_ramp_hold_seconds": -5,
                                     "music_ramp_seconds": 99}, DEFAULTS, UI_LANGS)
        self.assertEqual(ramp_bad["music_ramp_start_percent"], 100)
        self.assertEqual(ramp_bad["music_ramp_hold_seconds"], 0.0)
        self.assertEqual(ramp_bad["music_ramp_seconds"], 8.0)
        self.assertEqual(normalize_config({"music_ramp_seconds": 0.01}, DEFAULTS, UI_LANGS)["music_ramp_seconds"], 0.1)
        self.assertEqual(normalize_config({"music_ramp_seconds": 2.5}, DEFAULTS, UI_LANGS)["music_ramp_seconds"], 2.5)
        bypass_cfg = normalize_config({"mt_same_lang_bypass": True, "lang_lock": True}, DEFAULTS, UI_LANGS)
        self.assertFalse(bypass_cfg["lang_lock"])
        self.assertEqual(same_lang_bypass_mode("garbage"), "off")
        self.assertEqual(normalize_config({}, DEFAULTS, UI_LANGS)["mt_model"], "Q8_0")
        self.assertEqual(normalize_config({"mt_model": " Q4_K_M "}, DEFAULTS, UI_LANGS)["mt_model"], "Q4_K_M")
        self.assertEqual(normalize_config({"mt_model": " 30B_A3B_Q4_K_M "}, DEFAULTS, UI_LANGS)["mt_model"],
                         "30B_A3B_Q4_K_M")

    def test_target_uses_mt_route(self):
        self.assertTrue(target_uses_mt("en", {"english_via_mt": True}))
        self.assertTrue(target_uses_mt("en", {}))
        self.assertFalse(target_uses_mt("en", {"english_via_mt": False}))
        self.assertTrue(target_uses_mt("es", {"english_via_mt": False}))
        self.assertTrue(target_uses_mt("zh", {"english_via_mt": False}))

    def test_same_language_bypass_route(self):
        off = {"mt_same_lang_bypass": "off"}
        on = {"mt_same_lang_bypass": "bypass"}
        legacy_on = {"mt_same_lang_bypass": True}
        self.assertFalse(should_bypass_mt("en", "en", off))
        self.assertFalse(should_bypass_mt("en", "en", {}))
        self.assertTrue(should_bypass_mt("EN", "en", on))
        self.assertTrue(should_bypass_mt("EN", "en", legacy_on))
        self.assertTrue(should_bypass_mt("es", "es", on))
        self.assertFalse(should_bypass_mt("ar", "en", on))
        self.assertFalse(should_bypass_mt(None, "en", on))
        self.assertFalse(should_bypass_mt("", "en", on))
        self.assertFalse(should_bypass_mt("en", "es", on))

    def test_lang_lock_hardware_default_preserves_explicit_choice(self):
        d_gpu = dict(DEFAULTS, lang_lock=False)
        d_cpu = dict(DEFAULTS, lang_lock=True)
        self.assertFalse(normalize_config({}, d_gpu, UI_LANGS)["lang_lock"])
        self.assertTrue(normalize_config({}, d_cpu, UI_LANGS)["lang_lock"])
        self.assertTrue(normalize_config({"lang_lock": True}, d_gpu, UI_LANGS)["lang_lock"])
        self.assertFalse(normalize_config({"lang_lock": False}, d_cpu, UI_LANGS)["lang_lock"])

    def test_live_auto_reset_timing(self):
        self.assertEqual(live_auto_reset_seconds({}), 240)
        self.assertEqual(live_auto_reset_seconds({"auto_reset_seconds": 0}), 1)
        cfg = {"auto_reset_voices": True, "auto_reset_seconds": 240}
        self.assertTrue(live_auto_reset_due(cfg, 10.0, 250.0))
        self.assertFalse(live_auto_reset_due(cfg, 10.0, 249.0))
        self.assertFalse(live_auto_reset_due({**cfg, "auto_reset_voices": False}, 0.0, 999.0))


if __name__ == "__main__":
    unittest.main()
