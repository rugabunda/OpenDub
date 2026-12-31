"""Config value parsing, periodic live-voice reset timing, and config normalization/migrations."""
from __future__ import annotations

from audio_speed import clamp_playback_speed
from chunker import chunk_overlap_seconds
from tts_models import tts_quant_key


def _as_float(v, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def live_auto_reset_seconds(cfg) -> float:
    """Auto-reset interval (seconds) for Realtime clone, clamped to 1-3600 s."""
    return max(1.0, min(3600.0, _as_float((cfg or {}).get("auto_reset_seconds"), 240.0)))


def live_auto_reset_due(cfg, last_t: float, now: float) -> bool:
    """True when auto-reset is enabled and the interval has elapsed since last_t."""
    return bool((cfg or {}).get("auto_reset_voices")) and (now - last_t) >= live_auto_reset_seconds(cfg)


def target_uses_mt(target_code: str, cfg=None) -> bool:
    """True when Hy-MT3 is required for the resolved target code.

    All non-English targets use transcribe -> Hy-MT3. English also does by default
    (`english_via_mt` true); unchecking it selects the faster direct Whisper translate fallback.
    """
    code = str(target_code or "en").strip().lower()
    if code != "en":
        return True
    return bool((cfg or {}).get("english_via_mt", True))


RECORD_MODES = ("off", "output", "hear")


def record_mode_value(value) -> str:
    """Normalize recording mode: 'off' | 'output' (dub voice only) | 'hear' (full output mix)."""
    s = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    if s in ("hear", "what you hear", "what you hear (full mix)", "full", "mix", "full mix"):
        return "hear"
    if s in ("output", "record output", "on", "true", "1", "yes"):
        return "output"
    return "off"


SAME_LANG_BYPASS_MODES = ("off", "bypass")
SAME_LANG_BYPASS_LABELS = {
    "off": "Off",
    "bypass": "Bypass on target language",
}


def same_lang_bypass_mode(value) -> str:
    """Normalize the same-language bypass setting (legacy bool -> 'bypass'/'off')."""
    if isinstance(value, bool):
        return "bypass" if value else "off"
    low = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    if low in ("bypass", "bypass mt on same language", "transcript", "transcript with bypass mt",
               "transcript with bypass", "on", "true", "1", "yes"):
        return "bypass"
    return "off"


def same_lang_bypass_enabled(cfg=None) -> bool:
    return same_lang_bypass_mode((cfg or {}).get("mt_same_lang_bypass", "off")) != "off"


def should_bypass_mt(source_lang, target_code, cfg=None) -> bool:
    """True when same-language bypass is enabled and the active source matches the target.

    The caller only consults this on translation routes; the optimized route is evaluated per
    chunk from the current detected/fixed language, so it switches only when a new source
    language is detected and reverts automatically if the source changes back.
    """
    if not same_lang_bypass_enabled(cfg):
        return False
    src = str(source_lang or "").strip().lower()
    target = str(target_code or "").strip().lower()
    return bool(src and target and src == target)


def normalize_config(raw, defaults: dict, ui_lang_codes=()) -> dict:
    """Merge saved JSON over defaults, migrate old defaults, and coerce invalid values safely."""
    cfg = dict(defaults)
    if isinstance(raw, dict):
        cfg.update(raw)
    if abs(_as_float(cfg.get("threshold"), 0.003) - 0.012) < 1e-9:
        cfg["threshold"] = 0.003   # migrate old fixed-threshold default to the new VAD floor
    if abs(_as_float(cfg.get("maxseg"), 9.0) - 5.0) < 1e-9 or abs(_as_float(cfg.get("maxseg"), 9.0) - 8.0) < 1e-9:
        cfg["maxseg"] = 9.0        # migrate old max-chunk defaults (5 s / 8 s) to the new 9 s default
    if abs(_as_float(cfg.get("silence"), defaults["silence"]) - 0.5) < 1e-9 or abs(_as_float(cfg.get("silence"), defaults["silence"]) - 0.6) < 1e-9:
        cfg["silence"] = 2.0       # migrate old silence-gap defaults (0.5 s / 0.6 s) to the new 2 s default
    for k in ("threshold", "silence", "maxseg", "minseg"):
        cfg[k] = _as_float(cfg.get(k), defaults[k])        # bad values in the JSON never crash startup
    cfg["auto_update"] = bool(cfg.get("auto_update", False))
    cfg["log_to_file"] = bool(cfg.get("log_to_file", False))
    raw_mode = raw.get("record_mode") if isinstance(raw, dict) else None
    if raw_mode is not None:
        mode = record_mode_value(raw_mode)
    elif isinstance(raw, dict) and "record_output" in raw:
        mode = "output" if bool(raw.get("record_output")) else "off"   # legacy bool migration
    else:
        mode = record_mode_value(cfg.get("record_mode", "off"))
    cfg["record_mode"] = mode
    cfg["record_output"] = mode != "off"
    cfg["ramp_up"] = bool(cfg.get("ramp_up", True))
    cfg["ramp_up_after_music"] = bool(cfg.get("ramp_up_after_music", True))
    cfg["use_overlap"] = bool(cfg.get("use_overlap", True))
    cfg["chunk_overlap"] = round(chunk_overlap_seconds(cfg), 2)
    cfg["warmup_whisper"] = bool(cfg.get("warmup_whisper", True))
    cfg["english_via_mt"] = bool(cfg.get("english_via_mt", True))
    cfg["mt_same_lang_bypass"] = same_lang_bypass_mode(cfg.get("mt_same_lang_bypass", "off"))
    cfg["mt_30b_full_gpu"] = bool(cfg.get("mt_30b_full_gpu", False))
    cfg["raw_bypass"] = bool(cfg.get("raw_bypass", False))
    cfg["harmochrono_bed"] = bool(cfg.get("harmochrono_bed", True))
    cfg["harmo_stem_bus_v2"] = bool(cfg.get("harmo_stem_bus_v2", False))
    cfg["harmo_scene_router"] = bool(cfg.get("harmo_scene_router", False))
    cfg["music_gate_early_speech_exit"] = bool(cfg.get("music_gate_early_speech_exit", False))
    cfg["music_gate_speech_exit_windows"] = int(max(1, min(40, round(_as_float(cfg.get("music_gate_speech_exit_windows"), 10)))))
    cfg["music_passthrough"] = bool(cfg.get("music_passthrough", False))
    cfg["music_ramp_enabled"] = bool(cfg.get("music_ramp_enabled", False))
    cfg["music_ramp_start_percent"] = int(round(max(0.0, min(100.0, _as_float(cfg.get("music_ramp_start_percent"), 10.0)))))
    cfg["music_ramp_hold_seconds"] = round(max(0.0, min(120.0, _as_float(cfg.get("music_ramp_hold_seconds"), 15.0))), 2)
    cfg["music_ramp_seconds"] = round(max(0.1, min(8.0, _as_float(cfg.get("music_ramp_seconds"), 2.0))), 2)
    cfg["tts_level_match"] = bool(cfg.get("tts_level_match", True))
    cfg["tts_live_catchup"] = bool(cfg.get("tts_live_catchup", True))
    cfg["tts_live_catchup_max_age_s"] = round(max(3.0, min(120.0, _as_float(cfg.get("tts_live_catchup_max_age_s"), 20.0))), 1)
    cfg["speech_guided_vad"] = bool(cfg.get("speech_guided_vad", True))
    cfg["incident_bundles"] = bool(cfg.get("incident_bundles", True))
    cfg["incident_ring_seconds"] = round(max(10.0, min(180.0, _as_float(cfg.get("incident_ring_seconds"), 60.0))), 1)
    cfg["incident_min_interval_s"] = round(max(5.0, min(3600.0, _as_float(cfg.get("incident_min_interval_s"), 180.0))), 1)
    cfg["incident_keep"] = int(round(max(1.0, min(100.0, _as_float(cfg.get("incident_keep"), 10.0)))))
    cfg["mt_model"] = str(cfg.get("mt_model") or "Q8_0").strip()
    cfg["tts_quant"] = tts_quant_key(cfg.get("tts_quant"))
    cfg["update_repo"] = str(cfg.get("update_repo") or "").strip()
    cfg["update_target"] = str(cfg.get("update_target") or "").strip()
    cfg["update_manifest_url"] = str(cfg.get("update_manifest_url") or "").strip()
    cfg["volume"] = int(round(max(0.0, min(100.0, _as_float(cfg.get("volume"), 100.0)))))
    cfg["background_volume"] = int(round(max(0.0, min(100.0, _as_float(cfg.get("background_volume"), 100.0)))))
    cfg["playback_speed"] = clamp_playback_speed(cfg.get("playback_speed", 1.0))
    ul = str(cfg.get("ui_lang") or "auto").strip().lower()
    cfg["ui_lang"] = ul if (ul == "auto" or ul in ui_lang_codes) else "auto"
    cfg["lang_lock"] = bool(cfg.get("lang_lock", True))
    if cfg["mt_same_lang_bypass"] != "off":
        cfg["lang_lock"] = False       # bypass needs unlocked Auto to detect a new language
    cfg["capture_mode"] = str(cfg.get("capture_mode") or "app").strip().lower()
    if cfg["capture_mode"] not in ("app", "loopback", "mic"):
        cfg["capture_mode"] = "app"
    cfg["mic_device"] = str(cfg.get("mic_device") or "").strip()
    cfg["mic_bleed_guard"] = bool(cfg.get("mic_bleed_guard", False))
    cfg["auto_reset_voices"] = bool(cfg.get("auto_reset_voices", False))
    cfg["auto_reset_seconds"] = int(round(live_auto_reset_seconds(cfg)))
    cfg["auto_reset_graceful"] = bool(cfg.get("auto_reset_graceful", True))
    return cfg
