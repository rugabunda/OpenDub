"""Hardware-aware model/quant recommendations for OpenDub first-run setup."""
from __future__ import annotations

from tts_models import DEFAULT_TTS_QUANT, is_blackwell, tts_quant_key
from mt_models import DEFAULT_MT_MODEL, mt_model_key


def recommend_models(vram_mb=None, ram_mb=None, compute_cap=None) -> dict:
    """Pick a conservative model/quant combination for detected hardware.

    - >=15 GB VRAM: large-v3, Q8_0 TTS, Q8_0 Hy-MT3, optional extras included.
    - >=10 GB VRAM (e.g. 12 GB): medium, Q8_0 TTS, Q8_0 Hy-MT3, optional extras included.
    - 8 GB / no NVIDIA / tighter: small, IQ4_XS TTS (Q4_K_M on Blackwell sm_120),
      Q4_K_M Hy-MT3, core models only (optional models download on demand).

    Larger optional Hy-MT3 builds (7B_Q4_K_M, 30B_A3B_Q4_K_M) are selectable in
    Setup / Models and are never auto-selected/downloaded here.
    """
    blackwell = is_blackwell(compute_cap)
    try:
        v = float(vram_mb) if vram_mb is not None else None
    except Exception:
        v = None
    if v is not None and v >= 15 * 1024:
        tier = "high"
        whisper, tts, mt, include_optional = "large-v3", "Q8_0", "Q8_0", True
    elif v is not None and v >= 10 * 1024:
        tier = "standard"
        whisper, tts, mt, include_optional = "medium", "Q8_0", "Q8_0", True
    else:
        tier = "constrained"
        whisper = "small"
        tts = "Q4_K_M" if blackwell else "IQ4_XS"
        mt = "Q4_K_M"
        include_optional = False
    notes = []
    if blackwell and tier == "constrained":
        notes.append("Blackwell sm_120 detected: IQ4_XS skipped (Q4_K_M chosen instead).")
    if v is None:
        notes.append("No NVIDIA GPU detected: CPU-friendly small Whisper and lean quants selected.")
    return {
        "tier": tier,
        "whisper": whisper,
        "tts_quant": tts_quant_key(tts),
        "mt_model": mt_model_key(mt),
        "include_optional": include_optional,
        "blackwell": blackwell,
        "notes": notes,
    }


def default_lang_lock(vram_mb=None) -> bool:
    """Default for Auto source-language Lock: off on GPU, on for CPU-only."""
    try:
        return not (vram_mb is not None and float(vram_mb) > 0)
    except Exception:
        return True


def describe_recommendation(rec: dict) -> str:
    """One-line user-facing recommendation summary."""
    s = (f"Whisper {rec['whisper']}, Qwen3-TTS {rec['tts_quant']}, Hy-MT3 {rec['mt_model']}")
    if not rec.get("include_optional", False):
        s += " (core models only; optional features download on demand)"
    return s
