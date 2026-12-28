"""Qwen3-TTS-12Hz-1.7B-Base GGUF quant catalog (Q8_0 / IQ4_XS / Q4_K_M)."""
from __future__ import annotations

DEFAULT_TTS_QUANT = "Q8_0"
TTS_MMPROJ_FILE = "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"
TTS_MMPROJ_SIZE = 446422912
TTS_MMPROJ_REPO = "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF"

TTS_MODELS = {
    "Q8_0": {
        "label": "Qwen3-TTS-1.7B Q8_0",
        "file": "Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
        "size": 1847874400,
        "repo": "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF",
        "dl": "~1.72 GB",
        "vram": "~2.2 GB",
        "note": "Highest quality (default)",
    },
    "IQ4_XS": {
        "label": "Qwen3-TTS-1.7B IQ4_XS",
        "file": "Qwen3-TTS-12Hz-1.7B-Base.i1-IQ4_XS.gguf",
        "size": 929019616,
        "repo": "mradermacher/Qwen3-TTS-12Hz-1.7B-Base-i1-GGUF",
        "dl": "~886 MiB",
        "vram": "~1.5 GB",
        "note": "Recommended low-VRAM pick (~half Q8 size, near/above Q4_K_M quality); "
                "avoid on NVIDIA Blackwell sm_120/RTX 50-series (use Q4_K_M or Q8_0 instead).",
    },
    "Q4_K_M": {
        "label": "Qwen3-TTS-1.7B Q4_K_M",
        "file": "Qwen3-TTS-12Hz-1.7B-Base.i1-Q4_K_M.gguf",
        "size": 1035966176,
        "repo": "mradermacher/Qwen3-TTS-12Hz-1.7B-Base-i1-GGUF",
        "dl": "~988 MiB",
        "vram": "~1.6 GB",
        "note": "Compatibility fallback; safe choice on Blackwell sm_120/older GPU kernels.",
    },
}


def tts_quant_key(value) -> str:
    """Normalize a saved/config TTS quant key; unknown/missing falls back to Q8_0."""
    v = str(value or "").strip()
    if v in TTS_MODELS:
        return v
    low = v.lower().replace("-", "_")
    for key in TTS_MODELS:
        if key.lower() == low:
            return key
    aliases = {"q4km": "Q4_K_M", "q4_k_m": "Q4_K_M", "iq4xs": "IQ4_XS", "iq4_xs": "IQ4_XS",
               "q8": "Q8_0", "q8_0": "Q8_0"}
    return aliases.get(low, DEFAULT_TTS_QUANT)


def tts_model_meta(key=None) -> dict:
    """Metadata copy for a Qwen3-TTS quant key."""
    return dict(TTS_MODELS[tts_quant_key(key)])


def parse_compute_cap(value) -> float | None:
    try:
        if value is None:
            return None
        s = str(value).strip().lower()
        if not s:
            return None
        if s.startswith("sm_"):
            s = s[3:]
        return float(s)
    except Exception:
        return None


def is_blackwell(value) -> bool:
    """True for NVIDIA Blackwell compute capability >= 12.0 (RTX 50-series/sm_120 etc.)."""
    cc = parse_compute_cap(value)
    return cc is not None and cc >= 12.0


def iq4_xs_needs_warning(quant_key, compute_cap) -> bool:
    return tts_quant_key(quant_key) == "IQ4_XS" and is_blackwell(compute_cap)
