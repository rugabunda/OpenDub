"""Official Hy-MT3-1.8B GGUF translator model catalog (quant selection metadata)."""
from __future__ import annotations

DEFAULT_MT_MODEL = "Q8_0"

MT_MODELS = {
    "Q8_0": {
        "label": "Hy-MT3-1.8B Q8_0",
        "file": "Hy-MT3-1.8B-Q8_0.gguf",
        "size": 1908528448,
        "url": "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q8_0.gguf",
        "dl": "~1.82 GB",
        "vram": "~2.2 GB",
        "note": "Highest quality (default)",
    },
    "Q4_K_M": {
        "label": "Hy-MT3-1.8B Q4_K_M",
        "file": "Hy-MT3-1.8B-Q4_K_M.gguf",
        "size": 1348432160,
        "url": "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
        "dl": "~1.29 GB",
        "vram": "~1.7 GB",
        "note": "Near-Q8 quality; faster, ~0.5 GB less VRAM",
    },
}


def mt_model_key(value) -> str:
    """Normalize a saved/config model key; unknown/missing falls back to the Q8_0 default."""
    v = str(value or "").strip()
    if v in MT_MODELS:
        return v
    low = v.lower()
    for key in MT_MODELS:
        if key.lower() == low:
            return key
    return DEFAULT_MT_MODEL


def mt_model_meta(key=None) -> dict:
    """Metadata copy for a translator model key."""
    return dict(MT_MODELS[mt_model_key(key)])


def format_size(num_bytes) -> str:
    try:
        n = float(num_bytes)
    except Exception:
        return ""
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GiB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.0f} MiB"
    return f"{n:.0f} B"
