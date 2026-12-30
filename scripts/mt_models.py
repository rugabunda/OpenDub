"""Official Hy-MT3 GGUF translator model catalog and launch-budget helpers."""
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
        "kind": "dense",
    },
    "Q4_K_M": {
        "label": "Hy-MT3-1.8B Q4_K_M",
        "file": "Hy-MT3-1.8B-Q4_K_M.gguf",
        "size": 1348432160,
        "url": "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
        "dl": "~1.29 GB",
        "vram": "~1.7 GB",
        "note": "Near-Q8 quality; faster, ~0.5 GB less VRAM",
        "kind": "dense",
    },
    "7B_Q4_K_M": {
        "label": "Hy-MT3-7B Q4_K_M",
        "file": "Hy-MT3-7B-Q4_K_M.gguf",
        "size": 5145531232,
        "url": "https://huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-Q4_K_M.gguf",
        "dl": "~4.79 GiB",
        "vram": "~5.6 GB",
        "note": ("Optional larger 7B; works on 12 GB with Whisper medium (~93.8% VRAM measured live); "
                 "best on 16 GB+ with large-v3 (~98.7% on 12 GB with large-v3)"),
        "kind": "dense",
    },
    "30B_A3B_Q4_K_M": {
        "label": "Hy-MT3-30B-A3B Q4_K_M",
        "file": "Hy-MT3-30B-A3B-Q4_K_M.gguf",
        "size": 19502694048,
        "url": "https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/resolve/main/Hy-MT3-30B-A3B-Q4_K_M.gguf",
        "dl": "~18.17 GiB",
        "vram": "~3.8-11.4 GB (auto cache)",
        "note": ("Optional 30B MoE; CUDA uses CPU experts + an auto-sized GPU cache (~90-94% VRAM budget), "
                 "live on 12 GB (~1.3-1.6 s/chunk) and faster on 24 GB+"),
        "kind": "moe",
    },
}

# Measured peak GPU memory (MiB, including Windows desktop; RTX 3080 Ti 12 GB, 2026-12-29)
# for each Qwen3-TTS quant + faster-whisper size while live. Used to reserve room for the
# rest of a session before sizing the 30B MoE GPU expert cache.
_LIVE_STACK_PEAK_MIB = {
    "Q8_0": {"large-v3": 8286, "medium": 6662, "small": 5518},
    "IQ4_XS": {"large-v3": 7498, "medium": 5970, "small": 4858},
    "Q4_K_M": {"large-v3": 7710, "medium": 6086, "small": 4942},
}
DEFAULT_LIVE_STACK_PEAK_MIB = 8286

# 30B-A3B MoE launch tuning (measured 2026-12-29). CPU experts + a bounded GPU expert
# cache scales from 12 GB cards to workstations; 94% target leaves room for desktop/context.
MOE_BASE_VRAM_MIB = 2560
MOE_VRAM_TARGET_PCT = 94.0
MOE_CACHE_STEP_MIB = 128
MOE_CACHE_MAX_MIB = 16384
MOE_CPU_SHARE = "0.6"
# 30B-A3B default GPU expert cache by total VRAM (user-chosen safe defaults; 12 GB keeps
# the measured live budget formula). Override exactly via `mt_moe_cache_mib`.
MOE_CACHE_VRAM_DEFAULTS_MIB = (
    (32768, 10240),
    (24576, 8192),
    (16384, 4096),
)
MOE_FULL_GPU_OVERHEAD_MIB = 1024
MOE_FULL_GPU_HEADROOM_MIB = 512
GPU_DEMUCS_PEAK_MIB = 8394        # measured Demucs CUDA peak (incl. desktop; needs ~8.4 GB free)


MT_MODEL_DISPLAY_KEYS = {
    "Q8_0": "1.8B_Q8_0",
    "Q4_K_M": "1.8B_Q4_K_M",
    "7B_Q4_K_M": "7B_Q4_K_M",
    "30B_A3B_Q4_K_M": "30B_A3B_Q4_K_M",
}


def mt_model_display_key(key=None) -> str:
    """User-facing dropdown key with explicit model size (saved keys stay backward compatible)."""
    k = mt_model_key(key)
    return MT_MODEL_DISPLAY_KEYS.get(k, k)


def mt_model_key(value) -> str:
    """Normalize a saved/config model key; unknown/missing falls back to the Q8_0 default."""
    v = str(value or "").strip()
    if v in MT_MODELS:
        return v
    low = v.lower()
    for key in MT_MODELS:
        if key.lower() == low:
            return key
    norm = low.replace("-", "_").replace(" ", "_")
    aliases = {
        "7b": "7B_Q4_K_M",
        "hy_mt3_7b_q4_k_m": "7B_Q4_K_M",
        "30b": "30B_A3B_Q4_K_M",
        "30b_a3b": "30B_A3B_Q4_K_M",
        "hy_mt3_30b_a3b_q4_k_m": "30B_A3B_Q4_K_M",
    }
    if norm in aliases:
        return aliases[norm]
    for key in MT_MODELS:
        if key.lower().replace("-", "_") == norm:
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


def live_stack_peak_mib(whisper_model="large-v3", tts_quant="Q8_0") -> int:
    """Measured peak VRAM (MiB) of TTS + Whisper + desktop, used as the live reserve."""
    w = str(whisper_model or "large-v3").strip()
    if w not in ("large-v3", "medium", "small"):
        w = "large-v3"
    q = str(tts_quant or "Q8_0").strip().upper().replace("-", "_")
    if q == "IQ4XS":
        q = "IQ4_XS"
    table = _LIVE_STACK_PEAK_MIB.get(q) or _LIVE_STACK_PEAK_MIB["Q8_0"]
    return int(table.get(w, table["large-v3"]))


def normalize_moe_cache_override(value, max_mib=MOE_CACHE_MAX_MIB,
                                 step_mib=None) -> int | None:
    """Normalize manual `mt_moe_cache_mib`: None/''/'auto' -> auto; exact integer MiB clamped [0, max]."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto")):
        return None
    try:
        v = int(float(str(value).strip())) if isinstance(value, str) else int(value)
    except Exception:
        return None
    return max(0, min(int(max_mib), v))


def moe_cache_mib(total_vram_mb, reserve_mb=None, target_pct=MOE_VRAM_TARGET_PCT,
                  base_mib=MOE_BASE_VRAM_MIB, max_mib=MOE_CACHE_MAX_MIB, override_mib=None,
                  demucs_gpu=False) -> int:
    """GPU expert-cache MiB for the 30B MoE, filling the VRAM target without crowding live use.

    `override_mib` (config `mt_moe_cache_mib`) wins when set to a number (including 0 to
    disable the GPU expert cache); None/'auto' uses the automatic VRAM budget. `demucs_gpu`
    adds the measured ~8.4 GB Demucs CUDA peak to the reserve; the conservative tier defaults
    are also capped by the remaining budget so the cache never crowds GPU Demucs/the live stack.
    """
    ov = normalize_moe_cache_override(override_mib, max_mib=max_mib)
    if ov is not None:
        return ov
    try:
        total = float(total_vram_mb)
    except Exception:
        return 0
    if total <= 0:
        return 0
    try:
        reserve = float(DEFAULT_LIVE_STACK_PEAK_MIB if reserve_mb is None else reserve_mb)
        if demucs_gpu:
            reserve += float(GPU_DEMUCS_PEAK_MIB)
        target = float(target_pct)
        base = float(base_mib)
    except Exception:
        return 0
    budget = total * target / 100.0 - reserve - base
    if budget < MOE_CACHE_STEP_MIB:
        formula = 0
    else:
        formula = int(budget // MOE_CACHE_STEP_MIB) * MOE_CACHE_STEP_MIB
    formula = max(0, min(formula, int(max_mib)))
    for min_vram, default_cache in MOE_CACHE_VRAM_DEFAULTS_MIB:
        if total >= min_vram:
            return max(0, min(int(default_cache), formula))
    return formula


def moe_full_gpu_required_mib(key="30B_A3B_Q4_K_M", reserve_mb=None, demucs_gpu=False) -> int:
    """Conservative VRAM needed to put all 30B MoE weights on GPU with the live stack."""
    spec = mt_model_meta(key)
    try:
        reserve = float(DEFAULT_LIVE_STACK_PEAK_MIB if reserve_mb is None else reserve_mb)
    except Exception:
        reserve = float(DEFAULT_LIVE_STACK_PEAK_MIB)
    if demucs_gpu:
        reserve += float(GPU_DEMUCS_PEAK_MIB)
    reserve_i = int(reserve + (0 if reserve == int(reserve) else 1))
    weights_mib = (int(spec.get("size") or 0) + 1024 * 1024 - 1) // (1024 * 1024)
    return int(weights_mib + MOE_FULL_GPU_OVERHEAD_MIB + reserve_i)


def moe_full_gpu_fits(total_vram_mb, reserve_mb=None, key="30B_A3B_Q4_K_M", demucs_gpu=False) -> bool:
    """True when total VRAM covers full-GPU 30B plus live reserve and safety headroom."""
    try:
        total = float(total_vram_mb)
    except Exception:
        return False
    if total <= 0:
        return False
    return total >= (moe_full_gpu_required_mib(key, reserve_mb, demucs_gpu) + MOE_FULL_GPU_HEADROOM_MIB)


def demucs_gpu_fits_stack(total_vram_mb, reserve_mb=None, key="30B_A3B_Q4_K_M",
                          full_gpu=False) -> bool:
    """True when GPU Demucs (~8.4 GB peak) can coexist with the selected translator stack.

    Dense translators keep the existing behavior. For 30B: hybrid requires the 94% live budget
    to cover TTS/Whisper reserve + Demucs + MoE base; full-GPU requires the full-GPU fit check
    including Demucs.
    """
    if mt_model_meta(key).get("kind") != "moe":
        return True
    if full_gpu:
        return moe_full_gpu_fits(total_vram_mb, reserve_mb, key, demucs_gpu=True)
    try:
        total = float(total_vram_mb)
        reserve = float(DEFAULT_LIVE_STACK_PEAK_MIB if reserve_mb is None else reserve_mb)
    except Exception:
        return False
    if total <= 0:
        return False
    return total * MOE_VRAM_TARGET_PCT / 100.0 >= (reserve + GPU_DEMUCS_PEAK_MIB + MOE_BASE_VRAM_MIB)


def mt_extra_args(key=None, build=None, total_vram_mb=None, reserve_mb=None,
                  cache_override_mib=None, full_gpu=False, demucs_gpu=False) -> list:
    """Extra llama-server args for the selected translator model and runtime/VRAM budget."""
    spec = mt_model_meta(key)
    is_cuda = str(build or "").strip().lower().startswith("cuda")
    if spec.get("kind") == "moe" and is_cuda:
        if full_gpu and moe_full_gpu_fits(total_vram_mb, reserve_mb, key or "30B_A3B_Q4_K_M",
                                         demucs_gpu=demucs_gpu):
            return ["-ngl", "99"]
        cache = moe_cache_mib(total_vram_mb, reserve_mb, override_mib=cache_override_mib,
                              demucs_gpu=demucs_gpu)
        args = ["-ngl", "99", "-cmoe", "-lm", "none"]
        if cache > 0:
            args += ["--moe-cache-cpu-share", MOE_CPU_SHARE, "--moe-cache-mib", str(cache)]
        return args
    return ["-ngl", "99"]
