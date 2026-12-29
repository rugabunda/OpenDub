#!/usr/bin/env python3
"""Print the computed Hy-MT3 llama-server launch arguments and VRAM budget (no model loading).

Passive helper for users on 12/16/24/32+ GB GPUs to inspect auto vs manual `mt_moe_cache_mib` settings
and report their own hardware projections without loading Whisper, TTS, or Hy-MT3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_guard import query_gpu_memory  # noqa: E402
from mt_models import (  # noqa: E402
    MOE_BASE_VRAM_MIB, live_stack_peak_mib, moe_cache_mib, mt_extra_args, mt_model_meta,
    normalize_moe_cache_override,
)


def build_plan(mt_model="30B_A3B_Q4_K_M", whisper="large-v3", tts_quant="Q8_0",
               total_vram_mb=None, reserve_mb=None, override_mib=None, build="cuda") -> dict:
    meta = mt_model_meta(mt_model)
    is_cuda_moe = meta.get("kind") == "moe" and str(build or "").lower().startswith("cuda")
    eff_reserve = live_stack_peak_mib(whisper, tts_quant) if reserve_mb is None else int(reserve_mb)
    cache = moe_cache_mib(total_vram_mb, eff_reserve, override_mib=override_mib) if is_cuda_moe else None
    extra = mt_extra_args(mt_model, build=build, total_vram_mb=total_vram_mb,
                          reserve_mb=eff_reserve, cache_override_mib=override_mib)
    manual = normalize_moe_cache_override(override_mib)
    out = {
        "mt_model": meta["label"],
        "kind": meta.get("kind"),
        "build": build,
        "total_vram_mb": total_vram_mb,
        "reserve_mb": eff_reserve if is_cuda_moe else None,
        "cache_mode": ("manual" if manual is not None else "auto") if is_cuda_moe else "n/a",
        "cache_mib": cache,
        "moe_base_reserve_mib": MOE_BASE_VRAM_MIB if is_cuda_moe else 0,
        "formula_projected_peak_mib": (eff_reserve + MOE_BASE_VRAM_MIB + cache
                                      if (is_cuda_moe and total_vram_mb) else None),
        "extra_args": extra,
    }
    if out["formula_projected_peak_mib"] and total_vram_mb:
        out["formula_projected_peak_pct"] = round(
            100.0 * out["formula_projected_peak_mib"] / float(total_vram_mb), 1)
    out["note"] = ("Formula projection, not a measured peak. Measured reference on 12 GB RTX 3080 Ti "
                   "with Q8 TTS + large-v3: cache 640 -> 11,233 MiB (91.4%) peak standalone live pool.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mt-model", default="30B_A3B_Q4_K_M")
    ap.add_argument("--whisper", default="large-v3", choices=("small", "medium", "large-v3"))
    ap.add_argument("--tts-quant", default="Q8_0")
    ap.add_argument("--vram-mb", type=float, default=None,
                    help="GPU total VRAM in MiB (default: passive nvidia-smi query)")
    ap.add_argument("--reserve-mb", type=int, default=None, help="override measured TTS+Whisper reserve")
    ap.add_argument("--cache-mib", default=None, help="manual cache override MiB (0 disables, or auto)")
    ap.add_argument("--build", default="cuda", help="llama.cpp build tag (cuda..., vulkan, cpu)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    vram = args.vram_mb
    if vram is None:
        gpu = query_gpu_memory()  # passive nvidia-smi only; never creates CUDA context
        vram = gpu["memory_total_mib"] if gpu else None
    plan = build_plan(args.mt_model, args.whisper, args.tts_quant, vram,
                      reserve_mb=args.reserve_mb, override_mib=args.cache_mib, build=args.build)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        for k, v in plan.items():
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
