# Qwen3-TTS-12Hz-1.7B-Base quants (OpenDub)

Reference for Qwen3-TTS quant options in Setup / Models and adaptive first-run recommendations.
Source repos:
- i1 quants: [mradermacher/Qwen3-TTS-12Hz-1.7B-Base-i1-GGUF](https://huggingface.co/mradermacher/Qwen3-TTS-12Hz-1.7B-Base-i1-GGUF) (Apache-2.0)
- Q8_0 / mmproj: [ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF](https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF)

## OpenDub catalog

| Key | File | Size | Download | Notes |
|---|---|---:|---:|---|
| **Q8_0** | `Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` | 1,847,874,400 B | ~1.72 GB | Highest quality; default on larger systems |
| **IQ4_XS** | `Qwen3-TTS-12Hz-1.7B-Base.i1-IQ4_XS.gguf` | 929,019,616 B | ~886 MiB | **Recommended low-VRAM pick**; roughly half Q8 size, quality near/above Q4_K_M per release notes/community reports. Avoid on NVIDIA Blackwell sm_120. |
| **Q4_K_M** | `Qwen3-TTS-12Hz-1.7B-Base.i1-Q4_K_M.gguf` | 1,035,966,176 B | ~988 MiB | Safe compatibility fallback; use instead of IQ4_XS on Blackwell / older GPU kernels. |

Shared companion for every backbone quant: `mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` (446,422,912 B, from the ggml-org repo).

SHA-256 of local copies verified 2026-12-27/28:
- Q8_0: `ac7931aeb2e7aad1a6ed6602d353a5679c9d096b18ce8204ac730a8408d572e1`
- IQ4_XS: `6b0e9752e98f5cabcd9e4acf734c5750c92e40a4abc1d0c9cb87d318b4ed4b2e`
- Q4_K_M: `19d6f48b18478645be60f412f1ce581a2056419e606b974ee22c0f88b0e81769`

## Blackwell (RTX 50-series / sm_120) warning

IQ4_XS CUDA kernels have known issues on Blackwell (sm_120): llama.cpp/x86 GPU kernels can produce incorrect results or fall back to slower paths for IQ4_XS codebook lookups. On Blackwell choose **Q4_K_M** (or Q8_0). OpenDub:
- recommends Q4_K_M instead of IQ4_XS when compute capability >= 12.0 is detected;
- shows a warning and offers Q4_K_M if IQ4_XS is selected manually on Blackwell;
- marks IQ4_XS in the dropdown on Blackwell.

Other compatibility notes: older GPU kernels/embedded targets may also prefer Q4_K_M; Vulkan generic paths for IQ4_XS were much slower before dedicated kernels.

## NVFP4 (future note)

Blackwell has native NVFP4 tensor-core support and can be ~1.9x faster for long-context prefill in RTX 5090 reports, but NVFP4 is a different quantization family requiring a recent `llama.cpp` build (NVFP4 GGUF support via PR #19769 and later), with mixed W4A4/W4A16 behavior and no TTS NVFP4 weights available for this model yet. Not an OpenDub option now; treat as a future Blackwell-specific speed path only after validating a compatible TTS model and runtime.

## Adaptive recommendation policy (`scripts/model_recommend.py`)

| Detected hardware | Whisper | Qwen3-TTS | Hy-MT3 | Optional models in Recommended defaults |
|---|---|---|---|---|
| >= 15 GB VRAM | large-v3 | Q8_0 | Q8_0 | Included |
| >= 10 GB VRAM (e.g. 12 GB) | medium | Q8_0 | Q8_0 | Included |
| 8 GB / no NVIDIA / tighter | small | **IQ4_XS** (Q4_K_M on Blackwell sm_120) | Q4_K_M | Core only (optional download on demand) |

First launch offers two choices: **Recommended defaults** applies this policy and downloads the recommended setup; **Customize** opens Setup / Models. Setup / Models lets you switch the Qwen3-TTS, Whisper, and Hy-MT3 dropdowns, download/delete individual items, and delete non-default quants.

## Still to verify

Actual TTS audio A/B (voice naturalness/clarity, generation timings, VRAM) for IQ4_XS vs Q4_K_M vs Q8_0 on the deployed llama.cpp runtime; avoid GPU probing while live dubbing is active. Q8_0 remains the safety default on larger systems until A/B is recorded.
