# Hy-MT3 larger models: 7B / 30B-A3B evaluation and 30B-A3B tuning guide

**Date:** 2026-12-29 · **Status:** implemented as optional models on `dev` (code commit `8a416f2`); default remains Hy-MT3-1.8B Q8_0.

This document records the evaluation of the larger Hy-MT3 GGUF builds (`Hy-MT3-7B-Q4_K_M` and `Hy-MT3-30B-A3B-Q4_K_M`) and the repeatable tuning policy for running the 30B-A3B MoE live on 12 GB and larger GPUs. It also triages community tuning tips so later work does not re-test known dead ends.

## 1. Catalog additions

| Catalog key | File | Size | Source |
|---|---|---:|---|
| `Q8_0` (default) | `Hy-MT3-1.8B-Q8_0.gguf` | 1,908,528,448 B (~1.82 GB) | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `Q4_K_M` | `Hy-MT3-1.8B-Q4_K_M.gguf` | 1,348,432,160 B (~1.29 GB) | [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) |
| `7B_Q4_K_M` | `Hy-MT3-7B-Q4_K_M.gguf` | 5,145,531,232 B (~4.79 GiB) | [tencent/Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) |
| `30B_A3B_Q4_K_M` | `Hy-MT3-30B-A3B-Q4_K_M.gguf` | 19,502,694,048 B (~18.17 GiB) | [tencent/Hy-MT3-30B-A3B-GGUF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) |

Both larger entries are selectable/downloadable/deletable in **Setup / Models** using the `mt_model` key. They are **not** auto-recommended or auto-selected; `recommend_models()` continues to pick 1.8B Q8_0 on all GPU tiers so existing installs do not suddenly download 4.8–18.2 GiB files. Disk needs grow accordingly.

## 2. Test machine and methodology

- **Host:** Windows, 13th Gen Intel Core i7-13700K (24 logical CPUs), 63.8 GiB RAM, NVIDIA RTX 3080 Ti 12 GB (sm_86), driver 621.47, desktop idle ~0.6–0.9 GiB VRAM.
- **Runtime:** installed `llama-cpp/llama-server.exe` build `b13705` (CUDA 13.5), which already includes built-in MoE expert cache options (`-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`).
- **Speed/VRAM inputs:** six fixed captured Arabic transcript chunks (the first six manifest speech items), production prompt, greedy `temperature=0`, `-c 2048`, `-np 1`, `--jinja`; chunk lengths and generated lengths vary, so min/max and generated tok/s matter more than single runs.
- **Continuous VRAM measurement:** an NVML background sampler polled `nvidia-smi`/NVML every **150 ms** across server load and every request; each result is the **peak** VRAM, not the value after a request finished. Earlier load-only VRAM snapshots under-reported peaks (e.g. standalone cache 8704 looked like 93.8% at load but peaked at **96.7%** during inference).
- **Live stack:** Qwen3-TTS Q8_0 server with the app’s normal `-c 4096 -np 1` flags + faster-whisper `large-v3` CUDA float16 + the 30B/7B server, all resident at once. Reserve probes repeated this for all three TTS quants and Whisper `large-v3`/`medium`/`small`.
- **Artifacts (untracked):** `D:\AI\Audio\Zen-Audio\recordings\mt-bench-20261229\`
  - `big-bench\big_benchmark_results.json` — 40-item quality run for 7B/30B
  - `vram-verified\standalone_30b_results.json` — continuous-VRAM standalone 30B sweep
  - `live-combined-vram\live_combined_vram_results.json` — continuous-VRAM live stack
  - `live-variants-vram\live_variants_results.json` — cache 640/768, 7B partial offload
  - `live-reserve-vram\reserve_vram_results.json` — TTS/Whisper reserve table
  - `integration\integration_30b.json` — actual installed `MTTServer` launch/translation/stop

## 3. Quality results

Forty Arabic speech chunks, same prompt/references as the 2026-12-28 context benchmark (references are `large-v3` direct-translate proxies, not human gold). Greedy decoding.

| Model | Mean F1 (40 items) | vs Q8_0 (>0.01) better / worse / tied | Drones hard case | Headlines hard case |
|---|---:|---|---|---|
| 1.8B Q8_0 (default) | .5970 | — | "missiles" | "leaders" |
| 1.8B Q4_K_M | .5916 | — | "missiles" | "headings" |
| **7B Q4_K_M** | **.5917** | 19 / 17 / 4 | **"drone attack"** | **"headlines"** |
| **30B-A3B Q4_K_M** | **.6011** | 18 / 18 / 4 | **"attacked by drones"** | **"headlines"** |

- **Hard-case win without a glossary:** both larger models translate the ambiguous drones sentence and the 19:56 headlines sentence correctly out of the box, where 1.8B Q8/Q4 miss both (the existing `models/mt_glossary.txt` fix is still useful for 1.8B).
- **Overall F1 is nearly flat:** 7B is statistically indistinguishable from 1.8B Q4/Q8; 30B is only +.004 F1 over 1.8B Q8 with balanced per-item wins/losses. Do **not** promise a broad quality jump; the larger builds are for hard-case terminology/nuance and optional capability, while Q8_0 remains the safe default.
- **Limits:** one stream, proxy reference F1, greedy vs app temperature .7, no human review of large-model outputs yet.

## 4. Speed and peak VRAM

### 4.1 Standalone 30B-A3B on 12 GB (no TTS/Whisper)

Base args: `-ngl 99 -cmoe -lm none --moe-cache-cpu-share 0.5` plus the cache shown. `--moe-cache-cpu-share` was later set to 0.6 in the implementation after the follow-up live tests below.

| Configuration | Peak VRAM (MiB) | Peak % of 12 GiB | Added vs idle | Avg latency (s) | Gen tok/s | Note |
|---|---:|---:|---:|---:|---:|---|
| no cache (`-cmoe` only) | ~3,261 at load* | ~26.5% | ~2.6 GB | ~2.1 | 22–32 | baseline before continuous sweep |
| cache 512 | 3,695 | 30.1% | 3,041 | 1.450 | 25–27 | low fill, no speed benefit |
| cache 768 | 3,949 | 32.1% | 3,295 | 1.446 | 25–28 | |
| cache 1024 | 4,205 | 34.2% | 3,551 | 1.528 | 23–29 | |
| cache 4096 | 7,274 | 59.2% | 6,620 | 0.993 | 41–48 | |
| **cache 8192** | **11,372** | **92.5%** | **10,717** | **0.737** | **52–71** | **best safe standalone fill on 12 GB** |
| cache 8704 | 11,884 | 96.7% | 11,229 | 0.709 | 55–73 | too tight; +0.03 s gain only |
| auto `--moe-cache-fit` | 10,902 | 88.7% | 10,247 | 0.757 | 52–69 | slightly slower/less full than manual 8192 |
| plain `-ngl 99` (no `-cmoe`) | 12,127 | 98.7% | 11,472 | 3.142 | 10–11 | **bad**: full-offload spill, near-OOM, 4× slower |

\* `cmoe`-only row is from the earlier load-probe JSON; all other rows are continuous-sampled.

**Key finding:** selective expert offload (`-cmoe`) is what makes 30B viable on 12 GB. Plain `-ngl 99` pegs VRAM at ~99% and collapses to ~10 tok/s. Target **~92% peak** for standalone 12 GB; do not use 8704 MiB cache there.

### 4.2 Live stack: Q8_0 TTS + Whisper large-v3 + translator

TTS + Whisper baseline peak: **8,286 MiB (67.4%)** (steady ~8,030 MiB). All 30B rows use `-ngl 99 -cmoe -lm none`, cache shown, and end-to-end request latency includes prompt processing + generation.

| Translator configuration | Peak VRAM (MiB) | Peak % | Avg latency (s) | Gen tok/s | Assessment |
|---|---:|---:|---:|---:|---|
| 30B cache 512, cpu-share .5 | 11,064 | 90.0% | 1.628 | 22.0–24.5 | safe, slower |
| 30B cache 640, cpu-share .5 | 11,191 | 91.1% | 1.592 | 22.8–26.2 | safe |
| **30B cache 640, cpu-share .6** | **11,233** | **91.4%** | **1.443** | **25.0–28.6** | **selected auto policy on 12 GB** |
| 30B cache 768, cpu-share .5 | 11,322 | 92.1% | 1.442 | 25.8–28.2 | safe |
| 30B cache 768, cpu-share .6 | 11,361 | 92.5% | 1.331 | 28.6–30.5 | fastest under 94% |
| 30B cache 1024, cpu-share .5 | 11,574 | 94.2% | 1.500 | 23.6–28.3 | at target ceiling |
| 30B cache 1024, cpu-share .6 | 11,574 | 94.2% | 1.420 | 27.8–29.8 | slightly above 94% target |
| 30B cache 1024, cpu-share 0 | 11,576 | 94.2% | 1.503 | 24.5–26.9 | cpu-share helps live |
| 7B full `-ngl 99` | 12,130 | **98.7%** | 0.240 | 104–121 | fast but **unsafe/tight on 12 GB live** |
| 7B `-ngl 24` (partial) | 12,172 | 99.1% | 1.099 | 26–31 | still near-OOM |
| 7B `-ngl 20` (partial) | 11,682 | 95.1% | 1.482 | 17–20 | no benefit vs 30B |
| 7B `-ngl 16` (partial) | 11,092 | 90.3% | 1.726 | 14–17 | fits, but slower than 30B |

**Key findings:**
- 7B is excellent on **16 GB+** cards (full GPU, ~0.24 s/chunk live), but on this 12 GB stack it peaks at ~98.7% — only ~160 MiB headroom — so it is **not recommended on 12 GB with Q8 TTS + large-v3**. Partial layer offload does not beat 30B hybrid.
- 30B-A3B with CPU experts + a 640–768 MiB GPU cache is **live-capable on 12 GB** (~1.3–1.6 s/chunk; ~27–30 tok/s). CPU share 0.6 improved average latency ~5–10% over default 0 in repeated live tests.
- 30B standalone (no TTS/Whisper) can use an **8,192 MiB cache**: 0.737 s avg and 92.5% peak. The app uses the smaller live-budget cache automatically because TTS/Whisper are required in a live dub.

### 4.3 Live reserve table (measured peak MiB including desktop)

Continuous-sampled peak VRAM for Qwen3-TTS + faster-whisper while loaded/warmed; desktop idle measured ~628 MiB in this run.

| TTS quant (steady alone) | Whisper large-v3 | Whisper medium | Whisper small |
|---|---:|---:|---:|
| Q8_0 (4,689) | **8,286** (steady 8,030) | **6,662** (steady 6,534) | **5,518** |
| IQ4_XS (4,226) | **7,498** (steady 7,338) | **5,970** (steady 5,842) | **4,858** |
| Q4_K_M (4,342) | **7,710** (steady 7,454) | **6,086** (steady 5,958) | **4,942** |

## 5. Launch policy and scaling to other machines

### 5.1 Implemented policy (`scripts/mt_models.py`)

- Dense models (1.8B Q8_0/Q4_K_M, 7B Q4_K_M): `-ngl 99` (standard). The 7B is intended for 16 GB+ GPUs or lighter live stacks.
- 30B-A3B on **CUDA** (`detect_llama_build()` starts with `cuda`):
  ```
  -ngl 99 -cmoe -lm none [--moe-cache-cpu-share 0.6 --moe-cache-mib N]
  ```
  - Reserve = measured peak for the selected TTS quant + Whisper size (`live_stack_peak_mib`).
  - Defaults by total VRAM: 12 GB keeps the measured live budget `floor((total*0.94 - reserve - 2560)/128)*128` (640 MiB with Q8 TTS + large-v3); 16 GB → **4096 MiB**; 24 GB → **8192 MiB**; 32 GB+ → **10240 MiB** (user-chosen conservative defaults; unverified on those GPUs).
  - Manual override `mt_moe_cache_mib` is an **exact** integer MiB (clamped `0..16384`; no rounding). Editable in Setup / Models → 30B-A3B MoE GPU cache customization when 30B is selected.
  - If no cache fits, only `-cmoe` is used (safe, slower); if total VRAM is unknown, no cache is guessed.
  - **Full GPU checkbox** (`mt_30b_full_gpu` in config): when checked and VRAM fits, launches `-ngl 99` with no CPU experts/cache. Fit check: model file MiB (18,600) + 1,024 overhead + live reserve + 512 headroom; e.g. ~28,422 MiB needed with Q8 TTS + large-v3, so 32 GB+ fits and 16/24 GB cards show it greyed out. Insufficient VRAM safely falls back to hybrid args.
  - **GPU Demucs accounting:** when background separation is enabled on CUDA, the measured Demucs CUDA peak (~8,394 MiB, needs ~8.4 GB free VRAM) is added to the live reserve for auto cache sizing and full-GPU fit checks. Auto cache is capped by the remaining 94% budget, so 12 GB small/IQ4 + GPU Demucs yields 0 cache; 24 GB Q8+large + GPU Demucs yields 3,840 MiB; 32 GB+ stays at the 10,240 MiB default. If GPU Demucs cannot coexist with the current translator stack (e.g. 30B on 12/16 GB), it is greyed out in Setup / Models and auto-falls back to CPU Demucs (with a log line) instead of starving the translator. Full GPU 30B + GPU Demucs needs ~36 GB total, so on 32 GB use CPU Demucs with full-GPU 30B.
- 30B-A3B on **Vulkan/CPU**: standard `-ngl 99` only (the hybrid CPU-expert/expert-cache flags are only auto-enabled for CUDA builds). High-VRAM Vulkan users can still run it full-GPU; low-VRAM Vulkan/CPU 30B is not tested/recommended.
- The app logs the ready line with launch detail, e.g. `translator server ready ✓ (Hy-MT3-30B-A3B Q4_K_M, MoE CPU experts + 640 MiB GPU cache)`.

### 5.2 Derived cache sizes (formula projections)

Using the measured reserve table above and the 94% target; only the 12 GB Q8+large live case was physically tested (cache 640 → **91.4% measured peak**).

| Total VRAM | TTS + Whisper selection | Reserve MiB | Auto cache MiB | Projected max total* |
|---:|---|---:|---:|---:|
| 8 GB | Q4_K_M + small | 4,942 | 128 | ~93.1% |
| 8 GB | Q8_0 + large-v3 | 8,286 | 0 | reserve+base > 8 GB (not viable) |
| 12 GB | Q8_0 + large-v3 | 8,286 | **640** | ~93.5% |
| 12 GB | Q8_0 + medium | 6,662 | 2,304 | ~93.8% |
| 12 GB | Q8_0 + small | 5,518 | 3,456 | ~93.9% |
| 12 GB | IQ4_XS + large-v3 | 7,498 | 1,408 | ~93.3% |
| 12 GB | Q4_K_M + large-v3 | 7,710 | 1,280 | ~94.0% |
| 16 GB | Q8_0 + large-v3 | 8,286 | 4,096 | ~91.2% |
| 24 GB | Q8_0 + large-v3 | 8,286 | 8,192 | ~77.5% |
| 32 GB+ | Q8_0 + large-v3 | 8,286 | 10,240 | ~64.3% on 32 GB; full-GPU checkbox available |

\* Projected max = reserve + 2,560 + cache; actual peak can be lower because the reserve includes a transient warm-up peak. 16/24/32 GB defaults are **unverified conservative defaults**, not measured on those GPUs; the 32 GB+ full-GPU mode is also projected (~28.4 GB required with Q8 TTS + large-v3).

**RAM/disk notes:** the 30B Q4_K_M file is ~18.2 GiB and CPU experts are read from system RAM; 64 GB RAM was tested. 32 GB RAM may work with the model cached and little else running; much less RAM risks mmap/disk thrash. Keep ~20 GB free disk for the download plus temp space. Download is resumable via the standard Setup/Models path.

**Manual launch examples** (adjust model path/port; add `--api-key` as OpenDub does or run only locally):
```bat
:: 12 GB live default auto policy (matches OpenDub)
llama-server.exe -m models\Hy-MT3-30B-A3B-Q4_K_M.gguf -c 2048 -np 1 --jinja ^
  -ngl 99 -cmoe -lm none --moe-cache-cpu-share 0.6 --moe-cache-mib 640

:: 12 GB standalone (no TTS/Whisper), fast 92.5% fill
llama-server.exe -m models\Hy-MT3-30B-A3B-Q4_K_M.gguf -c 2048 -np 1 --jinja ^
  -ngl 99 -cmoe -lm none --moe-cache-cpu-share 0.6 --moe-cache-mib 8192

:: 24 GB live (Q8 TTS + large-v3) default cache
llama-server.exe -m models\Hy-MT3-30B-A3B-Q4_K_M.gguf -c 2048 -np 1 --jinja ^
  -ngl 99 -cmoe -lm none --moe-cache-cpu-share 0.6 --moe-cache-mib 8192

:: 32 GB+ full GPU mode (no CPU experts; checkbox "Offload everything to GPU")
llama-server.exe -m models\Hy-MT3-30B-A3B-Q4_K_M.gguf -c 2048 -np 1 --jinja -ngl 99
```

**Verifying a different machine:** close GPU-heavy apps; start the full stack; sample VRAM continuously (not just after load), e.g. `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -lms 200`; raise cache in 128–256 MiB steps only while peak stays comfortably below **94%** and leave ≥0.5–0.7 GB headroom for desktop/browser growth. The tested 12 GB machine had ~0.6–0.9 GB desktop usage; extra desktop VRAM should reduce the cache budget accordingly (or lower Whisper/TTS quant).

## 6. Community tips triage (2026-12-29)

A community summary for “Hy-MT3-30B on Windows 12 GB VRAM + 64 GB RAM” was reviewed. What to keep and what to discard:

**Kept / verified or already built in**
- **Keep always-active layers on GPU, experts offloaded** — this is exactly `-ngl 99 -cmoe` (CPU experts, attention/shared layers on GPU), and it is the core reason 30B runs at all on 12 GB. Plain `-ngl 99` was ~10–11 tok/s at 98.7% VRAM; `-cmoe` + cache 8192 standalone reached 52–71 tok/s at 92.5%.
- **GPU-resident expert cache** — the tips suggest a custom PR for an expert LRU cache; our installed `b13705` runtime already ships this as `--moe-cache-mib`, plus `--moe-cache-cpu-share` and `--moe-cache-fit`. No custom build/patch is needed. Measured `--moe-cache-mib` scaling is in §4.1–4.2.
- **`--moe-cache-cpu-share`** — not in the tips but tested here: 0.6 gave the best constrained live times (640 MiB: 1.443 s vs 1.592 s; 768 MiB: 1.331 s vs 1.442 s).
- **Single slot `-np 1` and modest context** — already used; OpenDub uses `-c 2048` because each translation chunk is short, not 8K. No KV-cache quantization is needed at 2K.
- **Leave VRAM headroom / watch the “VRAM cliff”** — confirmed. 8704 cache peaked 96.7% and full `-ngl 99` peaked 98.7%; both are close to the edge with little gain over 8192 (standalone) or 640–768 (live). Keep peak ≤94% (ideally ~91–93%) and monitor during inference.
- **64 GB system RAM** — appropriate; CPU experts live in RAM and the model is ~18.2 GiB.

**Considered, not enabled by default (redundant or untested)**
- `--override-tensor "blk\....\.ffn_.*=CPU"` — equivalent selective expert offload is simpler with built-in `-cmoe`; regex override was not benchmarked and is unnecessary for this model/runtime.
- `--n-cpu-moe N` — alternative partial expert offload; `-cmoe` + bounded cache already gives fine-grained control and tested results. Unverified here.
- `--moe-cache-fit` — works (88.7% peak, 0.757 s standalone) but manual 8192 was faster and fuller (92.5%, 0.737 s). The app uses the explicit budget formula for predictable live headroom.
- `-lm none` — kept for CUDA MoE launches (avoids mmap/tensor-override overhead; used in all measured 30B cache runs).
- `-fa on`, KV quantization `-ctk q4_0 -ctv q4_0`, higher context `-c 8192` — **not adopted or benchmarked**; current runtime/context was stable and 8K context would consume more VRAM without helping short-chunk translation.
- `--moe-stream` / disk streaming — irrelevant here (model fits in 64 GB RAM) and not needed in this runtime.
- Custom PR builds / alternative llama.cpp forks — stay on the normal prebuilt runtime; built-in flags cover the use case.

**Discarded / not substantiated**
- Expected “5–15 tok/s”: actual measured throughput on this machine is much higher with cache (standalone 52–71 tok/s generation, live 25–30 tok/s; full `-ngl 99` fallback is the slow ~10–11 tok/s case).
- “Almost 100% speed boost” from a specific external patch: not relied on; built-in cache flags were measured directly.
- 96K/262K context suggestions: irrelevant for chunk-level translation and would only reduce available cache/headroom.

## 7. Implementation, verification, and residual limits

- **Implementation:** `scripts/mt_models.py` (`7B_Q4_K_M`, `30B_A3B_Q4_K_M`, `live_stack_peak_mib`, `moe_cache_mib`, `mt_extra_args`), `opendub.pyw` (`MTTServer` passes adaptive CUDA MoE args and logs launch detail; models manager shows new entries), README/UI text. Default remains `Q8_0`.
- **Tests:** 105/105 pass (`python -m unittest discover -s tests`), including catalog keys/sizes/URLs, reserve lookup, cache scaling (12/16/24/32/64 GB, unknown/8 GB), CUDA vs non-CUDA args, config key normalization, and optional-not-auto-selected recommendation behavior.
- **End-to-end installed check:** actual `MTTServer.ensure()` for `30B_A3B_Q4_K_M` with `total_vram_mb=12288`, reserve 8,286 launched with `--moe-cache-mib 640`, `--moe-cache-cpu-share 0.6`, `-cmoe`, `-lm none`, `--jinja` (runtime default), translated an Arabic chunk in **1.41 s**, peaked **3,961 MiB (32.2%)** standalone, stopped cleanly, and left no healthy server. In the full live stack the policy's cache 640 measured **11,233 MiB (91.4%)** and **1.443 s** average.
- **Residual / untested:** high-VRAM 16/24/32 GB+ projections are formula-based on the 12 GB measurements (no larger GPU available); other drivers/GPUs, Vulkan/CPU large-model paths, long-running live dubbing stability with 30B, human quality review of larger-model outputs, and non-Windows timing remain open. 7B on 12 GB + Q8 TTS + large-v3 is explicitly too tight (98.7%).

## Addendum (2026-12-29, user-reported live measurement)

- **Hy-MT3-7B Q4_K_M works live on 12 GB when Whisper medium is selected:** user-reported live session at **93.79% VRAM** (with Qwen3-TTS Q8_0 + background separator). The 98.7% full-GPU 7B figure above used `large-v3`; with `medium`, 7B fits 12 GB. Setup / Models info cards (Whisper + translator) and README now note this: 12 GB with Whisper medium is viable for 7B, while 16 GB+ with `large-v3` remains the recommended 7B configuration.

## 8. Manual cache tuning for other GPUs (field reports wanted)

The automatic 30B-A3B CUDA cache is measured on 12 GB; the 16/24/32 GB defaults (4096 / 8192 / 10240 MiB) are conservative unverified values chosen for safety. When 30B is selected in Setup / Models, a **30B-A3B MoE GPU cache customization** section appears below the inventory:

- **GPU expert cache (MiB):** leave blank/Auto for the automatic default, or enter an **exact** whole number of MiB (`0` disables the GPU expert cache; clamped `0..16384`). Applies on next translator start.
- **Offload everything to GPU:** when VRAM fits, launches all 30B layers on GPU (`-ngl 99`, no CPU experts/cache; cache field ignored). Greyed out on cards without enough VRAM. Fit = model file MiB (18,600) + 1,024 overhead + live reserve + 512 headroom (~28,422 MiB with Q8 TTS + large-v3, so 32 GB+ only; 24 GB does not fit even with the smallest live reserve).
- The same settings live in `opendub-config.json` as `"mt_moe_cache_mib"` and `"mt_30b_full_gpu"` (edit while OpenDub is closed if preferred).

Try values while watching continuous peak VRAM (keep peak ≤ ~94% with desktop/browser headroom). Please report what works or fails at **https://github.com/rugabunda/OpenDub/issues** and include GPU model, total VRAM, cache MiB (or full-GPU mode), peak VRAM, chunk latency/tok/s, Whisper/TTS settings, and whether it was live dubbing or standalone.
