# Hy-MT3 quant options — sub-Q4_K_M research notes

Captured 2026-12-27 from community/vendor research provided during refinement. Benchmark numbers (chrF++, KLD, FLORES-200, etc.) are vendor/community-reported on non-identical test sets; treat them as relative guides within a model size, not absolute cross-provider rankings. Validate on our own Arabic→English material before changing defaults.

## Short answer

There are sub-Q4_K_M quants, and a few are genuinely interesting — especially the **imatrix IQ3_XXS for 30B-A3B** and the **mixed-precision Mix-12G/Mix-16G builds**. But “sub-Q4_K_M” means different things for the 1.8B, 7B, and 30B-A3B, and the **1.8B is the most quantization-sensitive of the three**.

## Baseline Q4_K_M reference

| Model | Q4_K_M size | chrF++ |
|---|---:|---:|
| Hy-MT3-1.8B | 1.13 GB | 41.58 |
| Hy-MT3-7B | 4.62 GB | 43.83 |
| Hy-MT3-30B-A3B | 18.98 GB | 43.81 |

Everything below is smaller than these baselines. (Units are as reported in the research; our downloaded 1.8B Q4_K_M file is 1,348,432,160 bytes on disk.)

## 30B-A3B: sub-Q4_K_M quants

| Quant | Size | chrF++ | Notes |
|---|---:|---:|---|
| Q4_K_S | 17.25 GB | 43.77 | Just below Q4_K_M; standard K-quant |
| IQ4_XS | 16.91 GB | 43.80 | IQ4, essentially Q4_K_M quality at 2 GB less |
| **Mix-16G** | **15.98 GB** | — | Mixed-precision; KLD 0.076, top-1 91.5% vs stock Q4_K_M KLD 0.083, top-1 90.7% |
| Q3_K_M | 15.33 GB | 43.83 | **Standout standard quant**: Q4-level chrF++ at 3.65 GB smaller |
| IQ3_M | ~13.4 GB | — | mradermacher i1 imatrix variant |
| IQ2 | 13.08 GB | 43.54 | Official 2-bit baseline |
| Q2_K | 12.10 GB | 43.33 | Standard 2-bit K-quant |
| **Mix-12G** | **11.99 GB** | — | Mixed-precision; KLD 0.134, top-1 88.0% vs stock IQ3_M KLD 0.168, top-1 86.6% at 13.36 GB |
| **i1-IQ3_XXS** | **11.7 GB** | — | imatrix IQ3; real-world evidence says **at least as good as IQ2 (13.1 GB)** and faster |
| **APEX-I Nano** | **9.66 GB** | 49.86 chrF2 | Tiered mixed-precision; IQ2_XXS in middle-layer routed experts |

Most interesting 30B sub-Q4_K_M options:

- **mradermacher i1-IQ3_XXS (11.7 GB)** — the “special” one. It uses an importance matrix to allocate precision, and a SubtitleEdit PR found it was **at least as good as the 13.1 GB IQ2** while running faster (9–11 s vs 13–14 s per language on a 24 GB M4). It is smaller and faster than IQ2 with no observed quality regression on that test. Evidence is a small real-world test (24 dialogue lines), not a full benchmark.
- **orcarouter Mix-12G (11.99 GB)** — mixed-precision, stock llama.cpp kernels. It is **smaller than stock IQ3_M (13.36 GB) but has better fidelity** (KLD 0.134 vs 0.168; top-1 88.0% vs 86.6%). Caveat: it is an **abliterated** build, so safety alignment is reduced; it is not the stock Hy-MT3.

For a stock, non-abliterated 30B model, **Q3_K_M at 15.33 GB with chrF++ 43.83** is the safe standard pick — it matches Q4_K_M chrF++ while saving 3.65 GB.

## 7B: sub-Q4_K_M quants

| Quant | Size | chrF++ | Notes |
|---|---:|---:|---|
| Q4_K_S | 4.40 GB | 43.77 | Just below Q4_K_M |
| IQ4_XS | 4.17 GB | 43.73 | IQ4, slightly smaller |
| **Q3_K_M** | **3.79 GB** | **43.81** | **Best sub-Q4_K_M value**: essentially Q4_K_M chrF++ at 82% of the size |
| IQ2 | 3.87 GB | 43.38 | Official 2-bit; slightly larger than Q3_K_M but worse chrF++ |
| Q2_K | 3.01 GB | 43.42 | Standard 2-bit; smallest sane option |

The 7B is much less quantization-sensitive than the 1.8B. **Q3_K_M is the clear sub-Q4_K_M pick**: 3.79 GB, chrF++ 43.81, statistically indistinguishable from Q4_K_M’s 43.83. Below 3.5 GB, **Q2_K at 3.01 GB** still holds chrF++ 43.42, but KL divergence rises sharply.

## 1.8B: sub-Q4_K_M quants

This is the model Tencent flags as **most sensitive to quantization**: Q4_K_M already drops up to 2.55 points on low-resource benchmarks, and FP8 drops up to 3.25 points. Sub-Q4_K_M is a real quality cliff here.

| Quant | Size | chrF++ | Notes |
|---|---:|---:|---|
| Q4_K_S | 1.08 GB | 41.59 | Just below Q4_K_M |
| IQ4_XS | 1.03 GB | 41.35 | IQ4, small drop |
| **Q3_K_M** | **0.95 GB** | **40.27** | **Practical floor** for standard quants; ~1.3 point drop from Q4_K_M |
| IQ3_M | 0.90 GB | — | No chrF++ listed |
| IQ3_S | 0.88 GB | — | |
| Q2_K | 0.78 GB | — | |
| IQ3_XXS | 0.77 GB | — | |
| IQ2_M | 0.70 GB | — | |
| **AngelSlim 1.25-bit** | **~0.44 GB** | — | Special selective compression; FLORES-200 80.06 vs BF16 82.15 |

### AngelSlim special selective compression (1.8B)

- **1.25-bit (STQ1_0 / Sherry method)**: within every group of 4 weights, the 3 most important are pushed to signed unit values ±1 (times a per-block scale) and the remaining one is forced to zero — **4 weights packed into roughly 5 bits, i.e. 1.25 bits/weight**.
- Size ~**440 MB** for the 1.8B (~1/3 of Q4_K_M's 1.13 GB).
- Quality vs BF16: **FLORES-200 80.06 vs 82.15**, NewLang **63.08 vs 73.21**, WMT26 **67.11 vs 70.39**, Minority **62.74 vs 60.88** (STQ beats BF16 here), Translation **68.25 vs 71.66**.
- **AngelSlim 2-bit**: ~0.6–0.8 GB; FLORES-200 80.12 vs BF16 82.15.
- For 1.8B, **Q3_K_M (0.95 GB, chrF++ 40.27)** is the conservative sub-Q4_K_M pick; **AngelSlim 1.25-bit (~0.44 GB)** is the aggressive selective-compression pick, with meaningful degradation on low-resource directions.

## Special / selective compression methods

| Method | Model | Size | Mechanism | Quality evidence |
|---|---|---:|---|---|
| **imatrix IQ3_XXS** (mradermacher i1) | 30B-A3B | 11.7 GB | Importance-matrix-weighted IQ3; precision allocated by activation importance | At least as good as IQ2 (13.1 GB); faster in a real SubtitleEdit test |
| **Mixed-precision Mix-12G** (orcarouter) | 30B-A3B abliterated | 11.99 GB | Non-uniform bit allocation across tensors, stock llama.cpp kernels | KLD 0.134, top-1 88.0% vs stock IQ3_M KLD 0.168, top-1 86.6% at 13.36 GB |
| **Mixed-precision Mix-16G** (orcarouter) | 30B-A3B abliterated | 15.98 GB | Same, tuned closer to BF16 | KLD 0.076, top-1 91.5% vs stock Q4_K_M KLD 0.083, top-1 90.7% at 18.30 GB |
| **APEX-I tiers** (alphaZimuth) | 30B-A3B | Nano 9.66 GB | Tiered mixed precision; Nano uses IQ2_XXS in middle-layer routed experts | chrF2 49.86 (Nano) → 50.53 (Quality) |
| **AngelSlim 1.25-bit / STQ1_0** | 1.8B | ~0.44 GB | Group-of-4 ternary + sparsity: 3 weights to ±1, 1 to zero → 1.25 bpw | FLORES-200 80.06 vs BF16 82.15; NewLang 63.08 vs 73.21 |
| **AngelSlim 2-bit** | 1.8B | ~0.6–0.8 GB | 2-bit quantization | FLORES-200 80.12 vs BF16 82.15 |

## Bottom line

- **30B-A3B, stock model, smallest high-quality option:** **mradermacher i1-IQ3_XXS at 11.7 GB** — matches or beats IQ2 while smaller and faster (small real-world test).
- **30B-A3B, absolute smallest with good fidelity:** **orcarouter Mix-12G at 11.99 GB** — smaller and closer to BF16 than stock IQ3_M, but **abliterated** (not stock).
- **30B-A3B, safe standard pick:** **Q3_K_M at 15.33 GB, chrF++ 43.83** — matches Q4_K_M quality at 3.65 GB smaller.
- **7B, best sub-Q4_K_M value:** **Q3_K_M at 3.79 GB, chrF++ 43.81** — essentially Q4_K_M quality at 82% of the size.
- **1.8B, practical floor:** **Q3_K_M at 0.95 GB, chrF++ 40.27**; **AngelSlim 1.25-bit at ~0.44 GB** is the aggressive path but most quality-sensitive.

## STQ1_0 runtime requirements & quality trade-off

### Custom llama.cpp required

- **STQ1_0 is not upstream in mainline `llama.cpp` yet** — requires a PR branch or patch, effectively a fork build.
- Standard quants (`Q4_K_M`, `Q8_0`, etc.) work on stock `llama.cpp`; **STQ1_0 requires PR #22836** (or applying its patch) and rebuilding.
- PR #22836 adds the STQ1_0 decode kernel with **ARM NEON** vectored dot — CPU inference is the supported path.
- **CUDA support** for STQ1_0 dequant is in a separate PR (#23332), not necessarily in #22836.
- **Metal** is problematic: on Apple Silicon `-ngl > 0` with STQ1_0 crashes or falls back to slow CPU/GPU crossings; `-ngl 0` is the workaround until a Metal kernel exists.
- Some STQ1_0 models also need architecture patches: Hy4-preview's STQ1_0 GGUF requires `0001-hyv4-architecture.patch` + `0002-stq1_0-quant-and-cuda.patch`; for **Hy-MT1.5-1.8B-1.25bit** specifically, the PR-branch route is the documented path.

### Not higher quality than Q3

STQ1 is **not “better” than Q3 variants** in translation quality; it trades quality for extreme size and speed.

- BF16 baseline: chrF++ 41.84.
- Q3_K_M: chrF++ 40.27 (drop ~1.57).
- STQ1_0 (1.25-bit): no direct chrF++ published; FLORES-200 80.06 vs BF16 82.15 (drop ~2.09). Q4_K_M drops only ~1.05 on that metric. STQ1 sits closer to the Q2/Q3 boundary in quality.
- **Trade-off:** STQ1 ≈440 MB, FLORES-200 ~80.06, requires patched llama.cpp fork, claimed 1.5× faster on supported kernels; Q3_K_M ≈950 MB, chrF++ 40.27, works on stock llama.cpp, mainstream/well-tested. Some users report garbled output from STQ conversions.
- **Recommendation:** for best quality per bit without custom kernels, **Q3_K_M is safer and measurably stronger**; STQ1's advantage is size/potential speed, not accuracy.

### Prebuilt STQ1_0 binaries (community forks, not official PR artifacts)

- **WelsonJS** — `llama.cpp` fork build with STQ1_0 support in the WelsonJS installer and signed `artifacts` package; Windows x64/ARM64/x86; based on a BitNet fork; explicitly supports Hy-MT2 1.25-bit (STQ1_0). Not a standalone `llama-cli.exe`; part of WelsonJS package: https://github.com/gnh1201/welsonjs
- **Voco / Zane-dev16** — `llama.cpp-voco` fork patched for STQ1_0 on Apple Silicon; GitHub releases page empty; prebuilt runtime bundled inside Voco iOS app; macOS CLI still requires building the fork yourself: https://github.com/Zane-dev16/llama.cpp-voco and https://github.com/Zane-dev16/Voco
- **Hy4-preview precompiled runtimes** — compiled runtimes for Hy4-preview MoE; Linux x86-64; **not for standard Hy-MT models**: https://huggingface.co/tencent/Hy4-preview (see “Precompiled Runtimes”; Linux x86-64 only)
- **STQ1_0 PR source build:** https://github.com/ggml-org/llama.cpp/pull/22836 — the PR branch itself (`pr-22836-stq_0`) has no prebuilt artifacts; path is `git fetch` + `cmake --build`.
- **Windows ready-to-run STQ1_0:** WelsonJS installer is closest thing to prebuilt release, but it is a full app bundle, not just llama.cpp. **Apple Silicon:** no standalone prebuilt llama.cpp binary; Voco iOS app is the prebuilt consumer; macOS CLI requires building llama.cpp-voco.

## Project context (OpenDub)

- Current app expects hardcoded `models/Hy-MT3-1.8B-Q8_0.gguf` (1,908,528,448 bytes). `models/Hy-MT3-1.8B-Q4_K_M.gguf` (1,348,432,160 bytes, SHA-256 `bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942`) is downloaded for testing.
- Implemented on dev (Setup / Models… → Translator models): select/switch between Hy-MT3-1.8B **Q8_0** (default) and **Q4_K_M**, download a missing quant, or delete installed quants. Selection is saved as `mt_model`, applies on next Start, and restarts the translator server when the quant changes; catalog metadata is in `scripts/mt_models.py` and results in `docs/MT-BENCHMARKS.md`. Q8_0 remains default; 1.25bit STQ1_0 remains experimental/custom-runtime only. Validate Q4_K_M and sub-Q4_K_M candidates on our captured Arabic→English material before changing defaults.
- Any STQ1_0 test needs a patched/forked `llama.cpp` build; CPU is the safe target for now (no GPU support guaranteed; Metal unsupported). Do not assume mainline `llama-server` can load STQ1_0.
- **Experimental Windows builds now exist** in the installed copy under `llama-cpp-exp/` (see its `REPORT.md`): CPU `stq1_0-cpu-win64` with AVX2 patch (28.39 MiB, 16.5–36.7 tok/s recorded) and CUDA `stq1_0-cuda-win64` (585.14 MiB, CUDA 13.1 runtime, `sm_86`-only, ~85–270 tok/s recorded); both verified with retagged `Hy-MT1.5-1.8B-1.25bit` STQ1_0 model. These are unmerged-PR/experimental packages, not integrated into OpenDub. **Benchmark caveat:** the tok/s measurements were taken while OpenDub live dubbing was active on the same RTX 3080 Ti, so they are a lower bound; standalone performance should be higher. Further benchmarking (idle GPU, multiple seeds/contexts, quality on our Arabic→English material) is still required.
- **Hy-MT3-1.8B-1.25bit STQ1_0 follow-up (22:16):** new `.stq43.gguf` model in `llama-cpp-exp/models/` loaded with the same CUDA STQ1_0 build. On 27-input benchmark vs Hy-MT3 Q8_0/Q4_K_M: quality essentially tied (F1 .6129 vs .6102/.6063; chrF 61.98 vs 61.93/62.06), avg latency .118 s vs .109/.098 s, GPU +873 MiB vs +2241/+1707 MiB, load 0.93 s. Small sample; hard cases mixed (chunk B Q8 reads best, drones all wrong); keep Q8 default until larger/human validation.
