# MT translation benchmarks — 2026-12-27

Infographic-ready summary of the first apples-to-apples Hy-MT3-1.8B quantization comparison.

## Benchmark setup

- **Inputs:** 27 Arabic→English items = 24 exact captured speech chunks (Whisper `large-v3` `transcribe` source transcript) + 3 hard cases (`مسيرات` drone sentence; 19:56 headlines chunk A; 19:56 ideas/interests chunk B).
- **Reference:** large-v3 English `translate` outputs (proxy only, not human gold). Mean F1 and chrF are against those 24 references.
- **Mode:** deterministic greedy (`temperature=0.0`); production OpenDub prompt; max_tokens 64–512; `llama-server` `-ngl 99 -c 2048 -np 1 --jinja`; idle RTX 3080 Ti 12 GB, normal CUDA PATH.
- **Raw artifacts (untracked):** `D:\AI\Audio\Zen-Audio\recordings\mt-bench-20261227\` — `sources.json`, `benchmark_results_hy_mt3_stq.json`, `benchmark_report_hy_mt3_stq.md`.

## Main chart data (same-generation Hy-MT3-1.8B)

| Variant | File size | Load time | Avg latency | Median / p95 latency | Gen tok/s | Prompt tok/s | Mean F1 | Mean chrF | GPU added |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Q8_0 (current default)** | 1.91 GB (1.78 GiB) | 7.36 s | 0.109 s | 0.109 / 0.142 s | 275.8 | 3335.9 | 0.6102 | 61.93 | +2241 MiB |
| **Q4_K_M** | 1.35 GB (1.26 GiB) | 2.53 s | **0.098 s** | **0.096 / 0.131 s** | **319.9** | 3295.3 | 0.6063 | **62.06** | +1707 MiB |
| **1.25bit STQ1_0** | 462 MB (440.5 MiB) | **0.93 s** | 0.118 s | 0.115 / 0.151 s | 270.5 | 2322.9 | **0.6129** | 61.98 | **+873 MiB** |

GPU after load: 3742 / 3208 / 2374 MiB respectively (baseline 1501 MiB); all servers stopped after each run.

**Takeaway:** on this 27-input set quality is effectively tied across Q8_0, Q4_K_M and Hy-MT3 1.25bit STQ1_0 (no 27 outputs were byte-identical). Q4_K_M is fastest; 1.25bit has the fastest load and lowest VRAM. Q8_0 remains the default for maximum-fidelity translation. **Q8_0 and Q4_K_M are selectable/downloadable/deletable from Setup / Models… → Translator models** (`mt_model` config; applies next Start). Treat 1.25bit as **experimental / edge & low-VRAM-RAM** and it still requires a custom STQ1_0 runtime, not bundled in the standard app; validate on a larger human-reviewed set before promoting.

**Historical/confounded row (not apples-to-apples):** first STQ1_0 test accidentally used **Hy-MT1.5-1.8B-1.25bit** (older generation): F1 0.517, chrF 56.34, avg 0.124 s, 292.6 gen tok/s, +873 MiB. That model is deleted and its result retained only for provenance. First Q8 speed run was invalid (CPU-only due stripped PATH + compile load); numbers above are from clean GPU rerun.

## Russian ship / drones sentence

**Arabic:** `تصاعد التوتر أخيرا في البلطيق ولسيما بعد تعرض سفينة روسية لهجوم بمسيرات في خليج فنلندا بينما كانت في طريقها`

**Expected:** “Tension finally escalated in the Baltic, especially after a Russian ship was attacked by **drones** in the Gulf of Finland while it was on its way.”

| Variant | Output | Assessment |
|---|---|---|
| **Q8_0** | “Tension has finally risen in the Baltic Sea, especially after a Russian ship was attacked by **missiles** in the Gulf of Finland while it was on its way.” | Fluent/closest structure; key word wrong (`مسيرات` → missiles instead of drones). |
| **Q4_K_M** | “Tensions have finally risen in the Baltic, especially after a Russian ship was attacked by **missiles** in the Gulf of Finland while it was on its way.” | Essentially same as Q8; only small wording differences. |
| **1.25bit STQ1_0** | “Tension has finally risen in the Baltic, especially after a Russian ship was attacked by **patrols** in the Gulf of Finland while it was on its way.” | Key word degrades further to “patrols” (nonsensical as attacker); confirms experimental/low-priority classification. |

All three miss the undiacritized `مسيرات` (drones vs marches); direct Whisper `translate` earlier produced “cars/vehicles,” which was worse. A glossary/context hint (`طائرات مسيرة`) is needed for any variant.

## Other hard cases

- **Headlines (19:56 chunk A):** Q8 “leaders”, Q4 “headings”, 1.25bit “titles” — all miss “headlines”; Q4 happens closest lexically.
- **Ideas/interests (19:56 chunk B):**
  - Q8: “Ideas clash, interests crystallize, balances shift, and decisions solidify.” (best)
  - Q4: “Ideas clashing, interests crystallizing, balances shifting, decisions maturing” (fragmentary)
  - 1.25bit: “Ideas that clash with interests crystallize shifting balances and decisions that simmer.” (understandable but less crisp)

## Vs Whisper direct English translation

In our captured hard-case checks, **Hy-MT3 1.25bit STQ1_0 (transcribe → Hy-MT3) is superior to Whisper's direct English `translate` task**:

- **19:56 headlines chunk:** Whisper direct `translate` truncated the sentence after “when they reach the” and dropped the second sentence; STQ1_0 preserved the full thought (“…don’t begin until you reach those titles. There’s always something moving deep within them.”), though it still missed “headlines”.
- **Russian ship / drones:** direct Whisper `translate` mangled `مسيرات` into “cars/vehicles” (medium and large-v3); STQ1_0 missed it as “patrols” — still wrong, but the overall two-stage path remains materially more faithful to the source than direct translation.
- **Live 19:56 direct-translate errors:** direct translation also rendered a chunk as “He is a murderer / The hidden traitor…” where transcribe-first preserved the actual phrase.

Caveat: this is qualitative evidence from recorded hard cases, not a large blind head-to-head; a full Whisper-direct-translate quality run on all 27 benchmark inputs was not performed.

## Other notable 1.25bit divergences vs Q8_0

Not only “drones”: outputs differed on **all 27 items** (0/27 byte-identical; median STQ/Q8 output-length ratio 0.96). Most were paraphrases; notable cases:

- **c0008:** Q8 “collusion with the crime … impossible for any media outlet or honest or committed journalist” vs STQ “conspiracy with the crime … no media outlet or honest journalist or committed one can be blamed” — STQ adds/reverses blame nuance.
- **c0056:** Q8 “Wajih messages…” vs STQ “It is clear that there are messages…” — STQ inserts an unsupported framing.
- **c0083:** Q8 “authorities play a role” vs STQ “government plays a role” — actor shifts slightly.
- **c0079:** Q8 “Reigniting the arena… by nature” vs STQ “Rekindling the field… with respect” — last phrase shifts.
- **19:56 chunk A:** “leaders” (Q8) vs “titles” (STQ); **chunk B:** Q8 “Ideas clash, interests crystallize, balances shift, and decisions solidify” vs STQ “Ideas that clash with interests crystallize shifting balances and decisions that simmer” — Q8 cleaner.
- **Where STQ did better:** `c0012` “Our audience… in God’s safety” (F1 .849 vs Q8 .588); `c0036` “factories or industrial facilities—if they are part of a steel plant” (F1 .625 vs .545); `c0097`/`c0123`/`c0103` slightly higher reference F1.
- No empty/truncated/looping outputs in either model on this set; STQ differences are term choice/occasional nuance shifts rather than collapse.

## Positioning

- **Q8_0:** default; highest confidence / safest quality; ~2.2 GB VRAM.
- **Q4_K_M:** strong same-family low-VRAM option; near-identical quality and fastest, ~1.7 GB VRAM.
- **Hy-MT3 1.25bit STQ1_0:** experimental edge/low-VRAM candidate; excellent load/VRAM footprint but quality quirks (patrols/titles); requires custom STQ1_0 llama.cpp build; not recommended as default yet.

## Context / glossary evaluation — 2026-12-28

**Setup:** 40 manifest speech items (original 24 + 16 additional manifest clips transcribed with large-v3) plus 4 hard cases (drones, 19:56 A/B/C); deterministic greedy `temperature=0`; Q8_0 and Q4_K_M; references are large-v3 direct-translate proxies. Artifacts: `D:\AI\Audio\Zen-Audio\recordings\mt-bench-20261228-context\` (`sources_expanded.json`, `context_benchmark_results.json`, `context_benchmark_report.md`).

| Model | Baseline mean F1 (40 items) | Faithful prompt F1 | Per-item (>0.01) |
|---|---:|---:|---|
| Q8_0 | .5970 | .5937 | 12 better / 12 worse / 16 tied |
| Q4_K_M | .5916 | .5955 | 14 better / 13 worse / 13 tied |

**Verdict:** generic prompt wording and previous-source context carry did not reliably fix terminology (drones stayed “missiles”; headlines stayed “leaders/figures/names”) and showed no net F1 gain — not promoted. **User-supplied glossary hints** fixed the targeted terms cleanly on both models:

| Hard case | Baseline Q8_0 / Q4_K_M | With glossary Q8_0 / Q4_K_M |
|---|---|---|
| Russian ship / drones | “missiles” / “missiles” | **“drones” / “drones”** |
| 19:56 headlines A | “leaders” / “headings” | **“headlines” / “headlines”** |
| 19:56 ideas B | good / good | unchanged |
| 19:56 C | “hidden boiling point/pool” | unchanged (name “Mawar” not recovered) |

**Implementation:** optional `models/mt_glossary.txt`, one `source term = target term` per line (`=`, `=>`, `->`, `→` accepted; `#` comments). Matching ignores Arabic diacritics/tatweel/case and searches substrings so prefixes like `بمسيرات` match. Only matching entries (max 12 / 400 chars) are prepended as `Terminology preferences (use these translations when applicable): source → target; …`; with no `models/mt_glossary.txt` or no matching terms, the prompt is unchanged. File is re-read per translation (no restart needed). Tests: `tests/test_mt_glossary.py`; 99/99 pass; commit `65ec2e8`. Q8_0 remains default; no quant downgrade.

**Limitations:** same-stream/proxy-reference eval, greedy vs app sampling temp .7; context carry only tested on documented hard-case predecessors; glossary effectiveness depends on user-supplied entries and target-language wording and does not automatically discover terms.
