# OpenDub refinement plan — 2026-12-29 (post-blueprint, data-driven)

Scope: Whisper / VAD / text-guard / Hy-MT3 translation / speech–music separation / large-model live
resilience. Companion log and baseline registry: `docs/REFINEMENT-NOTES-2026-12-27.md`.
Large-model VRAM/tuning detail: `docs/HY-MT3-LARGE-MODELS.md`; MT benchmarks: `docs/MT-BENCHMARKS.md`.
HarmoChrono / music-feel & speech-clarity master plan: **`docs/HARMOCRONO-2026-12-30.md`** (M0–M6;
authoritative for HarmoChrono scene routing, music/lyrics policy, stem bus, and VAD integration).

Status legend: `[x]` done and verified at the stated scope · `[~]` code/harness ready, model run pending ·
`[ ]` open. Checkpoints marked “idle GPU” **must not run while OpenDub is dubbing live**.

## 0. Current status and frozen defaults

- Active Whisper policy: **B8** (`ACTIVE_BASELINE="B8"`). **B0–B7 are frozen**; never edit old snapshots.
  B8 = B7 + narrow whole-string source-label guard for observed emitted labels (music/credit/CTA).
  Any future promoted successor gets a new ID (**B9**) and an append-only baseline-registry row.
- Default translator for users and first-run recommendations: **Hy-MT3-1.8B Q8_0** (`DEFAULT_MT_MODEL`).
  `Q4_K_M` stays an equal-quality lower-VRAM option. **7B** and **30B-A3B** stay optional, never auto-selected.
- Historical 2026-12-29 04:16 live config snapshot (historical reference only; read the active session log
  and current `opendub-config.json` for live settings):
  - Whisper `large-v3` CUDA `float16`, `lang=AUTO`, `lang_lock=False` (unlocked Auto, `config` saved
    `lang_lock` normalized by hardware default — live log showed `unlocked — follows audio`).
  - `english_via_mt=True` → `task="transcribe"` (Arabic source) → Hy-MT3 → Qwen3-TTS.
  - Translator selected in that live session: **`30B_A3B_Q4_K_M`**, launched with
    `-ngl 99 -cmoe -lm none --moe-cache-cpu-share 0.6 --moe-cache-mib 640 -c 2048 -np 1`.
  - TTS `Q8_0` (`-c 4096`), `keep_background=True` on CPU (`BackgroundSeparator` 8 threads active).
  - `models/mt_glossary.txt` **does not exist on disk** → glossary is currently **inactive** in live and
    was inactive in the 150-item 7B/30B run.
- No human Arabic listening/ear-review capacity is available for new labels. Use:
  1. **Previously documented user verdicts** already recorded in `REFINEMENT-NOTES-2026-12-27.md` (small,
     high-trust: live-review 01–04, user-confirmed non-speech at 15:54:51–15:56:39, user-reported misses);
  2. **Exact-text synthetic TTS ground truth** (known Arabic/non-Arabic script text + pure-music negatives,
     generated with the already-installed `edge-tts` stack — exact ASR/VAD labels without speakers);
  3. **Multi-model / cross-view proxy consensus** on real audio, explicitly labeled *proxy*, never called
     human gold; quarantine disagreements instead of inventing labels. For **music feel / original lyrics
     preservation**, user listening can directly judge whether original singing voice and musical style
     are preserved without needing Arabic lyric transcription.

## 0.1 HarmoChrono music-feel master track (user-directed, 2026-12-30; active)

Authoritative details, gates, and revert rules: **`docs/HARMOCRONO-2026-12-30.md` M0–M6**, plus root
`AGENTS.md` → **“HarmoChrono / music-feel & speech-clarity track (mandatory for this work)”**.
This supersedes older Phase C / music-pre-gate assumptions that original vocals should be layered under
continuous dub, or that monotone spoken TTS of lyrics is an acceptable singing default.

Core policy:
- **Music/song/singing performance:** original stereo performance with lyrics/vocals intact plays as the
  content; spoken TTS does **not** play over it. Prefer original music altogether over poor lyric translation.
- **Speech-only / phone / non-music without positive music evidence:** translated speech + HarmoChrono
  accompaniment only; zero raw original background.
- **Speech over music:** translated speech + HarmoChrono accompaniment (musical bed, no competing raw sung
  vocals), ducked smoothly across playing and queued speech.
- **Future lyric dubbing (Stage 5 only, opt-in):** melody-conditioned singing synthesis/conversion + rhythm-aware
  lyrics, section-level fallback to original, license-gated; never normal spoken TTS singing.

Stage summary (full details/gates in `docs/HARMOCRONO-2026-12-30.md` M4):
- `[x]` **Stage 0:** master plan and `AGENTS.md` implementation rules recorded; revert point `backup/pre-harmochrono-20261230` retained.
- `[ ]` **Stage 1 (next):** speech-guided FireRed speech-probability chunking on original PCM, exact segment metadata/veto overlap, rolling incident source-capture bundles. Offline attenuated quiet-speech (-52 to -55 dBFS) recall/F1 + music-negative gates, then live A/B.
- `[x]` **Stage 2:** continuous delay-aligned Stem Bus off audio thread (no resets on scene switches); real GPU gates passed 2026-12-30 (lag error 0.0 ms, hop p95 7.33 ms, 0 underruns/drops in 900 s soak); `harmo_stem_bus_v2` default promoted to true in repo; live sync/A-B pending user go.
- `[~]` **Stage 3:** two-axis pure scene router + TTS queue mutual exclusion (original music vs dub), offline labeled corpus simulator gates, then live A/B with What you Hear + Verbose. Implementation landed 2026-12-30 (`music_scene.py`, engine/TTS/scene wiring, synthetic simulator pass, 276/276 tests); real labeled-corpus + live A/B pending sync approval. Revised policy: `speech_over_music` uses original aligned mix under dub with deep held duck; `music_performance` original alone no TTS; `speech_only` stem only.
- `[ ]` **Stage 4:** listening-verified TTS loudness + speech-to-music balance, Vol/Bg verification, user-facing UI/i18n/README updates after sync approval.
- `[ ]` **Stage 5 (deferred, ask user first):** melody-preserving singing lyric-dub research pilot.

## 1. Evidence that reorders priorities (verified 2026-12-29)

### 1.1 Harness vs live mismatch (most important finding)

- Frozen 140-clip `recordings/refinement-bench-20261227/manifest.json` has **`task="translate"`**.
- `replay_pipeline.run_sequence` historically **hardcoded `task="translate", language="ar"`** and applied
  `collapse_repeats` unconditionally. Therefore B4–B7 sequence numbers (including “my hair” and outro
  duplicate decisions on English strings) tested guards on **Whisper English `translate` text**, mostly with
  `medium`, whereas live default applies guards to **Arabic `transcribe` text** before MT, and this user runs
  `large-v3`.
- Live `mt_translate` samples at **`temperature=0.7`, `top_p=0.6`, `top_k=20`**, `timeout=20.0 s`
  (`opendub.pyw`), whereas all 7B/30B/Q8_0 MT quality and “drones/headlines fixed” numbers used **greedy
  `temperature=0.0`**. Greedy fixes are not guaranteed at 0.7.
- Real startup is **concurrent**: in the 04:16 session Whisper `large-v3` preload ran ~04:17:01→04:17:39
  (`in 38.1s`) while 30B MT started at 04:17:08 and became ready at 04:17:38. Offline MoE sweeps loaded
  Whisper *before* MT, so concurrent-startup peak VRAM has not been separately measured.
- The 150-item audit harness v1 (`bench_audit_150_mt.py` run) called `transcribe_with_policy` on whole WAVs
  **without** worker `collapse_repeats`, `strip_overlap_prefix`, or duplicate/B7-memory state, and most review
  WAVs are **wide padded context windows** (median 25 s, range ~20–55 s), not exact live chunks. The 20
  overlap-boundary rows come from correlated model-specific cuts (16 unique filenames, shared timestamps).
  **150 rows ≠ 150 independent exact-chunk examples.**

### 1.2 The four empty-source skips are not evidence to lower `min_speech_s`

| Item | Width / B7 VAD | Documented verdict / evidence | Correct interpretation |
|---|---|---|---|
| `c0018` | exact 9.0 s manifest clip, VAD 0.864 s | large-v3 `Subscribe to the channel`, medium `Thank you for watching!`, small `Thank you for watching this video.`; original flag `duplicate_skipped` | Likely non-speech/music CTA hallucination → **B7 skip is likely correct**. Lowering mix `min_speech_s` made it decode `اشتركوا في القناة`. |
| `03_chant_858-886s.wav` | wide 28.0 s window, VAD 0.0 s | User verdict: **genuine singing**; suspicion as hallucination was a false positive. Original inner live chunks `865.1–874.1` (VAD 7.35 s) and `874.1–883.1` (VAD 2.37 s) **passed B7 and emitted** sung lines | The wide window's 0.0 s VAD is a window/context artifact; **B7's 1.0 s precheck did not skip those original inner live chunks**. Only open question is product policy: dub sung lyrics or leave as music? |
| `04_duplicate_920-945s.wav` | wide 25.0 s window, VAD 0.0 s | User verdict: real poem/speech in window, **and duplicate skip of `Thank you for watching!` at 928.1 s was correct hallucination suppression** | The targeted hallucination *should* be suppressed. Empty result here is desired, not a proven speech miss. |
| `review-21-25-19-replay-thankyou-hallucination.wav` | wide 25.0 s window, VAD 0.0 s | Known replay `Thank you for watching!` hallucination during a low-speech/silence block | Skip is **correct** hallucination suppression. |

**Conclusion:** 0 of these 4 skips justify lowering `min_speech_s`. Confirmed real misses remain
decode/confidence instability on speech-over-music (e.g. user-verified Khanty-Mansiysk `02_thankyou` exact
live-missed chunk, capture-2 low-confidence rejects, uncaptured `18:00:41`/`18:36:20` whose audio is gone).

### 1.3 Music-only label evidence is real on wide windows, unproven as a live-chunk rate

- In the 150-run v1 cache:
  - `review-19-57-28` source was **`موسيقى موسيقى`** → 7B `"Music music"`, 30B `"Music Music"`.
  - `review-20-41-17` source was `موسيقى` → both models `"Music"`.
- Verified unit-test fact: `collapse_repeats` keeps **2 repeats of a single word** (single-word collapse
  requires **≥4 repeats**, like preserving `"no no"`). So `موسيقى موسيقى` is **not** collapsed to one word
  by B6/B7 — it can reach MT as-is. (An intermediate assumption that collapse reduced it to `موسيقى` was wrong.)
- However, original live-log evidence for `20:41:17` recorded `I don't know what's going on,` on the exact
  9.3 s chunk after collapse; `موسيقى` appeared on the 25 s wide-window re-decode. Measure frequency on
  **exact chunks** before adding any music-label guard.

### 1.4 Vocal-stem pilot (8 wide windows; diagnostic only, non-promotional)

Setup: existing ONNX HT-Demucs FT vocals specialist (`BackgroundSeparator`), continuous-style overlapping
windows in memory, Whisper `large-v3` B7 (`language="ar"`), `collapse_repeats(refined=True)` applied.
**Timing caveat:** Whisper wall times are **excluded** because this probe overlapped live OpenDub (below).
Demucs VAD probabilities and transcribed texts are one-pass diagnostics (first pass default temperature
fallback, not deterministic `temperature=0`), to be re-verified clean on exact chunks.

| Clip (dur) | Mix VAD s (max prob) | Vocal VAD s (max prob) | Vocal VAD ratio | Mix B7 (or mix `min_speech_s=0`) text | Vocal-stem B7 text |
|---|---:|---:|---:|---|---|
| `chant_03` (28 s) | 0.0 (0.466) | **25.744 (0.922)** | .919 | `''` (even `min_speech_s=0` → `''`) | `موطني موطني الجلال والجمال والسناء والبهاء…` — coherent sung lyrics matching the user-verified chant theme |
| `poem_04` (25 s) | 0.0 (0.323) | **1.856 (0.892)** | **.074** | `''` (also `''` at `min_speech_s=0`) | `اشتركوا في القناة` — **CTA hallucination risk** at very low vocal-VAD ratio |
| `halluc_2125` (25 s) | 0.0 (0.440) | 0.0 (0.038) | 0 | `''` | `''` — good suppression |
| `c0018` (9 s) | 0.864 (0.585) | **0.0 (0.024)** | 0 | mix B7 `''`, **`min_speech_s=0` → `اشتركوا في القناة`** | `''` — vocal VAD rejects false CTA |
| `music_195728` (24.8 s) | 23.42 (0.989) | 20.25 (0.992) | .818 | `موسيقى موسيقى` | `ترجمة نانسي قنقر` (“Translation by Nancy Qanqar” credit phrase — unverified spoken credit vs hallucination) |
| `music_204117` (25 s) | 12.70 (0.988) | 11.10 (0.949) | .444 | `موسيقى` | `موسيقى موسيقى` |
| `clean_c0001` (9 s) | 9.0 (0.996) | 9.0 (0.996) | 1.0 | full Arabic source sentence | **identical** Arabic source sentence |
| `speech_02` (20 s) | 7.15 (0.996) | 6.19 (0.991) | .310 | `خانتي مصيسك أحد أقاليم روسيا 89 وأشدها بردا` | `خنطي مصيسك أحد أقاليم روسيا 89 وأشدها بردا` (Khanty-Mansiysk preserved) |

What this supports:
- Vocal separation **can fix VAD confusion on singing** (`chant_03` VAD 0 → 25.74 s, plausible lyrics) and
  **remove non-speech triggers** (`c0018`, `halluc_2125` max prob <.04).
- **Vocal-only ASR is not safe by itself:** on `poem_04` it hallucinated `اشتركوا في القناة` at 7.4% vocal-VAD
  ratio, and on `music_195728` it produced a credit phrase. Any vocal path needs VAD-ratio + confidence
  gates and/or cross-view checks.
- Vocal-stem VAD **ratio** separates the pilot CTA case (`.074`) from chant/speech cases (`.31–1.0`), and
  `music_195728`/`music_204117` show high vocal-VAD alone still includes music/CTA uncertainty. Treat
  thresholds (`ratio ≥0.15–0.25`) as **hypotheses to test on exact-chunk dev/holdout**, not tuned winners.
- Probe artifacts (untracked, in installed app `recordings/`): `recordings/vocal-stem-probe-20261229/`
  (`vad_demucs_probe.json`, `whisper_mix_vs_vocals.json`, `vocals/*_vocals.wav` for listening/debug).

### 1.5 Live interference incident — and intrinsic 30B health when not contended

- Live session `logs/OpenDub-v0.1.28-20261229-041635.log` (engine child PID `42952`; PID `44872` is its
  6 MB launcher parent, not a second OpenDub instance; lock held at installed `tmp/opendub.lock`).
- 30B launch args matched auto policy exactly (`cache=640`, `cpu-share=0.6`, `-lm none`, `-c 2048`). 30B
  `llama-server` process working set observed **~18.1 GB** (mmap-backed CPU experts; working set is not all
  private commit — measure commit charge separately before setting hard RAM limits). README already
  recommends **32–64 GB RAM** for 30B.
- **Before** our probe (`04:17:47–04:26:42`): **0 stale-drop lines, 0 MT read timeouts**; MT ~0.8–5.7 s
  (mostly 1–3 s), TTS ~0.7–2.5 s.
- Our test Whisper `large-v3` CUDA process ran roughly `04:26:55–04:32:11` and also started a **second
  8-thread CPU Demucs** session (`04:26:10` probe output). Overlap window `04:27:42–04:32:09` in live log:
  - **19 `processing slower than realtime: dropped N stale waiting chunk(s)` lines**;
  - **3 `translator error: ... port=8082 ... Read timed out. (read timeout=20.0)`** events;
  - TTS spikes of **78.7 s** and **112.9 s**; user-observed **97% VRAM**.
- Immediately after our probe exited (`04:32:11` last artifact): log recovered at `04:32:16`–`04:32:30`
  (`mt` ~1.1–1.6 s, `tts` ~1.5–2.1 s); GPU dropped to **11,154 MiB (90.8%)**. Later healthy window
  (`04:36:12–04:36:49`): `mt` 1.7–2.1 s, `tts` 1.8–2.8 s, overlap removal active, GPU 11,218 MiB (~91.3%).
- **System fact:** the 97% VRAM and live stalls were caused by **our concurrent GPU/CPU probes**, not an
  inherent failure of the cache-640 30B auto config. Our own probe Whisper calls also slowed to 8–45 s on
  items normally taking <1 s because the GPU was shared. Passive `nvidia-smi`/NVML queries do **not** allocate
  CUDA context and are safe during live use.

## 2. Non-negotiable guardrails and evidence-backed non-goals

1. **Never run GPU inference benchmarks, a second Whisper/CUDA model, or a second multi-threaded Demucs
   job while OpenDub is dubbing live.** Enforced in code by `scripts/bench_guard.py` (no GPU override flag).
   Only passive log reads and `nvidia-smi`/NVML sampling are allowed during live dubbing.
2. **Never restart, kill, or sync code into a running live OpenDub** without explicit user confirmation.
   Code changes are made in the repo, tested with `CUDA_VISIBLE_DEVICES=""`, and synced only when the user
   stops OpenDub (or explicitly authorizes a restart window).
3. Keep **B0–B7 frozen**, **B8 active**, and **Q8_0 default MT** until a new candidate passes pre-registered
   dev/holdout gates. Keep `english_via_mt=False` (direct Whisper `translate`) regression-covered too; live
   default uses `english_via_mt=True` (transcribe → Hy-MT3).
4. **Do not expand runtime phrase blocklists** (`Thank you for watching`, etc.). C1 proved phrase lists
   brittle. B8's already-promoted narrow **whole-string** source-label guard (`موسيقى`, credit, CTA exact
   labels) stays frozen as B8 and must not grow into generic phrase suppression. Incident/metric labels may
   be used in offline evaluation counters.
5. **Reject lowering mix `min_speech_s` below 1.0** on current evidence: it converted `c0018` from skip into
   `اشتركوا في القناة`, and the 4 empty audit skips were not confirmed `min_speech_s` misses.
6. Do not promote 7B or 30B to default MT: 40-item greedy proxy F1 was .5917 / .6011 vs Q8_0 .5970 (marginal);
   30B mistranslated clear `تستشهد` as “being cited” where 7B said “martyred”; 7B full-GPU hits 98.7% VRAM
   live on 12 GB with Q8 TTS + `large-v3`.
7. Temp files under `tmp/` (clean when done); audio/benchmark artifacts under untracked `recordings/`;
   tracked files carry **no workstation-specific absolute paths** or credentials. Save padded review clips
   with `scripts/review_clips.py` / `replay_capture.py` for all newly flagged/changed speech-miss cases.
8. Git commits/pushes via the environment git-identity wrapper (`git-id.cmd`), push **`dev` only**. No `main`, tag,
   release, or asset actions without explicit user confirmation. Network via Python/`curl.exe`, never PowerShell.

## 3. Completed in this pass (repo `dev` only; installed live app intentionally not synced/restarted)

- [x] **`scripts/bench_guard.py`**: live-process (`opendub.pyw` python process) + held instance-lock
  detection and passive `nvidia-smi` memory query. GPU benchmarks **always refuse** during live OpenDub;
  `>2`-thread CPU benchmarks refuse unless `allow_live_cpu=True` (explicit user authorization).
  Wired into `replay_pipeline._load_model`, `overlap_study` model loader, and both GPU stages of
  `bench_audit_150_mt.py`.
- [x] **Shared `TextGuardState` + `GuardDecision` in `scripts/text_guard.py`**: one implementation of
  repetition collapse (with live `collapse_repeats` toggle), overlap-prefix strip, B5 substring coverage,
  B7 time-bounded duplicate memory, overlap commit on accepted max-cut chunks, post-TTS `recent` update,
  and `_GAP` semantics (clears overlap + `recent`, preserves `recent_dups` exactly as live). Injected `now`
  uses epoch seconds live and media seconds in replay. Wired into both `opendub.pyw` `DubEngine._worker`
  and `replay_pipeline.run_sequence` — eliminates guard logic drift.
- [x] **`replay_pipeline.py sequence`** now accepts `--task {translate,transcribe}` (default `translate`
  preserved for historical comparability; pass `transcribe` for live Hy-MT3 path), `--language` (`auto` →
  `None`), and `--no-collapse`, and records `task`, `language`, `collapse_enabled` in `summary` so future
  sequence JSONs cannot be misread. `run_manifest` already honors `manifest["task"]` (`build --task transcribe`
  available). `_load_model` runs live-safety preflight.
- [x] **`bench_audit_150_mt.py` v2 source schema**:
  - applies `collapse_repeats` (policy-aware `refined` flag) to produce MT `source` and records
    `raw_policy_text`, `collapse_removed`, and `guards_scope` (explicitly states isolated-WAV scope: no
    cross-chunk overlap/duplicate state);
  - source cache schema bump (`SOURCE_SCHEMA=2`) prevents silently mixing old uncollapsed cached sources;
  - `--policy` (default `B7`) and `--temperature` (default `0.0` greedy; pass `0.7` for production sampling)
    flags; MT cache validity requires matching `temperature` and `source`; skipped-empty cache entries also
    store temperature; report summary carries `temperature`, `policy`, `guards_scope`, and
    `legacy_source_entries`.
- [x] **Manual 30B MoE cache override `mt_moe_cache_mib`**:
  - config default `None` (`"auto"` also auto; number rounds down to 128 MiB step, clamps 0–16384; **`0`
    disables GPU expert cache**);
  - `normalize_moe_cache_override`, `moe_cache_mib(..., override_mib=...)`, `mt_extra_args(...,
    cache_override_mib=...)`; `MTTServer` + `_ensure_mt_server` + `_collect_cfg` + `DEFAULTS` wired; launch
    detail logs `(manual)` when overridden; dense/Vulkan paths unaffected. Applies on next translator start.
- [x] **`BackgroundSeparator.separate(x16)`** returns `(vocals_16k, instrumental_16k)` from **one** ONNX run;
  `instrumental(x16)` delegates to it (one session run per call, bit-identical math to previous formula).
  `BedStreamer` unchanged (no live bed behavior change).
- [x] **Verification (all with `CUDA_VISIBLE_DEVICES=""`, zero GPU allocation):**
  - **123/123 unit tests pass** (up from 110: added tests for live guard, `TextGuardState` Arabic/overlap/
    memory/collapse toggle, `run_sequence` transcribe/language/shared guards with fake Whisper, MoE override
    + `MTTServer._args`, dual-stem separator with fake ONNX session).
  - **`scripts/realtime_paced_replay.py` 7/7 scenarios PASS** against the refactored real `DubEngine._worker`
    (normal, overload `_GAP`, overlap reset, timed/graceful reset, shutdown/relaunch, CPU VAD 550× realtime);
    artifacts in installed untracked `recordings/realtime-replay-20261229-guardrefactor/`.
  - Real live-process guard check: detected `PIDs=[42952, 44872]` and `installed lock held: True`, raised
    `LiveSessionActiveError` for GPU benchmark, allowed 1-thread CPU check. `bench_audit_150_mt.py --dry-run`
    exit 0, `problems: none`.

## 4. Remaining phased plan (ordered, with pass/fail gates)

### Phase A — Close remaining harness-parity gaps (code + mocked unit tests only while live runs; `[ ]`)

Goal: make offline replay measure the pipeline the user actually runs, before tuning any threshold.

1. **Shared unlocked-Auto language state (`LanguageState`)** `[x]` (code + mocked/unit/realtime-worker verified)
   - Implemented in `scripts/language_state.py`: `prepare_chunk` (per-chunk unlocked `detect_language` +
     strong `0.95`/`2.5 s` or pair `0.90`/`2.0 s` hysteresis), `on_first_info` (locked Auto `0.80`/`1.5 s` lock
     and retry language), and `callback` for `transcribe_with_policy`. Wired into `DubEngine._worker` and
     `replay_pipeline.run_sequence` (`language="auto"` / CLI `--language auto`, `--lang-lock` for locked mode;
     summary records `lang_lock`, rows record `language_used` and `detected_language`).
   - Verified: unit tests reproduce `["ar","fr","fr","de"]` unlocked sequence, locked behavior (no
     `detect_language` calls), short-chunk no-flap, and uncertain-info Auto behavior; 7/7 real-worker
     realtime scenarios pass with `LanguageState` active.
2. **Exact-chunk mapping for audit items (`scripts/exact_audit_map.py`)** `[x]` (index built; model scoring is Window A)
   - Standalone mapper writes `exact_index.json` (directly consumable by `bench_audit_150_mt.py --index`),
     exact-chunk WAVs under `wavs/`, `exact_map_details.json` provenance, `unmapped.json`, and `summary.json`.
     Uses conservative rules (manifest exact WAV by ID; log-anchor match cross-checked with logged `in N.Ns`
     duration; explicit target chunk bounds only; manual `live-review` windows expanded to exact subchunks;
     overlap `next` chunk resolved and deduplicated by physical sample ranges). Unmapped items are never guessed.
   - **Built on real data** (CPU-only 1 thread while live OpenDub ran; installed untracked
     `recordings/exact-audit-index-20261229/`): **121 / 150 mapped to 121 independent exact chunks**
     (`manifest_exact_wav` 22, `log_anchor_chunk` 74, `window_exact_subchunks` 12, `explicit_chunk_range` 1,
     `overlap_next_exact_chunk` 12; `same_range_rows_merged=8`), **29 conservatively unmapped**
     (`anchor_match_out_of_tolerance` 11, `no_merged_chunk_near_anchor` 5, `wide_targeted_window_no_explicit_chunk_range`
     9, `review_file_not_in_manifest_entries` 4). `bench_audit_150_mt.py --index ... --dry-run` exit 0 (`problems: none`).
   - Empirical proof on extracted exact subchunks for `03_chant`: `856.14–865.14` VAD **0.0 s**, `865.14–874.14`
     VAD **7.35 s**, `874.14–883.14` VAD **2.37 s** — matching the original live-log inner-chunk VAD values.
   - Scope of `exact_index` scoring via `bench_audit_150_mt.py`: standalone exact chunk with policy + collapse
     (no cross-chunk duplicate/overlap state). Full cross-chunk sequence state is covered by `run_sequence`.
3. **MT-in-loop and real-chunker sequence modes** `[~]` (MT map/http modes done; real-chunker model-backed mode open)
   - **[x]** `run_sequence` now supports `--mt-mode {none,map,http}`, `--mt-map` (JSON `{source: translation}`),
     `--mt-url` (running llama-server), `--mt-target-name`, and `--mt-temperature` (default **0.7 = production**).
     HTTP mode uses `mt_request_body` matching `opendub.pyw` `mt_translate` byte-for-byte (`top_p=0.6`, `top_k=20`,
     `max_tokens=max(64,min(512,len(text)*3))`, `timeout=20.0`, optional `OPENDUB_MT_API_KEY` env header) and runs
     `enforce_benchmark_allowed(needs_gpu=True)` before its first HTTP call. Like live worker, MT error/empty
     results do **not** call `note_emitted` (do not seed `recent`); overlap still commits on accepted source
     before MT (live semantics, test-documented). Unit-tested with mocked map and HTTP sessions.
   - Still `[ ]`: `--chunker live` model-backed mode extending `scripts/realtime_paced_replay.py` with a real
     Whisper backend feeding real `_VadChunker` at 1× wall clock into real `DubEngine._worker` (idle GPU only).
4. **Live-safety guard coverage check** `[ ]`
   - Ensure any remaining benchmark entry points (`live-dub.py`, `dub-file.py` dev tools, ad-hoc scripts in
     `tmp/`) call `enforce_benchmark_allowed`; document in script docstrings that live OpenDub must be stopped.

Phase A exit gate: all new unit tests pass with `CUDA_VISIBLE_DEVICES=""`; parity test proves
`TextGuardState` + `LanguageState` give identical guard/language traces for worker and `run_sequence`
under identical chunk feeds and clocks; no GPU model loads executed while live.

### Phase B — 30B MoE live resilience, VRAM headroom, and MT temperature (mixed passive-live / idle-GPU)

1. **Passive 60-minute live soak on current user config** `[x]` *(completed 2026-12-29 20:08:59–21:08:59; operational gates pass, VRAM gate failed)*
   - **Result (full evidence notes section S):** 720 samples, 275 timing lines (bins 50/50/50/49/34/41), 0 MT timeouts, 0 stale drops, 0 translator/TTS errors, MT p95 **3.6 s** (p50 2.5, p99 4.004, max 11.1), TTS p95 3.0 s, text p95 2.1 s; B8 live guard skipped 1 music + 1 CTA label (`موسيقى`, `اشتركوا في القناة`); 18 overlap-removed. **VRAM gate failed:** used min 11,120 / max 11,883 MiB = **90.5%–96.7%** (p95 95.89%, 68/720 samples >95%, min free 405 MiB), while Window A concurrent startup peak was 91.33% (desktop baseline ~1,088 MiB vs ~679 MiB). No config/default changed. Follow-up option: lower soaks' 12 GB target/cache 640→384 MiB (94→92% target) and re-soak; not yet implemented.
   - User runs their normal dubbing (30B-A3B, cache 640 auto). Agent **only** reads the session log and
     samples `nvidia-smi --query-gpu=memory.used,utilization.gpu` + process working set / private commit
     every 5 s in a lightweight monitor process (no CUDA context, no ONNX sessions, no extra model loads).
   - Metrics per 10-min bin and overall: `text`/`mt`/`tts` seconds p50/p95/p99 and max, MT 20 s timeouts,
     stale-drop lines and total dropped chunks, VRAM p95/max and seconds >95%, process RSS/private commit,
     system free RAM/commit. Record external desktop GPU apps (Photoshop/browser/video) active at peaks.
   - Pass criterion for current 12 GB auto config: **0 MT timeouts**, **0 external-load-free stale-drop
     episodes**, VRAM peak ≤95% absent external GPU loads, MT p95 ≤ ~4 s on ~12 s chunks (pre-probe healthy
     window already showed MT mostly 1–3 s and 0 timeouts).
2. **Concurrent-startup peak VRAM measurement** `[ ]` *(**idle GPU** only)*
   - Measure NVML at 150 ms from launch through load+warm+10 chunks for **actual production startup order**
     (TTS + Whisper preload concurrent with MT launch) vs sequential (Whisper complete, then MT), for
     `cache_override` 640 (auto), 384, 256, 0 on 12 GB with Q8 TTS + `large-v3`.
   - Gate for formula change: change `MOE_VRAM_TARGET_PCT` from 94 → **92** (still inside user's preferred
     90–94% band) **only if** concurrent-startup peaks exceed 95% or leave <500 MiB minimum free VRAM on
     repeated clean runs. Keep `-c 2048`, `-cmoe`, `-lm none`, `cpu-share 0.6`. Any formula change updates
     tests, `HY-MT3-LARGE-MODELS.md`, and README together; keep 16/24/32 GB values labeled formula projections.
3. **MT decoding temperature + seed-variance study** `[~]` *(harness flag ready; GPU run is **idle GPU**)*
   - Models: Q8_0 (default reference), 7B, 30B (standalone cache 8192 for offline benchmark so 30B is fast).
   - Inputs: 40 existing MT items + 4 hard cases + ~30–50 **exact-chunk Arabic sources** selected from Phase A
     high-disagreement or glossary-relevant cases (not 25 s wide review texts). Also ~12 items × targets
     `es/fr/de/zh` to protect non-English fluency.
   - Settings:
     - production sampling `temperature=0.7, top_p=0.6, top_k=20` across **5 seeds/runs per item**;
     - candidate lower sampling `temperature=0.3, top_p=0.6, top_k=20` across **5 runs**;
     - greedy `temperature=0.0` once (comparability anchor);
     - **deferred follow-up (user request, 2026-12-29): test `temperature=0.6` and `0.8` later**
       with the same 5-seed protocol; neither has been tested. Default stays `0.7` until those results exist.
   - Metrics: multi-reference proxy chrF + token F1 (do not use large-v3 `translate` alone — it truncates on
     chunk A; use cross-model MT consensus references and explicit term checks), `drones`/`headlines`/entity
     term hit rate across runs, run-to-run self-F1 (consistency at temp .7 vs .3), `finish_reason=="length"`
     truncation rate, mean/p95 wall latency, and VRAM peak via continuous 150 ms NVML.
   - Gate: change default MT temperature **only** if a candidate clearly improves hard-term/consistency
     metrics at 5 seeds without degrading chrF/F1 or non-English targets and keeps 1.8B latency within noise.
     Otherwise leave `0.7` unchanged and optionally expose `mt_temperature` config (default `0.7`) for users
     who prefer deterministic MT; document greedy-vs-live benchmark gap in `MT-BENCHMARKS.md`.
4. **Optional glossary activation & temperature robustness** `[ ]` *(**idle GPU** for MT runs)*
   - Since `models/mt_glossary.txt` is currently absent, test a small **untracked, local** glossary containing
     only already-validated entries from README/slot 5 (`مسيرات = drones`, `العنوين = headlines`; also test
     standard `العناوين` spelling alongside ASR variant `العنوين`) on Q8_0 and 30B at **temperature 0.7 (5 runs)**
     vs no glossary.
   - Gate: glossary must hit `drones`/`headlines` in ≥90% of sampled runs while leaving unmatched items'
     prompts byte-identical (already guaranteed by `glossary_prompt_prefix` returning `""`).

### Phase C — Root-cause speech/music separation study (vocal stems, not phrase lists) (`[~]`, mostly idle-window; live3 dev screening done, no promotion)

1. **Product decision boundary — lyric dubbing is a desired future option, not the default yet**
   - User (2026-12-29): "the lyric idea sounds great" — keep **dubbing sung/chant lyrics** as a
     documented future opt-in feature candidate to evaluate after Window A; current default stays
     background music (conservative), singing metrics stay in a separate bucket, and news-speech
     precision / non-speech suppression must not be traded to boost singing recall.
   - If Phase C validates vocal-stem/language gating without CTA/credit false dubs and meets live CPU/
     latency gates, add an opt-in toggle (e.g. `"dub_singing": false` default) reusing the shared
     continuous Demucs pass (vocals stem) only when background separation is active; document
     latency/VRAM implications and keep it off by default until live-verified.
2. **Exact-chunk labeled pools (no padded-window leakage, split by capture and contiguous time block)**
   - Split rule: group by source capture session and contiguous time blocks (no adjacent/overlapping windows
     across dev and holdout). Reserve at least one full capture session (e.g. `debug-live-20261227-1536` or a
     new external capture) plus a contiguous block of capture-4 as **untouched holdout**; tune only on dev.
   - **Tier-1 (user-verified) anchors:**
     - speech positives: live-review 02 Khanty-Mansiysk exact live-missed chunk; user-confirmed quiet speech
       examples from notes; known genuine continuation/speech cases already fixed by B4–B6;
     - non-speech negatives: user-confirmed non-speech windows `15:54:51–15:56:39`, manifest 8 non-speech
       windows (+ H9), original `04_duplicate` 928.1 `Thank you` hallucination target, `21-25-19` low-speech
       hallucination block exact chunks, `c0018` (high confidence non-speech per 3-model CTA consensus + vocal
       VAD 0 — label as proxy-supported, separate from Tier-1), 19:58 VAD-confusing music/outro segment, and
       exact low-VAD outro windows from capture-4/5 sequence replays.
   - **Expanded proxy-labeled pools (labeled `proxy`, never mixed into Tier-1 counts):**
     - speech-over-music positives: capture-2 gate-rejected speech candidates aligned from exact event/chunk
       offsets (`16:50:41`, `16:51:36`, `16:52:29`, `17:22:49` — use log timestamps → exact `ranges` from
       `events.jsonl`/`collect_raw_chunks`, verify offset alignment by matching logged text to forced decode),
       plus items where ≥2 of `large-v3`/`medium`/`small` forced decodes and 7B/30B MT agree on content;
     - hard negatives: VAD≥2 s pure-music/interstitial chunks and CTA-looking outputs (`Subscribe`, `Thank you`,
       credit phrases) where models disagree or vocal-stem VAD ≈0. Quarantine unresolved items (`disputed`).
   - **Controlled synthetic TTS ground-truth stress set** (exact labels, no speakers needed):
     - Use `edge-tts` Python API directly (never PowerShell network) with multiple Arabic voices/dialects
       (list available `ar-*` voices first; e.g. Gulf/Egyptian/Levantine if offered) speaking public-domain /
       constructed news sentences with numbers and named entities.
     - Mix with **real captured music beds** from non-speech interstitial segments at SNR `{-10,-5,0,+5,+10} dB`,
       voice gains `{-6,-12,-18} dB`, simple room reverb, and two-voice overlap (primary text = ground truth,
       secondary voice = distractor also logged). Include **pure music beds with zero voice** (exact negative
       label) and non-Arabic TTS clips (`en,es,fr,de,zh`) for non-Arabic/auto-language tests.
     - Save exact ground-truth transcripts, mix parameters, and WAVs under untracked `recordings/`.
     - Limitation: TTS prosody and clean phonation differ from real field speech and cannot simulate real
       singing → use as a **controlled stress/regression gate**, never sole proof of real-world recall.
3. **Efficient vocal-stem caching (CPU only; run only when live OpenDub is stopped)** `[~]`
   - **Done (offline streaming helper):** `StemStreamer` in `scripts/background_sep.py` returns aligned
     `(bed_seg, vocal_seg)` pairs per 5.85 s hop from one `sep.separate(window)` ONNX call, using the same
     OLA window weights and sample alignment as `BedStreamer` (`[i*HOP_16K, (i+1)*HOP_16K)`). Unit-tested
     with a fake separator (call count == hops, exact 1:3 stem linearity after OLA, lengths, `reset`).
     Online sharing inside `_bed_worker` (feeding a timestamped vocal ring buffer without changing bed
     playback) is still `[ ]` and only prototyped if Arms C–E win offline.
   - **Done (2026-12-29 cache runner + first full capture):** new `scripts/cache_vocal_stems.py` runs
     `enforce_benchmark_allowed(needs_gpu=False, cpu_threads=8)`, streams a capture through `StemStreamer`,
     zero-flushes/trims to exact capture sample count, and writes vocal WAV + index JSON with raw-PCM
     capture SHA-256, model SHA-256, hop/segment ranges, and RTF. Smoke: live3 10 min = 149.8 s, RTF .2497.
     Full **live3 30 min** cached to `recordings/vocal-stems-cache/live3_vocals.wav` + `live3_index.json`
     (1,799.72 s = 28,795,520 samples, 308 segments, 430.1 s wall, **RTF .239**, CPU 8 threads).
   - **Remaining:** cache the other captures as needed (untouched holdout live2 command is in the handoff
     RUNME; ~14 min CPU per 60 min at observed RTF). The offline Arms A–E evaluator is now built (item 4).
4. **Offline candidate arms (exact chunks, `large-v3` primary + `medium`/`small` cross-check)** `[x]` *(screened on live3 dev; no candidate promoted)*
   - **Screening result (2026-12-29, live3 30 min, 203 chunks, `large-v3`, `task=transcribe`, auto language, no labels attached):**
     `recordings/vocal-arms-dev-live3/` (B7 base, all 50 A/C/D/E arms via cached model calls) and
     `recordings/vocal-arms-dev-live3-B8/` (A/C under active B8); smoke `recordings/vocal-arms-smoke-live3/`.
     - B7 Arm A: 186 emitted, 15 empty, 2 duplicate skips, 2 exact CTA labels.
     - Arm C: only change = chunk 1433.94 s (mix VAD 1.552 s, vocal VAD 0.0 s) skipped instead of
       emitting `اشتركوا في القناة` (CTA); 185 emitted, 1 CTA label; no other row changed.
     - Arm D (all 12 combos): only change = chunk 1509.32 s (vocal VAD 3.48 s, mix VAD 0.0) emitted as
       lone `شكرا` ("thanks"); 187 emitted, no label/duplicate change.
     - Arm E (all 36 combos): rejected that single D fallback candidate (mix-open token F1 0.0 < .4–.6);
       186 emitted identical to A.
     - Under active B8: A = 184 emitted/15 empty/2 label skips; C = 184 emitted/16 empty/1 label skip;
       single row diff is 1433.94 s label-skip vs VAD-empty (same user-visible drop; zero emitted text diff).
     - **Decision:** no arm beats A on user-visible output; C's benefit is already subsumed by B8's label
       guard; D's lone `شكرا` recovery is low-value/hallucination-risk and rejected by E. **No promotion; B8 and
       defaults unchanged.** No holdout/cross-model sweep run because no dev candidate won (per gate). Arm B
       diagnostic skipped. Unlabeled live3 dev limits recall accuracy claims; if revisiting, use labeled/Tier-1
       pools + untouched captures.
   - **Built 2026-12-29:** `scripts/evaluate_vocal_arms.py` + tests + `docs/VOCAL-ARMS-EVALUATOR.md`.
     Implements Arms A (mix control), B (dev-only negative control), C (vocal-VAD gate on mix ASR),
     D (gated vocal-stem fallback with `v_min`/`r_min`/floor sweeps), E (cross-view mix-open token-F1 gate).
     Uses shared `TextGuardState` + `LanguageState`, deep-copied policy variants (frozen policies untouched),
     model-call caching (raw Whisper outputs only; policy/language/guard logic run fresh per arm),
     `--dry-run` (0 GPU/model loads), `--resume`, multi-model `--models`, label pools (`labels_path` with
     `tier`/`label`/`reference`), pairwise recovery/false-dub deltas + bootstrap 95% CI, Markdown + JSON reports.
     Unit tests **165/165 pass** (CUDA hidden); real live3 dry-run passed (203 chunks, 50 arm specs, 0 GPU loaded).
     Untracked handoff for another AI: `recordings/vocal-arms-handoff-20261229/` (`config-dev-live3.json`,
     `config-holdout-live2.json`, `labels-template.json`, `RUNME.md`).
   - **Arm A (control):** frozen B7 on mix (`min_speech_s=1.0`, current profiles).
   - **Arm B (diagnostic negative control, not for promotion):** mix B7 with `min_speech_s=0.5` / `0.0` on dev
     only to quantify false-dub cost of raw threshold lowering across the whole negative pool.
   - **Arm C (vocal-VAD gate, mix ASR):** replace the B7 precheck's `vad_speech_s` measurement with **vocal-stem
     VAD seconds** (computed on the cached aligned vocal stem for `base_audio` range), while Whisper still
     transcribes **original mix audio** with unchanged B7 confidence/retry. Keeps Whisper's acoustic input
     unchanged and tests whether vocal VAD better gates speech-over-music.
   - **Arm D (gated vocal-stem fallback ASR):** run normal B7 mix; only if mix is skipped low-VAD or empty after
     retry, run fallback Whisper `transcribe` on the aligned **vocal stem** (with B7 retry/confidence rules)
     when:
       - vocal VAD seconds `>= v_min` (sweep `1.0`, `1.5`), **and**
       - vocal VAD ratio `vad_voc_s / dur_s >= r_min` (sweep `0.15`, `0.20`, `0.25` — pilot CTA `poem_04` was `.074`),
       - and stricter vocal fallback `logprob_floor` (sweep `-1.35` / `-1.25` for large-v3) + duration-scaled retry minimum.
   - **Arm E (cross-view consistency fallback):** Arm D candidate accepted only if vocal-stem text also
     agrees (token F1 threshold swept on dev, e.g. `.4–.6`) with an unfiltered/gate-open mix decode on the same
     chunk, or with adjacent-context decode. Note pilot tension to test honestly: cross-view rejected pilot
     `poem_04` CTA (`mix=''` vs `voc=CTA`) **but would also reject 28 s `chant_03`** (`mix=''`, `voc=lyrics`);
     test on exact chunks and keep singing in its own bucket.
   - Use `transcribe_with_policy`'s `speech_duration_fn` / new optional `audio_override_for_asr` hook in a
     new policy wrapper (do **not** mutate frozen `transcribe_policy.BASELINE_POLICIES` entries; implement
     candidate arms in an experimental policy subclass/config dict first, add `B8` to `BASELINE_POLICIES`
     **only** if it wins). Add policy fields via a new `WhisperPolicy` candidate rather than editing B0–B7.
5. **Metrics, statistics, and promotion gate to B8**
   - Primary metrics on **live-mode `task="transcribe"` `large-v3`** with `TextGuardState`:
     - Tier-1 + proxy speech-miss recovery count and source-token recall/F1 against wide-context/multi-model
       reference (labeled proxy), paired per-item better/worse/tied and **bootstrap 95% CI** of net speech recall;
     - non-speech false-dub count/rate on manifest non-speech and exact negative pool; **CTA/outro insertion
       rate per audio hour** on full sequence replays (evaluated offline with phrase counters, never filtered
       by phrases); repetition/duplicate false skips and over-collapse count on poem/emphasis controls;
     - singing bucket reported separately (lyric retention vs unwanted music dubs);
     - latency (`transcribe_s` on GPU) and CPU cost if separation is online.
   - Cross-model non-regression: `medium` and CUDA `small` must not increase non-speech false dubs or lose net
     genuine-speech recall; CPU `small int8` evaluated and reported separately (known `c0031`/H6 collision —
     no CPU profile change unless separately justified).
   - **Online feasibility gate before any live default:** if a candidate needs vocal stems live, prototype an
     async/bounded integration that **shares** the existing continuous Demucs pass when `keep_background` is
     active (no second ONNX inference; one `Stems` pass serves bed + ASR), and otherwise runs a separate
     background separator thread. Run a ≥20-minute real-audio, 1×-paced `DubEngine` test with real Demucs CPU
     load (while user is not live dubbing) proving **0 added stale drops, 0 unexpected `_GAP`, and bounded
     recovery delay** (e.g., recovered fallback text still relevant, not arriving >2 chunks late). If vocal
     fallback arrives too late for live TTS, restrict it to transcript-only/sidecar or reject for live.
   - Promotion requirements: pass all offline dev gates, confirm **once** on untouched holdout, pass online
     pacing gate (if online feature), add **B8** row to baseline registry (keep B7 row and B0–B7 snapshots
     untouched), default config opt-in/`ACTIVE_BASELINE` switch documented and committed to `dev`, then sync
     to installed copy **only when user stops/restarts OpenDub**.

### Phase D — Narrow music-label guard and entity glossary (after Phase A exact-chunk counts)

1. **Music-label audit → conditional guard** `[x]` *(implemented as B8, 2026-12-29)*
   - **Result:** active **B8** adds `source_label_guard=True` and `source_label_kind()` in
     `scripts/text_guard.py` (anchored whole-string normalized match after collapse/overlap strip; repeated
     same-label matching; Arabic labels `موسيقى`/`ترجمة نانسي قنقر`/`اشتركوا في القناة`; distinct log line
     `non-speech source label skipped (<kind>)`; replay counter `non_speech_label_skipped`). CPU-only
     `scripts/replay_saved_guards.py` applied B8 to all four Window A sequence files: B7 replay matched all
     1,603 saved chunks with **0 changes**; B8 changed **only 4 exact label chunks** (`live5 large-v3`
     credit 376.58 s + music 3226.84 s; `live5 medium` CTA 41.88 s + 608.24 s; live4 large-v3 and legacy
     translate: 0 changes) and no normal sentences. Exact-chunk audit at 0.7 and greedy each had 3 exact
     label sources (music/credit/CTA). **155/155 unit tests pass** (CUDA hidden). Artifacts:
     `recordings/window-b-20261229/guard-replay/`.
   - From Phase A exact-chunk B7 live-mode sequence outputs, count chunks whose **entire** normalized text
     consists only of observed music-label tokens (collect candidate label tokens from data first, e.g.
     `موسيقى` and bracketed `[Music]`-style tags; collapse repeated occurrences of the same label token for
     matching only, so `موسيقى موسيقى` also matches the pure-label test even though repetition collapse keeps 2×).
   - Check how often those exact chunks actually reached MT/TTS in sequence context (after overlap and
     duplicate guards).
   - **Implement only if confirmed rate is material** (pre-registered threshold: ≥1 non-speech label dub/hour
     on held-out exact sequences). If implemented: anchored **full-string** normalized match after
     `collapse_repeats` and overlap strip inside `TextGuardState`, optional policy/config flag, distinct log
     line (`non-speech music label skipped`) and counter. Unit tests must prove sentences merely mentioning
     music (`الموسيقى هادئة`, “the music stopped”, sung lines with words) are **never** dropped.
2. **Entity/terminology refinement (evidence-first, no global prompt bloat)** `[~]`
   - Keep global prompt unchanged (faithful/context prompts already rejected: Q8 F1 .5970→.5937). Keep default
     Q8_0 unchanged.
   - Improve `mt_glossary.py` matching **only** for measured failure modes:
     - **Done (2026-12-29):** longest-source-first ordering with non-overlap span suppression (a longer entry
       like `مسيرات هجومية` suppresses shorter `مسيرات` on that span; non-overlapping shorter terms still
       match); Arabic clitic-aware boundaries allowing leading `و/ف/ب/ل/ك` + optional `ال` (`بمسيرات`,
       `والمسيرات`, `بالمسيرات`, `للمسيرات`) while rejecting stem/suffix matches (`خمسيرات`, `مسيراته`,
       `المسيراتية`, `مسيراتنا`). Diacritics/tatweel/case normalization, 12-entry/400-char caps, and
       unmatched prompt byte-identity preserved. Unit tests **157/157 pass** (CUDA hidden). Remaining:
       proper-noun mining (`mine_glossary.py`) + corpus/GPU validation.
     - **Remaining:** check false substring hits on corpus; proper-noun mining + holdout validation.
   - **Proper-noun mining without Arabic speakers** (`scripts/mine_glossary.py`, new dev script):
     - Input: exact-chunk Arabic sources from Phase A with high 7B-vs-30B MT disagreement (`token F1 < .6`,
       12+ items in 150-run even on wide windows — recompute on exact chunks) or recurring capitalized entity
       variants across live logs (`Khanty/Khamty`, `Mayadeen/Multaqa`, `Eizenkot`, `Daamoush/Dabdab`, etc.).
     - For candidate Arabic proper-noun spans, query **Wikidata/Wikipedia Arabic↔English interlanguage labels**
       via Python `requests` or `curl.exe` (never PowerShell). Accept an entity mapping only when:
         (a) normalized Arabic label/alias matches the source span, and
         (b) candidate English label is consistent across ≥2 retrieval results or exact Wikipedia `langlinks`;
       record source URLs, Arabic/English labels, and example clip IDs in an untracked JSON provenance file.
     - Write proposals to `models/mt_glossary.suggested.txt` (never overwrite `models/mt_glossary.txt`
       silently); apply locally to test only after provenance checks.
     - Separate **ASR source errors from MT errors**: if Whisper Arabic text itself lacks the right word
       (e.g. truncated `هابر` ending), MT glossary cannot fix missing audio information; if ASR consistently
       writes a variant Arabic spelling (`العنوين` for `العناوين`, `خانتي`/`خنطي` for Khanty), include the
       observed source variant as a glossary key and measure false-hit rate on non-entity sentences in holdout.
   - Metric: entity exact-match/normalized alias hit rate + hard-term accuracy over ≥5 runs at production
     `temperature=0.7` (not greedy only), plus chrF/F1 on affected items. Non-matching items must be unchanged.

### Phase E — External generalization, non-Arabic, code-switch, Record playback, and live validation

All model-backed runs below occur only when OpenDub live is stopped (or during a user-driven live session
where the agent performs **passive** capture/log/NVML work only). Any rolling live capture started must
immediately schedule an end-analysis automation timer and record the timer ID in the status snapshot, per
`AGENTS.md`.

1. **Second-stream / external holdout** `[ ]`
   - Current evidence is heavily one broadcast family (Al Mayadeen-style Arabic news from FreeTube). Record a
     new 30–60 min stream with **different** speaker mix/accent/noise/music profile (user starts playback;
     agent runs `scripts/capture_stream.py` rolling capture + immediate analysis timer).
   - Evaluate frozen B7 vs any B8 candidate on exact live-mode `transcribe` replay; never tune on this external
     set before scoring it once. Report per-hour emitted/empty/duplicates/collapses/errors/timeouts.
2. **Uncaptured historical misses (`18:00:41`, `18:36:20`)** `[ ]`
   - Audio was never captured and cannot be recovered retroactively. Instead ensure future live captures have
     rolling capture enabled during user sessions so `review_clips.py` can save every rejected/low-confidence
     window with exact surrounding audio before segments close.
3. **Noisy code-switch `lang=AUTO` (`lang_lock=False`)** `[ ]`
   - Use known-text TTS code-switch clips (Arabic sentences with embedded English names/phrases, Arabic↔French
     or Arabic↔English speaker alternation) + captured real speech to measure language-detection flapping,
     switch lag (chunks), wrong-language ASR output rate, and target MT quality under shared `LanguageState`.
   - Only tune switch thresholds (`0.95`/2.5 s strong, `0.90`/2.0 s pair) if flapping or stuck-language errors
     are quantified above baseline without slowing genuine language switches.
4. **Non-Arabic source coverage** `[ ]`
   - Expand beyond the single bundled English voice reference: known-text TTS clips in `en,es,fr,de,zh` (exact
     ground-truth text for ASR WER/CER) and/or public-domain licensed audio downloaded via `curl.exe`. Measure
     auto-language detection, `transcribe` → Hy-MT3 quality, and `english_via_mt=False` fallback behavior.
5. **Record output on real playback device + non-1.0 playback speed** `[ ]`
   - Run Record output during user-supervised playback through a real device (or loopback capture of that
     output device for an objective signal check) at `playback_speed=1.0` and one non-1.0 speed (e.g. `1.1`);
     verify WAV duration/alignment against cue times, JSON `playback_speed`/cue timestamps, SRT/VTT millisecond
     monotonic non-overlap, and live target-language switch sidecar consistency.
6. **Workstation GPU scaling verification on 16/24/32 GB cards (external/community) `[ ]`**
   - Values for 16 GB (4480), 24 GB (12160), and 32 GB+ (16384 cap) remain **formula projections**. **[x]**
     `scripts/mt_launch_plan.py` (+ pure `build_plan`) is implemented: prints model label, reserve, auto/manual
     cache MiB, formula projected peak MiB/%, and exact `mt_extra_args` (`--mt-model`, `--whisper`, `--tts-quant`,
     `--vram-mb`, `--cache-mib`, `--json`; uses passive `nvidia-smi` only if `--vram-mb` omitted, never loads
     a model). Still `[ ]`: external users running actual load+warm on 16/24/32 GB cards to report measured peaks.

## 5. Turn-batched execution schedule (minimizing turns and protecting live dubbing)

| Batch | Can run while user dubs live? | Work bundled into one turn/pass | Expected time / resource |
|---|---|---|---|
| **Batch 1 (done)** | Yes (CUDA hidden) | Guard, `TextGuardState` parity refactor, `replay_pipeline` task/language/collapse flags, audit schema/temp/policy flags, `mt_moe_cache_mib` override, `BackgroundSeparator.separate`, tests + docs | Done: 123/123 unit tests, 7/7 real-worker scenarios pass |
| **Batch 2 (done, this session)** | Yes — ran with CUDA hidden | `LanguageState` shared by worker + replay; `StemStreamer` dual-stem OLA + unit test; `scripts/mt_launch_plan.py` + unit test. Verified **129/129 unit tests** + **7/7 real-worker scenarios pass** (all with `CUDA_VISIBLE_DEVICES=""`) | Done; zero GPU allocation, zero live interference |
| **Batch 3 (done, this session)** | Yes — CUDA hidden + CPU-only 1-thread mapping | `scripts/exact_audit_map.py` exact index built (121/150 independent exact chunks, 29 unmapped conservatively, dry-run PASS); `--mt-mode map`/`http` in sequence replay with production request body; **133/133 unit tests** pass | Done; zero GPU allocation |
| **Batch 4 (next code turn, still live-safe)** | Yes — code + tests only; CUDA hidden | Real-Whisper `--real-models` mode in `realtime_paced_replay.py` (for Window A); synthetic `edge-tts` stress-set builder script (text list, mix recipes, manifest schema) + unit tests without network calls | Pure code + mocked/local tests; no GPU or model-server launches while live |
| **Passive Live Soak** | Yes — user keeps dubbing normally | 60-min read-only log + `nvidia-smi` (5 s interval) + process memory monitor; summarize MT/TTS p50/p95/p99, timeouts, stale drops, VRAM peaks; no test servers | Runs during normal live use; negligible load |
| **Idle-GPU Window A (one consolidated GPU/CPU window when user stops OpenDub)** | **No — OpenDub must be fully stopped (user confirms)** | (1) B7/B0–B6 re-baseline on `task="transcribe"` `large-v3` + `medium` sequences + new `transcribe` manifest; (2) concurrent-startup NVML peak test; (3) MT temp study (Q8/7B/30B, greedy + 0.3×5 + 0.7×5, non-English subset); (4) glossary temp-0.7 5-run test; (5) continuous vocal-stem caching of dev captures on CPU after GPU jobs finish | Est. ~1.5–3 h depending on sequence count and MT seed runs; orchestrate with **one** driver script writing a single `report.md`/`results.json` and cleaning up every server child in `finally` |
| **Idle-GPU Window B (after Arm A–E offline selection)** | **No — OpenDub stopped** | Candidate B8 cross-model exact-chunk + full sequence runs, untouched holdout confirmation, real-Demucs 1×-paced worker test, then (with user consent) installed sync + supervised live soak | Batched into one script; review clips auto-saved for all decision changes |
| **External / user-decision sessions** | User-controlled live sessions | Second-stream capture with mandatory end-analysis timer, real playback Record check, external 16/24/32 GB reports | Scheduled with user |

### Exact commands for Idle-GPU Window A (never run these while live; guard will block)

```bash
# 1) Live-mode sequence replay (Arabic source guards -> MT-ready text), vs legacy direct-translate replay:
python scripts/replay_pipeline.py sequence --capture-dir <capture-dir> --policy B7 --model large-v3 \
  --device cuda --compute-type float16 --task transcribe --language auto --out <out>/B7_large_live_transcribe.json
python scripts/replay_pipeline.py sequence --capture-dir <capture-dir> --policy B7 --model large-v3 \
  --device cuda --compute-type float16 --task translate --language ar --out <out>/B7_large_legacy_translate.json

# 2) Separate transcribe-mode manifest (never overwrite frozen translate manifest):
python scripts/replay_pipeline.py build --capture-dir <capture-dir> --out-dir <manifest-transcribe-dir> \
  --task transcribe --language ar
python scripts/replay_pipeline.py run --manifest <manifest-transcribe-dir>/manifest.json \
  --policy B7 --model large-v3 --device cuda --compute-type float16 --out <out>/B7_manifest_transcribe.json

# 3) Audit MT on EXACT-CHUNK index at production temperature 0.7 and at greedy 0.0 (separate output dirs):
python scripts/bench_audit_150_mt.py --root <installed-root> \
  --index <installed-root>/recordings/exact-audit-index-20261229/exact_index.json \
  --out <installed-root>/recordings/exact-audit-mt-07 --stage all --policy B7 --temperature 0.7 --cache-mib-30b 8192
python scripts/bench_audit_150_mt.py --root <installed-root> \
  --index <installed-root>/recordings/exact-audit-index-20261229/exact_index.json \
  --out <installed-root>/recordings/exact-audit-mt-greedy --stage all --policy B7 --temperature 0.0 --cache-mib-30b 8192
```

All scripts above now refuse to run GPU stages if an OpenDub process/instance lock is detected, and each
stops only the server/model process it started (`proc.terminate()` in `finally`, never port-wide kills).

## 5b. Deferred backlog (2026-12-30)

Tracked in `docs/REFINEMENT-NOTES-2026-12-27.md` → **“Current status and deferred backlog — 2026-12-30”**.

- **Deferred (external dependency, cannot resolve now):** human Arabic ear review (also final labels for singing/vocal-arm policy), 16/24/32 GB 30B cache field reports, external/noisy code-switch holdout, uncaptured misses `18:00:41`/`18:36:20`, overnight capture / long bypass soak.
- **Open/actionable (controllable, ordered):** **HarmoChrono music-feel master track Stages 1–4** (`docs/HARMOCRONO-2026-12-30.md` M4; Stage 1 = speech-guided quiet-speech chunking + incident source bundles; do not jump to routing before gates). Separate non-blocking backlog: 0.6/0.8 MT temperature sweep (default stays 0.7), glossary mining, release/tag/`main` work (needs explicit user go). Deferred/needs user go to start: Stage 5 melody-preserving singing lyric-dub research. Deferred by user: longer 640-vs-384 cache benchmark. Closed/verified: GPU Demucs Use GPU live test (12 GB overcommit fallback added).
- **Next candidate to evaluate — Telegram TinyASR (deferred; documentation only, not started):** 38 INT4 per-language packs (~30–38 MiB each, ~60M params/pack, full set ~1.29 GB compressed, 75 languages/script variants; Apache-2.0 since 2026-12-29), Rust/C/WASM runtime with streaming greedy + beam-4 final pass, punctuation/timestamps/tinypar/Silero VAD/end-of-turn, tinylid language ID, ~100–120 MiB RAM. Reported accuracy is mixed: strong for **Arabic (FLEURS 5.0% vs Whisper Large v3 9.3%)**, Hindi, Persian, and low-resource languages, but **worse than Whisper Medium/Large v3 on English and high-resource European languages**; self-reported WER and mismatched benchmark counts (TinyASR 209 vs Whisper 197) caveat the averages. No speaker diarization, one language per session, no translation. Captured for future evaluation only — no model download, integration, or B0–B8/Whisper default change. Full notes, tables, and links: `docs/TINYASR-2027-01-01.md`.
- **Deferred tooling plan — offline full-engine replay CLI (`scripts/opendub_cli.py`, plan only, not started):** build the offline replay tool first, not live headless yet: import and reuse `DubEngine` from `opendub.pyw` via `importlib` (no second pipeline); inputs `--wav`, `--config-json` exported from GUI so internal flags match `_collect_cfg`, optional `--realtime` speed factor, and `--backend`/`--gate`/`--router` overrides; plumbing only by injecting WAV blocks where `ProcessLoopback` feeds capture and replacing PortAudio speakers with a buffer writing `output.wav` (never touch system audio or the silent sink); cleanly start/stop Whisper, MT (`llama-server`), and TTS servers and write `run.log`, `events.jsonl`, and cue timings; score predicted 0–5 timeline, raw music exposure, skipped speech, and TTS lag against `recordings/clip-baseline-20261230-almyadeen/timeline.csv`. Reason: deterministic repeatable A/Bs on the problem clip without UI/speaker routing/re-winding. Add live headless mode (`--pid`, Ctrl-C stop) only later if needed. Full detail: `docs/HARMOCRONO-2026-12-30.md` M7; estimate ~4–8 h solid offline (2–3 h minimal), +1–2 days live headless.

## 6. Decisions deferred to the user (non-blocking for Batches 2 and passive soak)

1. **Singing policy (updated 2026-12-30; supersedes 2026-12-29 note):** preserve original singing/music
   performance with lyrics/vocals intact by default — music plays **instead of** spoken dub on music-only
   scenes, never monotone spoken TTS lyrics over an instrumental. Future **melody-preserving** lyric/singing
   dub is a separate **opt-in** research track (Stage 5 in `docs/HARMOCRONO-2026-12-30.md`), requiring rhythm/
   syllable-aware lyrics, singing synthesis or voice conversion, section-level fallback to original, and
   license gates; ask the user before starting it.
2. **Idle-GPU maintenance window:** user will restart installed OpenDub and confirm before Window A starts;
   until then, only repo code/tests (CUDA hidden), docs, and passive monitoring run.

## 7. Window A execution results (2026-12-29)

Executed with OpenDub stopped/GPU idle. Full report: installed untracked `recordings/window-a-20261229/report.md`; details in `docs/REFINEMENT-NOTES-2026-12-27.md` section J.

- [x] Concurrent-startup NVML peak test: 30B cache640 production order **11,223 MiB (91.33%)**, cache384 89.25%, cache256 88.21%, cache0 86.04%; 7B+Whisper medium peak **11,854 MiB (96.47%)**. No 30B cache-formula change.
- [x] MT temperature study (Q8_0/7B/30B, 5 seeds): 0.3 improves seed self-F1 (+.014–.038 over 0.7) with no 0.7 quality gain on Q8/7B; Q8 hard terms missed at all temps; Q8 leaked Arabic chars in 3/192 sampled non-English outputs. **Default temperature stays 0.7**; optional `mt_temperature` knob deferred.
- [x] Glossary at 0.7 × 5 seeds: Q8_0 0/6 → **6/6** on drones/headlines; 7B/30B already 6/6 baseline.
- [x] Exact-chunk audit (121 chunks/114 non-empty) at 0.7 & greedy: 7B-vs-30B agreement .769/.770; greedy-vs-0.7 drift .943/.940; confirms `موسيقى`→"Music", credit→"Translation by Nancy Qanqar", `اشتركوا في القناة`→"Subscribe to the channel"; chant chunks translate coherently; Khanty-Mansiysk exact chunk mistranslated ("Khanati Musisk One"/"Khan-Ty Musisk Odd").
- [x] B7 live-mode sequence replays (`large-v3` live5/live4, `medium` live5, legacy translate live5 parity): live5 large-v3 364 emitted/35 empty/0 dup/38 overlap-removed/2 collapsed; live4 large-v3 391/12/0/50/0; live5 medium 365/35/0/27/1. Guard hits meet Phase D threshold: live5 large-v3 `موسيقى` 1/h + `ترجمة نانسي قنقر` 1/h; live5 medium `اشتركوا في القناة` 2/h → implement narrow full-string source-label guard next.
- [x] B8 narrow source-label guard (post-Window A follow-up): B8 active; CPU guard replay on four saved sequences drops only 4 exact label chunks (live5 large-v3 364→362, live5 medium 365→363; live4 and legacy unchanged); B7 replay 0 changes; 155/155 tests pass; artifacts `recordings/window-b-20261229/guard-replay/`.
- [ ] Deferred MT temperature follow-up: test `temperature=0.6` and `0.8` later (never tested; default stays 0.7).
- [x] B0–B6 live-mode transcribe baseline sequences on live5 (`large-v3` and `medium`): B0 flooded labels/hallucinations (large-v3 374 emitted/20 label hits/22 dup/82 row diffs vs B7; medium 385/8 labels/13 dup/95 diffs), B1/B2 mostly recovered (large-v3 369/4 labels; medium 366–368/3 labels), B3–B6 matched B7 on large-v3 (364 emitted) and differed only on 1–2 medium music/chant chunks (365 emitted); B8 replay still only drops exact labels. Artifacts `recordings/window-b-20261229/sequences/` + `baseline_sequence_summary.json`; notes section L.
- [x] Separate transcribe-mode manifest built + labeled + B7 run: `recordings/window-b-20261229/manifest-transcribe/` (140 clips, task transcribe/language ar, 86 dev/54 holdout, same ranges/SHA as frozen manifest; labels 125 speech / 8 non-speech / 7 disputed; B7 large-v3 0/8 non-speech false dubs, 1/125 speech empty, self-ref F1 .992, mean .527 s/clip). Frozen manifest untouched; notes section O.
- [x] Untouched-capture B7/B8 expanded: live1 large-v3 B7 363 emitted → B8 360 (3 CTA dropped); medium live1 361→359 (2 CTA), live2 267→267 (0), live3 187→186 (1 CTA), live6 359→358 (1 CTA); zero normal-text changes. All captures now have large-v3 + medium B7/B8 results; consolidated `untouched/untouched_summary.json`; notes section N.
- [x] Untouched-capture B7 large-v3 live transcribe + CPU B8 guard replay: live2 (40m) B7 267 emitted/0 labels, B8 unchanged; live3 (30m) B7 186 emitted/2 CTA labels, B8 184 emitted (2 dropped); live6 (60m) B7 359 emitted/7 emitted labels + 1 duplicate label, B8 352 emitted (8 dropped); zero normal-text changes. Artifacts `recordings/window-b-20261229/untouched/` + `untouched_summary.json`; notes section N.
- [ ] Continuous vocal-stem caching / Arm A–E experiments (deferred).
- [ ] Passive 60-min live soak on 30B (needs live session with passive-only monitor).
