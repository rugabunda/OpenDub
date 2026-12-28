# Whisper refinement notes — 2026-12-27

## Status snapshot (2026-12-27 ~18:49; historical sections below are preserved verbatim)

- **Active baseline: B4.** `ACTIVE_BASELINE = "B4"`; B0 original/legacy, B1/B2/B3 frozen snapshots in `scripts/transcribe_policy.py`; C1 rejected. B4 = B3 VAD filter + base-audio Silero VAD precheck (`min_speech_s=1.0`) + duration-scaled retry + last-3 duplicate guard + looser per-model confidence floors (`small -1.65`, `medium -1.40`, `large-v3 -1.35`; `no_speech_cut=0.90`, `logprob_cut -0.9` small / `-1.0` medium+large).
- **Completed:**
  - Phase 0: single-source `transcribe_policy.py`, atomic `OverlapState`, `_GAP` clears overlap+`recent`, policy/overlap unit tests.
  - Phase 1: `replay_pipeline.py build/label/run`, exact 140-clip manifest (110 speech / 22 disputed / 8 non-speech; dev 86 / holdout 54; manifest SHA-256 `2a0ba052...415122459`), conservative auto-labels with `--reuse-outputs`.
  - Phase 2: cached decodes for small/medium/large-v3 CUDA float16; threshold sweeps; B2, B3 (VAD precheck), B4 (looser floors) promoted in turn; H9 hard-case audit.
  - Phase 2/3 live + replay: 1 h live capture (`debug-live-20261227-1536`) and 40-min live2 capture (`debug-live2-20261227-1649`); full exact sequence replays for B3/B4; 140-clip actual runs for B0(medium)/B1/B2/B3/B4; live flags logged; 58/58 tests pass.
  - Phase 3 partial: overlap 0.3 vs 0 A/B (preliminary; Whisper temp fallback noise); duplicate/repetition checks in live replays (no consecutive emitted near-dupes; outro loop caught; short-block repeat artifact noted); ear-review ground truth on 4 saved music-laden clips; B4 > B3 on live2 holdout speech retention with same 1 suspicious output.
  - Phase 4 partial: two live captures validated normal dubbing/0 real errors/0 overload drops; volume 50→100% handled; app restarted onto B4 at 17:33:42; B4 live session started 17:33:54 and ran continuous live dubbing (new log `OpenDub-v0.1.28-20261227-173354.log`); capture 3 ran 18:05:34–18:35:34 and finished cleanly (`recordings/debug-live3-20261227-1805/`); capture 4 started 18:42:21 for 1 h (`recordings/debug-live4-20261227-1841/`, capture PID 49232) with B4 log tail.
  - **Capture 3 final / checkpoint 2 (18:37):** `state=finished`, `stop_reason=duration`, elapsed 1800.02 s, audio 1799.72 s, ratio **0.9998**, 3 segments (600.0/600.01/599.71 s; 57,591,040 output bytes), peak 0.2667, **423 events**, `capture.err` empty. Event flags: `no_speech_gate=8`, `overlap_removed=6`, `repetition_collapsed=5`. Exact B4 medium sequence replay `sequence_B4_medium_live3_30m.json`: **203 chunks, 187 emitted, 16 empty, 8 retries used, 8 overlap removals, 4 repetition collapses**. Live 18:05:34–18:35:39: **186 emitted**, 16 no-speech skips (incl. 1 reject), 7 gate recoveries, 6 overlap removals, 5 repetition collapses; matches replay within ~1 chunk (boundary/decode nondeterminism).
  - **Capture 3 classification:** 16 replay empties = 1 rejected `Al-Fatiha` 2.6 s chunk + 1 retry-empty at 1301.8 s (VAD 1.15 s) + 14 low-speech skips (VAD 0–0.78 s, mostly the 18:28–18:31 program break); 0 duplicates/errors. Replay flagged one suspicious emitted sign-off at 1292.8–1301.8 s (“That's all for now. Thank you for watching and see you next time.”); live emitted the same at 18:27:17, followed by silence and a new program → treated as genuine sign-off, clip saved. Live-only `18:25:53` 36-loop collapse (“There is no murder, no murder,”) did **not** reproduce in replay at the same region; clip saved for ear review. Live after capture-3 end: `18:36:20` rejected a real-speech-sounding chunk (“Saudi Arabia broke up two bridges and even after the attacks that targeted the S…”, 2 segments dropped) — no audio (capture ended 18:35:34), new B4 false-negative residual.
  - **Review clips:** new `scripts/review_clips.py` extracts padded 25 s clips (10 s before / 15 s after) for every flagged/suspicious event with `manifest.json` + `README.txt`; saved 19 event clips + 2 replay-only collapse clips in untracked `recordings/live3-review-20261227/`. Key clips: `review-18-22-19-no-speech-gate.wav` (`Al-Fatiha`: VAD 2.32/2.62 s, RMS .0232; model probes vary widely: small “Thank you”/“Allah is the Greatest”, medium “Don't” .831/-.958, large “3.” .888/-.793; live/replay rejected as low-confidence — ambiguous short-speech candidate), `review-18-25-53-no-speech-gate-repetition-collapsed.wav` (36-loop live anomaly), `review-18-27-17-suspicious.wav` (real sign-off), plus all overlap/repetition/gate clips. Tests **60/60 pass**.
  - **B4 live result so far:** through 18:12 (564 log lines): **255 emitted**, 17 retries recovered, 1 retry rejected (the 18:00:41 case), 13 overlap removals, 0 duplicates, 0 errors/overload. The single skip at **18:00:41** (`no-speech gate hit … retry rejected (low_confidence) | “In the past, there have been explosions inside the fishing port.”`) was **user-confirmed real speech** discussing the Beirut port explosions → **false rejection / missing text under B4**. Logged as a residual false-negative case; B4 reduced but did not eliminate missing-text drops.
  - **Capture 3 status (18:11):** recording; elapsed 336 s, audio 336.04 s, ratio 0.9999, 1 open segment, 78 events (`no_speech_gate=3`, `overlap_removed=1`); ends 18:35:34.
  - **User reports during capture 4:** at **18:46:44** live output ended `…arrival of the new new new new new` despite a repetition-collapse log (1 repeated). Root cause found: `collapse_repeats` only collapsed single-word loops when the **entire** text was periodic; trailing single-word runs were missed. Fixed in `scripts/text_guard.py` with `_collapse_single_word_loops` (collapses same-word runs ≥4 anywhere, preserves short emphasis, preserves sentence punctuation) + unit tests; **61/61 pass**. Running OpenDub still has old code in memory — fix loads on next restart (do not restart while user is live). Also user reported a likely missed word across the **18:46:18→18:46:27** chunk boundary (`“…exposed to a Russian ship”` → `“to attack vehicles…”`); capture-4 segment 0 cannot be read until it closes at 18:52:21, so a review clip + exact replay are scheduled at 18:53:39.
  - **Active timed continuation automations:** `aut_2ba54f306001wHrjPXfRz6mCll` — capture-4 18:46 cases clip/repeat-fix check at 18:53:39; `aut_2ba33f988001x2rt8996pUPm4I` — Phase 4 continuation at 19:01:38; `aut_2ba5019a1001jbXy33fHvcc2EH` — capture-4 end analysis at 19:42:21. (Checkpoint 1 18:21 and capture-3 end 18:37 timers fired; old capture timers done; no stale ones active.)
  - **Checkpoint 1 (18:21:45):** capture-3 healthy: elapsed 970.12 s, audio 969.98 s, ratio 0.9999, 1 segment closed, current segment 2; 228 events with `no_speech_gate=5`, `overlap_removed=4`, `repetition_collapsed=3`, peak 0.2607, 31 MB output. B4 live log through 18:21:43 (702 lines): **320 emitted**, 19 retries recovered, 1 retry rejected + 1 no-speech skip (the 18:00:41 false rejection), 16 overlap removals, 6 repetition collapses, 0 duplicates, 0 errors/overload. No new rejects/errors since 18:05; all capture-3 gate hits recovered on retry.
  - **CPU `small int8` B4 validation (18:14–18:19):** 140 exact clips actual run file `results_B4_small_cpu_int8.json`: **0/8 non-speech false dubs**, **109/110 speech kept** (dev 63/64, holdout 46/46), mean F1 .4494, recall .4631, 3.12 s/clip (dev 2.98 s, holdout 3.34 s). Single empty speech clip `c0031` (dev): retry text “So, Allah has made his two days of honor for his partners. And He has warned his…” had 2 segments dropped as low-confidence under small CPU int8; real speech residual.
  - Phase 5: baseline registry maintained; B4 current. Installed copy synced with B4 code.
- **Still open (see per-phase execution logs below and earlier plan sections kept as historical):**
  - VAD parameter grid (`VadOptions`); CPU small `c0031` low-confidence false drop (real speech, retry 2 segments dropped). **VAD-scaled retry evidence checked (cached decodes, 140 clips × small/medium/large-v3): 0 accept changes** vs wall-duration scaling because retry text rejected by the confidence gate is empty/short; no code change (revisit only on a dataset with non-empty rejected retry text).
  - Deterministic-decode overlap A/B; tolerant overlap-prefix alignment; `is_near_duplicate` threshold/window ablation; short-block repetition loop refinement; genuine singing/chant false-positive protections.
  - Music/speech separation root cause; remaining quiet/noisy speech misses including B4 live false rejections at 18:00:41 (real Beirut-port-explosion speech, low-confidence dropped) and 18:36:20 (“Saudi Arabia broke up two bridges…”), plus ambiguous `18:22:19 Al-Fatiha` 2.6 s reject and CPU small `c0031`; controlled realtime-paced `DubEngine` backlog/`_GAP` test; non-English target (`transcribe`+MT), unlocked auto language, non-Arabic source; live B4 dub verification + Record output sidecars; second-stream/language external holdout; human audit of 22 disputed clips and saved review clips (`live3-review-20261227`: Al-Fatiha, 36-loop, sign-off, etc.).
- **Note on stale text below:** earlier “Still to verify / next refinements” and phase plan wording that names B2/B3 as current are retained as historical snapshots; use the baseline registry + execution logs + this snapshot for present status.

## Baseline registry

Each baseline is kept as a dated, named entry so a later one can be compared and chosen without erasing history. Do **not** overwrite old baseline rows; add a new ID (`B2`, …) with its exact settings, dataset, and results.

| ID | Date | Status | Settings | Validation dataset | Result summary | Code reference |
|---|---|---|---|---|---|---|
| **B0** | pre-2026-12-27 | Original baseline (kept for comparison) | No VAD filter; no confidence gate; empty first pass retries once with `no_speech_threshold=1.0`, accepts `>= 2` alnum chars; repetition collapse + last-3 duplicate guard | Captured 5 h Arabic→English clip set (below) | 0/8 flagged hallucination windows empty; 14/14 genuine kept on all tested variants | Pre-refinement commit `266737a` |
| **C1** | 2026-12-27 | Rejected candidate (not a baseline) | Added duration-scaled retry minimum + hardcoded English outro-phrase keys | Early captured probes | Rejected as stream-specific/brittle; phrase lists removed in B1 | `f2fe0fd` (superseded by `57b596e`) |
| **B1** | 2026-12-27 | Superseded baseline (kept for comparison) | Frozen per-model profiles: `small` floor `-1.35`, `medium`/`large-v3` floor `-1.07`; reject if `avg_logprob <= floor` or (`no_speech_prob >= 0.85` and `avg_logprob <= -0.9`); VAD + duration retry + fuzzy duplicate unchanged from original B1 definition | 22 fixed clips from capture `debug-20261227-0026` (14 genuine + 8 flagged windows; `H8` later found to contain real speech → 7 usable hallucination windows); later 140 exact clips | 22-clip: small 6/8 empty, 14/14 genuine; medium 7/8, 14/14; large-v3 6/8, 14/14; small CPU int8 6/8, 13/14. 140 exact clips CUDA: small 0/8 non-speech false dubs, 106/110 speech kept; medium 0/8, 102/110; large-v3 0/8, 106/110 | Frozen in `scripts/transcribe_policy.py` (`_B1_PROFILES`, commit `560c4b0`) |
| **B2** | 2026-12-27 | Superseded baseline (kept for comparison) | Same VAD normal+retry, duration-scaled retry rule, and fuzzy duplicate window as B1; explicit per-model confidence profiles: `small` (`no_speech_cut=0.90`, `logprob_cut=-0.9`, `logprob_floor=-1.52`), `medium` (`0.90`, `-1.0`, `-1.26`), `large-v3` (`0.90`, `-1.0`, `-1.25`); reject segment if `avg_logprob <= floor` or (`no_speech_prob >= no_speech_cut` and `avg_logprob <= logprob_cut`) | 140 exact clips from first 18,500 s of capture (dev 86 / holdout 54; manifest SHA-256 `2a0ba052...415122459`) + old 10 s H9 hard-case audit | Actual CUDA float16: small 0/8 non-speech false dubs, **109/110 speech non-empty**, mean F1 0.4497; medium 0/8, **110/110**, F1 0.6576; large-v3 0/8, **110/110**, F1 0.9969 (self-reference; use coverage); H9 old clip rejected by all three profiles. 40-min sequence replay still had 2 overlap/music hallucinations (`277.4 s`, `2005.3 s`) | `scripts/text_guard.py` (`WHISPER_CONFIDENCE_PROFILES`) + `scripts/transcribe_policy.py` (`_B2_PROFILES`, commit `a3d0719`) |
| **B3** | 2026-12-27 | Superseded baseline (kept for comparison) | Same per-model profiles/VAD/retry/duplicate settings as B2, plus **base-audio VAD speech precheck** (`min_speech_s=1.0`): compute Silero VAD speech seconds on the chunk audio **before** boundary-overlap prepend; skip transcription/retry when speech <1.0 s (fail open if VAD unavailable) | 140 exact clips + 1 h live capture (`debug-live-20261227-1536`) + 40-min sequence replay + 40-min live2 (`debug-live2-20261227-1649`) | 140 clips actual CUDA: same text metrics as B2 — small 0/8 false dubs, 109/110 speech; medium 0/8, 110/110; large-v3 0/8, 110/110. 40-min sequence replay: residual suspicious outputs **2 → 0**, retries 37→15; 1 h live replay: 361 emitted/38 empty/2 suspicious. Live2 40-min replay: 264 emitted, 3 empty, 1 suspicious (“Thank you for watching” at 411.7 s), 23 retries; live dropped several genuine low-confidence chunks (missing text) | `scripts/transcribe_policy.py` (`_B3` snapshot, commit `410109c`) |
| **B4** | 2026-12-27 | **Current default baseline** | B3 behavior (VAD filter, base-audio VAD precheck ≥1.0 s, retry rule, last-3 duplicate) with **looser per-model confidence floors** for margin on quiet/noisy foreground speech: `small` `no_speech_cut=0.90`, `logprob_cut=-0.9`, `logprob_floor=-1.65`; `medium` `0.90`, `-1.0`, `-1.40`; `large-v3` `0.90`, `-1.0`, `-1.35` | Same 140 exact clips + first-40-min sequence + full 1 h live capture replay + 02:42 window + 40-min live2 sequence holdout | **Actual 140-clip CUDA float16:** small 0/8 false dubs, **110/110 speech**, F1 0.4564; medium 0/8, **110/110**, F1 0.6576; large-v3 0/8, **110/110**, self-ref F1 0.9969 (timing noisy/non-comparable across runs). **CPU small int8 actual 140 clips:** 0/8 false dubs, **109/110 speech** (dev 63/64, holdout 46/46), F1 0.4494, recall 0.4631, 3.12 s/clip; only empty clip `c0031` (dev, genuine retry text dropped as low-confidence). First 40 min sequence: 243 emitted vs B3 242, recovered 383.9 s, 0 suspicious. Full 1 h live replay: 361/38/2 suspicious same as B3. 02:42 window: 43 emitted/2 duplicates/0 suspicious. **Live2 40-min holdout:** **266 emitted vs B3 264**, **1 empty vs B3 3**, recovered 328.7 s (“to help these children…”) and 2251.2 s (“The building that was demolished is a museum…”), same 1 suspicious output as B3 (411.7 s), retries 22 vs 23; B4 superior on current evidence | `scripts/text_guard.py` (`WHISPER_CONFIDENCE_PROFILES`) + `scripts/transcribe_policy.py` (`_B4`/active `B4`) |

**Changing or choosing a baseline:** update the explicit per-model profile in `WHISPER_CONFIDENCE_PROFILES` (`scripts/text_guard.py`) and any transcription/guard flags in `opendub.pyw`, run the fixed clip benchmark plus an expanded/held-out set, add a new registry row (and keep older rows/results), and mark which one is current. A future baseline only supersedes B1 if it matches/improves genuine-speech retention while suppressing more hallucinations without overfitting one stream.

## Overnight capture (baseline B1 dataset)
- Debug session: `D:\AI\Audio\Zen-Audio\recordings\debug-20261227-0026` (48 segments, 7 h 59 m; the last ~3 h are silence after the live page refreshed around 05:25; usable audio ~5 h).
- Tooling: `scripts/capture_stream.py` (segmented WAV + `events.jsonl` flags), `scripts/replay_capture.py` (list/slice clips).
- 22 fixed clips: 8 flagged hallucination windows + 14 genuine speech windows, including quiet/borderline cases.

## B1 settings in detail
- `vad_filter=True` on normal and retry transcription (Silero VAD via faster-whisper).
- Segment confidence gate (`accepted_transcript`): reject when `avg_logprob <= logprob_floor` or (`no_speech_prob >= no_speech_cut` and `avg_logprob <= logprob_cut`).
- **B4 current per-model profiles** in `WHISPER_CONFIDENCE_PROFILES` (`scripts/text_guard.py`), tuned independently (B1/B2/B3 snapshots frozen in `transcribe_policy.py`):
  - `small`: `no_speech_cut=0.90`, `logprob_cut=-0.9`, `logprob_floor=-1.65`
  - `medium`: `no_speech_cut=0.90`, `logprob_cut=-1.0`, `logprob_floor=-1.40`
  - `large-v3`: `no_speech_cut=0.90`, `logprob_cut=-1.0`, `logprob_floor=-1.35`
- No-speech retry requires duration-scaled text evidence (`>= max(3, min(16, round(1.2 * seconds)))` alphanumeric chars) and the same VAD/confidence checks.
- Generic fuzzy duplicate matching within the last 3 emitted chunks (`is_near_duplicate`, threshold 0.86).
- Unit tests: 41 tests pass (`python -m unittest discover -s tests -v`).

## Cross-model benchmark for B1 vs B0 (22 fixed captured clips)

B0 = original Whisper call + forced retry; B1 = VAD filter + confidence gate + retry check. CUDA = `float16`.

| Model / device | Hallucination windows empty (B0 → B1) | Genuine kept (B0 → B1) | Avg per clip (B0 → B1) |
|---|---|---|---|
| small / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.67 → **0.41 s** |
| medium / CUDA | 0/8 → **7/8** | 14/14 → **14/14** | 0.30 → **0.39 s** |
| large-v3 / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.77 → **0.39 s** |
| small / CPU `int8` | 0/8 → **6/8** | 14/14 → **13/14** | 3.62 → **3.09 s** |

- `H8` is likely mislabeled: all variants return coherent speech about an airport, so that extracted window includes real speech. Excluding it, B1 suppresses **6/7** for small/large (H1 leaves short “No”) and **7/7** for medium.
- small CPU `int8` dropped one genuine clip (`G07`: `no_speech_prob=0.885`, `avg_logprob=-0.965`, rejected by the `0.85/-0.9` rule).
- Tested variants: 3 CUDA float16 model sizes on 22 clips each; 1 CPU int8 variant (`small` only, by design); no other quants or larger sweeps yet.

## Still to verify / next refinements
- Live test after restarting OpenDub with B2 and the Record output button.
- Larger/held-out clip set and a different stream/language before calling B2 a final sweet spot (H9/c0036 edges show confidence-threshold margins are small).
- CPU path stays `small` int8 only (medium/large CPU not planned); re-check B2 small CPU thresholds separately (GPU/CPU logprobs differ).
- Expand labeled clips from the 5 h capture and add harder VAD-positive non-speech/music clips; current 8 non-speech clips are all VAD-empty and in dev only. Record any new baseline as B3+ in the registry.

## Master refinement plan (2026-12-27)

### Review findings driving the plan
- **Retry runs even when VAD finds no speech.** Any empty first result triggers a forced retry with `no_speech_threshold=1.0`, including VAD-empty chunks; logs call both cases "no-speech gate hit". This forces hallucinations on non-speech and relies on post-filters to catch them.
- **Overlap audio and transcript can desync.** Tail audio is seeded before a chunk is accepted; on skip/error paths the transcript anchor is cleared while tail audio can still be prepended to the next chunk. `prev_chunk_text` is also set before MT/TTS success.
- **`recent` duplicate state is incomplete across gaps.** `_GAP` clears overlap state but not `recent`; chunk skips/errors interact with update-after-TTS bookkeeping.
- **Segment scores may be window-level.** Probes showed repeated identical `no_speech_prob`/`avg_logprob` across segments in one decode; per-segment drop semantics must be verified, not assumed.
- **Current benchmark is approximate and narrow.** Clip cuts came from log clocks (H8 was mislabeled); “genuine kept” scored non-empty rather than correct text; the harness bypassed real chunker/overlap/ramp/dedupe; 22 clips from one 5 h Arabic→English stream are good for sanity checks, not sweet-spot proof.
- **Variables changed together.** VAD + confidence gate + retry minimum + fuzzy dedupe were adopted in one step; attribution needs ablations.

### Guiding rules
- Root-cause fixes, no phrase/keyword lists.
- Independent profiles per model (`small`, `medium`, `large-v3`); CPU path stays `small` `int8` only. Add CPU/quant sub-profiles only if results justify them.
- Tune on a dev split; confirm once on untouched time-block holdout; never promote on test-set luck.
- Every baseline = versioned policy + dataset manifest hash + commit + full metrics; never overwrite old rows.
- No release/tag/asset work; normal `dev` → `main` commits and installed sync only.

### Phase 0 — Single-source policy + state-bug fixes (done 2026-12-27)
- Added `scripts/transcribe_policy.py`: immutable `WhisperPolicy` baselines `B0` (legacy calls/retry, no VAD/confidence gate) and `B1` (VAD + per-model confidence + duration-scaled retry), one `transcribe_with_policy()` returning structured `TranscribeResult` (raw/filtered text, segments, retry status, drops, info, language callback), plus explicit per-policy `confidence_profiles` override support for future baselines.
- `opendub.pyw` worker now calls `transcribe_with_policy()`; auto-language update timing is preserved via `on_first_info`; removed duplicate embedded transcription/retry code (`accepted_transcript`, retry logging, etc.).
- Added atomic `OverlapState` in `scripts/chunker.py`: `(tail_audio, tail_source_text)` pair; only max-cut chunks that survive text guards commit overlap; skipped/no-speech/error chunks cannot leak unanchored tail audio; `_GAP` clears both overlap state and `recent`. Duplicate history remains explicitly tied to TTS-success emission (last emitted source chunks) and now resets on gaps.
- Validation: 50/50 unit tests pass (`tests/test_transcribe_policy.py` covers B0/B1 call parity, per-model confidence, retry rejections, callback; `tests/test_chunker.py` adds `OverlapState` pairing/clear tests). B1 transcription thresholds unchanged; worker wiring changes require restart/live verification later.
- Exit gate met for offline/unit scope; live worker/GUI smoke pending with Phase 4 live test.

### Phase 1 — Exact-pipeline replay harness + trustworthy dataset
- Add universal `scripts/replay_pipeline.py` CLI (`--capture-dir`, `--manifest`, `--policy`, `--model`, `--device`, `--compute-type`, `--out`, `--trace-jsonl`), no workstation paths.
- Feed captured audio through the real chunker/overlap/ramp and transcription policy + guards; TTS stubbed for fast text-only runs. Extract exact chunk audio so labels cannot be misaligned.
- Build stratified set from the 5 h capture (~150–200 exact chunks): non-speech/music, clean speech, quiet/dialect/fast speech, noisy speech, overlap boundaries, genuine repeated phrases, and event-flagged windows.
- Split by contiguous time blocks (≈60% dev, ≈40% untouched holdout); never split overlapping/adjacent chunks across sets.
- Conservative automatic labels: non-speech from low VAD speech presence; clear speech from high VAD presence + cross-model transcript agreement; disputed clips quarantined in an audit pool (optional local HTML/audio review page, never guess labels).
- Metrics: non-speech false-dub rate, speech token recall/F1 + WER/CER + missed-chunk rate against reference, hallucinated insertion rate, genuine-repeat false-skip rate, end-to-end duplication/repetition, latency; paired per-clip differences + bootstrap CIs.
- Store audio/labels/decodes under untracked `recordings/refinement-bench/`; commit only universal harness/tests and aggregate metrics/hashes.

### Phase 2 — Speech-aware VAD/retry + cached per-model sweeps
- Separate why first pass was empty: VAD found no speech (do not force gate open) vs VAD found speech but Whisper skipped it (retry with VAD + relaxed gate). Scale retry evidence by VAD speech duration, not wall duration; test `min_speech_s` and retry thresholds.
- Cache raw decode segments per `(model variant, decode config)`; confidence/retry threshold sweeps then run in pure Python in milliseconds without GPU re-transcription.
- Variants: CUDA `float16` small/medium/large-v3 independently; CPU `int8` small independently. Coarse-to-fine/successive-halving grids for VAD params (`threshold`, `min_silence_duration_ms`, `min_speech_duration_ms`, `speech_pad_ms` — verify installed `VadOptions` names first), confidence cuts, and retry evidence scaling.
- Per-model sweet-spot selection: satisfy strict speech-retention budget on dev; minimize non-speech false dubs + insertion/hallucination + duplicate errors; choose center of a stable plateau within noise, not an isolated maximum.
- Evaluate once on holdout; promote per-model B2 only if hallucination metrics improve while speech retention meets budget; otherwise keep B1 and record rejected candidate.

### Phase 3 — Overlap, duplicate, repetition refinements (ablated one at a time)
- Verify Phase 0 overlap pairing fix; consider tolerant token-edit overlap alignment for 1-word ASR variation while protecting genuine new words.
- Compare `is_near_duplicate` variants (stricter threshold, token edit similarity, time-bounded history, overlap-aware rules) on both hallucinated repeats and genuine repeated-speech clips.
- Test `collapse_repeats` against real loop cases, emphasis controls, and non-English scripts; include only components that earn their place in ablation; record combined winner as B3 only if justified.

### Phase 4 — Realtime-paced, language/task, and live verification
- Realtime-paced replay with real `DubEngine` worker, captured audio on wall clock, fake TTS with realistic measured latency; verify backlog, stale drops, `_GAP`, overlap reset, CPU VAD throughput.
- Check non-English target path (`task="transcribe"` + MT), `lang="auto"` locked/unlocked, and a non-Arabic source sample.
- Live run after user restarts OpenDub: 1–2 h session with optional debug capture; compare per-hour event flags and inspect remaining flags; verify Record output WAV + JSON/SRT/VTT.

### Phase 5 — Baseline registry & governance
- Append (never overwrite) each candidate baseline with ID/status, exact policy JSON + per-model profiles, code commit, dataset manifest version/SHA-256, dev/holdout metrics with CIs, worst-regression clips, latency, verdict and reason.
- Keep audio/labels/caches local/untracked; tracked docs hold aggregate results and hashes only. Release/tag actions remain behind the ask-first rule.

### Autonomous vs user touchpoints
- Autonomous: Phase 0–4 offline work (policy/harness/tests/dataset auto-labels/sweeps/ablations/replay).
- User only: restart OpenDub for live test (do not kill running instance); optional 10–15 min disputed-clip review; optional second-stream capture for external generalization holdout.

## Phase 1 execution log (2026-12-27)

- Added `scripts/replay_pipeline.py` with `build` / `label` / `run` subcommands:
  - `build`: streams a `capture_stream.py` session through the real `_VadChunker` + worker merge/idle-flush semantics, extracts exact merged chunk audio (no log-clock estimates), tags flagged chunks by nearest event, stratifies selection, and writes manifest + WAVs with SHA-256s.
  - `label`: independent Silero VAD speech duration + conservative cross-model consensus (reference `large-v3`; speech requires VAD ≥0.55 s and at least one of `medium`/`small` agreeing with max stopword-filtered token F1 ≥0.45; otherwise `disputed`). Supports `--reuse-outputs` to reapply label rules from stored model outputs without GPU inference.
  - `run`: runs a versioned `WhisperPolicy` (B0/B1/...) + optional repetition collapse over manifest clips and reports per-label/per-split metrics.
- Built local untracked benchmark dataset in installed copy `recordings/refinement-bench-20261227/` (first 18,500 s of capture, 140 exact clips, 57 flag-tagged):
  - Manifest SHA-256: `2a0ba052fb315807dbe9d237e3c4d99522ea42f0cd4e947422d65ad415122459`.
  - Time-block split cutoff 10,737.6 s: dev 86 clips (64 speech, 14 disputed, 8 non-speech); holdout 54 clips (46 speech, 8 disputed, 0 non-speech).
  - Auto-label counts overall: 110 speech, 22 disputed, 8 non-speech. Label rule originally required all three models to agree; changed to reference + at least one agreeing model because `small` diverged on many valid translations (82 disputed → 22 disputed after `--reuse-outputs`).
  - Limitation: all 8 non-speech clips come from 00:30–01:05 (music/outro regions) and land in dev; there are no holdout non-speech clips yet. Holdout non-speech needs an external/different-stream set or manual non-speech windows.
- Preliminary exact-chunk `medium` CUDA `float16` B0 vs B1 results (140 clips):
  - B0: non-speech false-dubs **8/8 (100%)**, speech non-empty **110/110**, speech empty 0, mean speech ref F1 **0.6555**, mean elapsed **0.353 s/clip**.
  - B1: non-speech false-dubs **0/8 (0%)**, speech non-empty **102/110**, speech empty **8/110 (7.3%)**, mean speech ref F1 **0.6214**, mean elapsed **0.405 s/clip**.
  - Dev speech: B0 F1 0.6628, empty 0/64; B1 F1 0.6256, empty 5/64. Holdout speech: B0 F1 0.6454, empty 0/46; B1 F1 0.6156, empty 3/46.
  - Interpretation so far: B1 removes music/outro false dubs but drops ~7% of auto-labeled speech (likely VAD/confidence gate over-filtering); Phase 2 must inspect the 8 dropped speech clips and tune per-model VAD/retry/confidence settings against both non-speech false dubs and speech recall. References are large-v3 translations (token F1 is approximate, not human reference).
- Tests: **57/57 pass**; temp GPU benchmark files are stored untracked under installed copy `recordings/refinement-bench-20261227/` (results JSONs `results_B0_medium.json`, `results_B1_medium.json`).

## Phase 2 execution log (2026-12-27)

- Added `cache` subcommand to `scripts/replay_pipeline.py`: caches raw first-pass + forced-retry segment payloads per clip (`refinement-bench/decodes/decodes_<model>_<device>_<compute>.json`); confidence threshold sweeps then run in pure Python.
- Cached 140 clips for `small`, `medium`, `large-v3` CUDA `float16`; simulation matched actual B1 `medium` output on all 140 clips.
- Inspected the 8 speech clips B1 `medium` dropped: all were quiet/retry cases where VAD found speech but first-pass gate/retry confidence got rejected (`c0008`, `c0014`, `c0027`, `c0064`, `c0075`, `c0089`, `c0110`, `c0115`). Six clearly contained real speech; `c0064`/`c0110` are short low-energy clips still in the auto-labeled speech set.
- Key ablation finding: all 8 non-speech clips produced **empty segments under VAD filtering for every model**; VAD-only matched B2 exactly on the 140 clips. On this dataset the confidence gate is a safety net for future VAD-positive hallucinations, not the source of the current non-speech suppression. B1's confidence thresholds only hurt speech recall.
- Hard-case audit (old 10 s H9 window around 02:42:45, VAD speech 8.8 s): all three models hallucinated under VAD — small `0.506 / -1.558` (“This is an example…”), medium `0.75 / -1.296` (thank-you loop), large-v3 `0.744 / -1.333` (“happy to be part of…”). B2 floors `-1.52 / -1.26 / -1.25` reject all three.
- Actual 140-clip benchmark (`replay_pipeline run`, CUDA `float16`, split dev 86 / holdout 54):

| Model | Policy | Non-speech false dubs | Speech non-empty | Mean F1 (0 for empty) | Mean recall | Avg s/clip |
|---|---|---:|---:|---:|---:|---:|
| small | B1 | 0/8 | 106/110 (96.4%) | 0.4423 | 0.4534 | 0.386 |
| small | **B2** | **0/8** | **109/110 (99.1%)** | **0.4497** | **0.4606** | 0.395 |
| medium | B0 | 8/8 (100%) | 110/110 | 0.6555 | 0.6604 | 0.353 |
| medium | B1 | 0/8 | 102/110 (92.7%) | 0.6214 | 0.6285 | 0.405 |
| medium | **B2** | **0/8** | **110/110 (100%)** | **0.6576** | **0.6627** | 0.280 |
| large-v3 | B1 | 0/8 | 106/110 (96.4%) | 0.9605 | 0.9580 | 0.488 |
| large-v3 | **B2** | **0/8** | **110/110 (100%)** | **0.9969*** | **0.9944** | 0.518 |

`*` Large-v3 references in this dataset are its own `translate` outputs, so large-v3 F1 is self-reference-only; treat coverage/missed rate as the meaningful large-v3 comparison.
- Holdout B2: all 46/46 speech clips kept on all three models; no holdout non-speech clips exist yet (limitation).
- Residual: B2 `small` dropped `c0036` in the actual run (1/110) while the cache had accepted it — Whisper temperature-fallback made `c0036`'s `avg_logprob` jitter from -1.483 to -1.58/-1.596 around the -1.52 floor. H9 small is -1.558, so no clean linear threshold retains `c0036` and rejects H9; kept safer rejection of H9. `c0064`/`c0110` are auto-labeled speech but may be borderline/hallucination-prone; confirm with human listening if desired.
- No speech-aware retry precheck (skip retry when VAD speech duration is zero) was added yet; it does not change text on this dataset (all non-speech VAD-empty in both passes) and is deferred to reduce latency on CPU/non-speech chunks in a later candidate.
- Tests: **58/58 pass**; B3 active (`ACTIVE_BASELINE = "B3"`), B0/B1/B2 frozen in `scripts/transcribe_policy.py`. Actual result JSONs saved untracked: `results_B1_{small,medium,large-v3}.json`, `results_B2_{small,medium,large-v3}.json`, `results_B3_{small,medium,large-v3}.json`, `results_B0_medium.json`.

## Phase 3 execution log (2026-12-27)

- Added `run_sequence` / `sequence` CLI to `scripts/replay_pipeline.py`: replays consecutive merged chunks through a policy with the real `OverlapState`, repeated-text collapse, overlap-prefix removal, and last-3 duplicate guard (TTS stubbed), recording statuses/logs/timings.
- Baseline sequence replay of first 40 min (B2 `medium`, 269 chunks): 244 emitted, 25 empty, 37 retry_used, 10 overlap_removed, 3 repetition_collapsed, 0 duplicate_skipped. Old log for same window had 21 `no_speech_gate`, 13 `overlap_removed`, 13 `duplicate_skipped`, 5 `repetition_collapsed`, 1 `overlap_only_skipped`; diagnostic boilerplate outputs dropped from **32** old lines to **2** B2 lines.
- Residual B2 sequence hallucinations found and root-caused:
  - `277.44 s`: non-speech base chunk (`VAD 0.0 s`) got 0.3 s overlap tail from previous max-cut chunk; combined audio VAD 0.752 s → medium hallucinated “Thank you for watching.” (`ns 0.817`, `lp -0.985`), small accepted “Thank you very much.”; large rejected. This explains per-clip manifest missing it (manifest clips exclude overlap prepend).
  - `2005.28 s`: own chunk VAD 0.864 s; music hallucination across models (medium `0.887/-0.961`, small retry `0.829/-1.136`, large first `0.845/-0.922`) accepted by B2 thresholds.
  - Both chunks are well below the lowest VAD speech duration of labeled speech clips (minimum **1.928 s**, 10th percentile 2.22 s; non-speech all 0.0 s).
- B3 adds base-audio VAD precheck `min_speech_s=1.0` before overlap prepend/transcription; B3 sequence replay (same 269 chunks): **0 suspicious leftover outputs**, `277.44 s` and `2005.28 s` both skipped as low-speech; emitted 244→242, empty 25→27, retries **37→15**, overlap_removed 10→8, repetition_collapsed 3→4, avg elapsed 0.408→0.437 s/chunk (+≈29 ms VAD precheck). 25 chunks skipped by low-VAD precheck.
- Manifest B3 actual CUDA results confirm text parity with B2: small 0/8 false dubs, 109/110 speech; medium 0/8, 110/110; large-v3 0/8, 110/110; F1 same as B2. H9 hard-case still rejected.
- Still open from sequence review:
  - Isolated empty chunks at 383.9 s and 1699.9 s had plausible retry text rejected by low confidence (“and we will talk about the media space…” / “In the midst of developments…”); review in a future human/labeled pass — likely quiet genuine speech misses from B2 thresholds.
  - Overlap tolerant alignment (`strip_overlap_prefix`), near-duplicate threshold/window ablations, and `collapse_repeats` edge tests are not changed yet; sequence replay shows overlap removals working on 10/10 applicable B2 chunks (8/8 B3) with no duplicate_skipped in window.
  - VAD precheck trade-off: 1.0 s threshold is below all labeled speech (≥1.93 s) but could skip very short real interjections in future streams; validate on external stream before finalizing.
- Extra B3 sequence validation after promoting B3:
  - First 40 min (269 chunks): small/medium/large all had **0 suspicious boilerplate outputs** (small 244 emitted/25 empty/56 retries/15 repetition collapses; medium 242/27/15/4; large-v3 244/25/5/3).
  - Later 30-min window (offset 10760–12560 s, medium): 203 chunks, 200 emitted, 3 empty (2 low-VAD skips), 0 suspicious outputs, 0 duplicate skips, 10 overlap removals, 9 retries, 3 repetition collapses.
  - 02:42 outro/ad-break window (offset 8100–8500 s, medium): 45 chunks, 43 emitted, 2 duplicate skips (the H9 “This is the end…” loop variants caught by duplicate history), 3 overlap removals, 0 suspicious regex hits. One residual “Thank you very much.” was emitted at 8205.7 s (short 2.8 s chunk, likely music/outro; auto-label had marked it speech because all models produced thank-you text — human review or an audio/music detector needed).
  - Root-cause note on quiet-speech misses: 383.86 s and 1699.92 s are genuine speech (base VAD 9.0/6.2 s) but dropped in B3 sequence because prepended overlap lowered confidence: 383.86 base medium retry `0.722/-1.240` passes, combined `0.643/-1.347` fails floor −1.26; 1699.92 base `0.542/-1.037` passes, combined `0.745/-1.529` fails. A base-audio fallback retry could recover them, but exact H9 chunk (`8220.3 s`) base still hallucinates “Thank you very much…” at `0.84/-1.13`, so a naive fallback risks accepting outro hallucinations — needs audio/music discrimination or more holdout evidence before changing.
- OpenDub was restarted onto the synced B3 build for live use; tests: 58/58 pass; sequence/result JSONs stored untracked under `recordings/refinement-bench-20261227/`.

## Live validation log — 2026-12-27 15:37 onward (B3, medium, live FreeTube stream)

- OpenDub live-dub session: log `OpenDub-v0.1.28-20261227-153545.log`; captured FreeTube PID `33704` (process loopback audio) with `capture_stream.py` into untracked `recordings/debug-live-20261227-1536/` starting 15:37:04, duration limit 1 h, log tail enabled.
- At 15:53 checkpoint (≈16 min): capture `state=recording`, elapsed 960 s, audio 959.98 s, ratio **0.9999**, 1 segment rotated, 225 events; event counts: `repetition_collapsed=4`, `no_speech_gate=4`, `overlap_removed=1`, `duplicate_skipped=1`. At 15:54:50: 250 events, `no_speech_gate=6`; normal news translation continued smoothly with `whisper medium` preloaded + warm in 8.8 s, real-time chunking every ~9 s.
- Live anomalies to analyze exactly once capture segments close:
  - 15:50:56 output contained repeated clause “…including the inspection of the ship of a permanent hospital, including the inspection of a permanent hospital,” after a `repetition collapsed (1 repeated)` log; approximate clip probe (`821–830 s`) gave different text, so exact chunk extraction needed.
  - 15:51:11 output “Thank you for watching and see you next time” on a music/jingle segment (approx high-VAD 2.99 s, Whisper first `ns=0.292 / lp=-0.645` confident; VAD precheck passes; not suppressed by current confidence rules).
  - 15:51:40 output “Al-Jalal, Al-Jamal, Al-Salaam, Al-Baha'a, Al-Ruba” on a likely chant/music segment (approx VAD 7.19 s, Whisper `ns=0.895 / lp=-0.462`; just below `no_speech_cut=0.90` and high lp so passes; VAD misclassifies non-news music as speech). This may also be real sung/recited content rather than pure noise — human listening/audit needed.
  - Stream resumed normal speech around 15:53:37 after an interstitial break; B3 continued translating.
- **Overlap A/B ablation (first 40 min B3 `medium`, overlap 0.3 s vs 0.0 s):**
  - Same summary counts: 269 chunks, 242 emitted, 27 empty, 15 retries, 4 repetition collapses in both; `overlap_removed=8` (0.3) vs 0.
  - Remaining consecutive boundary repeats after guards: **1** in both (0.3: “some” at 1313.4 s; 0: “the” at 2247.8 s) — no measured reduction in leftover boundary repeats from overlap.
  - Overlap 0.0 recovered both real quiet-speech chunks (`383.86 s`: base-confidence medium retry `0.722/-1.240` passes; with overlap lowered to `0.643/-1.347` and dropped; `1699.92 s`: base `0.542/-1.037` passes; with overlap `0.745/-1.529` dropped).
  - Overlap 0.3 previously induced hallucination on `277.44 s` (base VAD 0.0, combined 0.752) before B3; with B3 precheck both overlaps skip it.
  - Preliminary conclusion: overlap's benefit is **unproven** on current evidence; costs observed (confidence drops, overlap-induced hallucination risk). Keep default 0.3 for now (user-facing option) but consider overlap-off candidate for B4 after exact live and second-stream validation.
- Timer/automation: 15-minute checkpoints active until ~18:08; live capture scheduled to stop after 1 h (≈16:37).
- Checkpoint 2 (16:08, ≈31 min): capture healthy — elapsed 1,860 s, audio 1,860 s, ratio 0.9999, 3 segments closed + current segment 4, 441 log events; `emitted=170`, `no speech detected=39`, **0 errors / 0 overload-stale drops**. Flags: `repetition_collapsed=6`, `no_speech_gate=9`, `overlap_removed=3`, `duplicate_skipped=1`. Stream normal speech continued (interviews/diplomacy segment); user confirmed the 15:54:51–15:56:39 skips were genuinely non-speech.
- Exact closed-chunk VAD around the 15:51 interstitial: `836.5–845.5` VAD 3.54 s → B3 emitted outro text; `845.5–854.5` VAD 0 → skip; `856.1–865.1` VAD 0 → skip; `865.1–874.1` VAD 7.35 s → B3 emitted “Al-Jalal…” chant-like text; `874.1–883.1` VAD 2.37 s → “and life”; `883.1–892.1` VAD 0.93 s → skipped by B3 precheck. Thus singing/music can be classified as VAD speech and pass confidence on this stream; current text-only guards cannot distinguish it from real speech.
- Overlap A/B caveat: Whisper default temperature fallback made 212/242 chunk texts differ between overlap runs, so boundary-repeat counts are noisy; interpret overlap result as preliminary. A deterministic-decode (`temperature=0`) A/B is needed for a clean verdict.
- Checkpoint 3 (16:23, ≈46 min): capture healthy — 2,760 s elapsed / 2,759.5 s audio, ratio 0.9998, 4 segments closed, 638 events; 0 errors / 0 overload drops. Flags: `repetition_collapsed=7`, `no_speech_gate=10`, `overlap_removed=4`, `duplicate_skipped=1`. User raised player volume ~50%→100%; capture `total_peak` rose 0.096→0.2585, no clipping, adaptive VAD/chunking stayed steady (~9 s chunks, normal TTS timings). New flags since 16:08: `overlap_removed` 16:09:09 (“in the”), `repetition_collapsed` 16:14:18 (1 repeated), `no_speech_gate` recovered 16:16:51. Live speech content remained coherent; next checkpoint (~16:38) is just after the 1 h capture ends and will run the full exact replay analysis.
- **Live capture final (16:37:04, 1 h):** `state=finished`, `stop_reason=duration`, elapsed 3,600.0 s, audio **3,597.86 s**, ratio **0.9994**, padded 0.0, 6 closed segments WAV (115,131,520 bytes), peak 0.2585. OpenDub log had **0 real errors / 0 overload drops** (3 regex matches were transcript words “failed/failure”). 840 events, 360 emitted, 39 non-speech skips; flags: `repetition_collapsed=12`, `no_speech_gate=16`, `overlap_removed=9`, `duplicate_skipped=1`.
- **Full exact replay of the live capture** (`sequence_B3_medium_live_1h.json`, B3 `medium` CUDA float16, 400 chunks): 361 emitted, 38 empty (35 low-VAD precheck skips + 3 confidence/empty chunks: 311.6 s and 528.1 s both passes empty; 910.1 s retry “My homeland” rejected `too_short`), 1 duplicate skipped (“Thank you for watching!” at 928.1 s), 16 overlap removals, 9 repetition collapses, 19 retries. Emitted/empty closely match live log (361/38 vs live 360/39).
  - Residual suspicious outputs in replay: **2** — `836.5 s` “Thank you for watching and see you next time” (real live interstitial; same output live at 15:51:11) and `1326.5 s` “Thank you for watching!” (replay-only: live skipped that 15:59:11 chunk as no speech; Whisper temperature-fallback nondeterminism).
  - No consecutive near-duplicate emitted outputs at ≥0.68 similarity. 24 emitted chunks contain internal 4-word repeats, mostly genuine phrasing (e.g. Alhamdulillah, repeated names); one obvious short-block artifact at `1353.5 s` (“between cars and cars and cars and cars”) was only partially collapsed because `_collapse_phrase_loops` has `min_words=4` — candidate future repetition refinement, not changed yet.
  - Quiet-speech misses in earlier synthetic sequence replay (383.9/1699.9 s) did not recur in the live capture replay; overlap A/B remains inconclusive under nondeterminism.
  - **Live conclusion:** B3 is stable and accurate on continuous live news/interview speech over 1 h (0 errors/drops, 99.7% chunk capture ratio), removes the earlier outro loops via duplicate/history and low-VAD checks, and has rare residual suspicious outputs (1 in live, 2 in replay). Music/singing detection remains the main open root-cause gap; overlap benefit remains unproven.

### Ear-review ground truth of saved clips (user listen, ~16:54)
Saved clips in untracked `recordings/live-review-20261227/`. User verdicts:
- **01 `830–850 s`:** actual spoken broadcast sign-off (“Operation of the U.S. Navy air station. We have come to the end of this broadcast. Thank you for listening, and goodbye.”). **Not a hallucination** — B3 correctly passed virtual-speech/outro content; its English dub (“Thank you for watching and see you next time”) was only an incomplete/paraphrased translation. Corrects earlier assumption that this was a false dub.
- **02 `1320–1340 s`:** actual speech about Khanty-Mansiysk/Russian region (“Khanty-Mansiysk is one of Russia's 89 regions and one of its coldest.”). Live run skipped its 7.2 s chunk as no-speech (real **missing text**); replay run produced “Thank you for watching!” — a **replay hallucination on real speech**. Same audio spans genuine-speech/hallucination outcomes across runs; VAD/confidence alone cannot tell truth.
- **03 `858–886 s`:** actual **singing** with natural repetition; user calls suspicion a **false positive**. Repetition/duplicate guards must not over-suppress genuine songs/poems; `collapse_repeats` did not remove the sung lines here, but risk exists.
- **04 `920–945 s`:** actual speech/poem (“The youth will not tire of wanting to be independent… We don't want to, we don't want to—all of us, love and humanization…”). The live duplicate skip at 928.1 s (“Thank you for watching!”) **was a correct hallucination suppression**.
- **Music/effects context (user clarification):** all four review windows were music-laden: 01 has music in its second half; 02 has music throughout; 03 has background music + effects throughout; 04 has music throughout. These are not clean-speech test cases: VAD/confidence instability is expected on speech-over-music and singing; keep vs drop depends on whether intelligible foreground speech is present, so simple VAD/confidence thresholds cannot solve this class — speech/music separation (or better audio source handling) is the relevant root-cause direction. Do not overfit thresholds to these clips.

### Capture 2 (16:45:28 onward) — missing-text report follow-up
- Started `recordings/debug-live2-20261227-1649/` on same FreeTube PID `33704`, duration 2,400 s (ends ≈17:25), log tail attached; segment 0 closed at 16:55:28.
- User reported missing text in 16:44 log (`…saved from their` → `in the shadow…` → `and how to deal…`); capture 1 had ended at 16:37, so that audio was unavailable. Log showed all six chunks emitted normally (no skip/overlap/repeat flags): likely chunk-boundary ASR/translation truncation/paraphrase, not guard rejection.
- At 16:53 checkpoint capture 2 healthy: 458 s audio/elapsed ratio 0.997, 119 events; 3 `no_speech_gate` rejects with plausible real speech retries: 16:50:41 “They are taking advantage of the situation in this area.”; 16:51:36 “and the safety of the cars in order to be able to use them in the first place.”; 16:52:29 “when the land was destroyed.” All three were rejected as low-confidence and skipped (real missing-text risk). 16:50:20 chunk collapsed 36 repeated loop to only “how to control the situation, how” (truncated content).
- Closed-segment approximate probes around those offsets gave different transcripts due chunk-phase/overlap alignment; exact chunk audio requires log-timed extraction/alignment. Key actionable finding: B3 confidence gate still creates real false-negative speech drops on live field/noisy speech; cannot loosen blindly because clip 02 replay hallucination shows same regime can hallucinate.
- **Capture 2 final (17:25:28):** `state=finished`, `stop_reason=duration`, elapsed 2,400 s, audio 2,398.71 s, ratio 0.9995, 4 segments (76,758,720 bytes), peak 0.2594, 583 events, 0 errors/overload drops? Flags: `no_speech_gate=29`, `overlap_removed=8`, `repetition_collapsed=6`, `duplicate_skipped=0`.
- **17:05:21 rejected chunk exact probe:** log raw text “The construction of these buildings is in accordance with some of the rules…” matched the base 9.0 s window at capture-2 offset `1183.44–1192.44 s`: medium retry `ns=0.775 / lp=-1.187`; with 0.3 s overlap `ns=0.81 / lp=-1.20`. Both pass B3 medium thresholds (-1.26) in offline re-decode, so the live reject came from live decode/overlap variance at a thin margin. This motivated B4’s looser floors.
- **More capture-2 low-confidence skips with plausible real speech:** 16:50:41 “They are taking advantage…”, 16:51:36 “and the safety of the cars…”, 16:52:29 “when the land was destroyed.”, 17:22:49 “The number of injured people in the area is still low…”. Also 16:50:20 repetition collapsed 36 loops to “how to control the situation, how”. User reported missing text at 17:13:43 (“Firstly, some of the…” cut mid-sentence) — an emitted chunk boundary truncation/paraphrase, not a skip.
- **B4 promotion validation (2026-12-27):** looser per-model floors (small -1.65, medium -1.40, large-v3 -1.35; same VAD precheck/retry/cut rules). Cached manifest: 0/8 false dubs and 110/110 speech for all 3 models; F1 unchanged. Sequence checks: first 40 min emitted 243 vs B3 242 (recovered 383.9 s; 0 suspicious); full 1 h live replay 361/38/2 suspicious same as B3; 02:42 window 43 emitted/2 duplicates/0 suspicious; **live2 40 min holdout: B4 266 emitted vs B3 264, empty 1 vs 3, same 1 suspicious output (411.7 s), retries 22 vs 23; newly recovered 328.7 s (“to help these children…”) and 2251.2 s (“The building that was demolished is a museum…”).** B4 now active; tests 58/58 pass; code committed; running OpenDub still on B3 until sync + restart.

## Checkpoint 2 — capture 3 final analysis (2026-12-27 18:37–18:45)

### Capture 3 final health
- Dir: `recordings/debug-live3-20261227-1805/`; target FreeTube PID 33704; B4 log tail.
- `state=finished`, `stop_reason=duration`, started 18:05:34, ended 18:35:34; elapsed 1800.02 s, audio 1799.72 s, ratio 0.9998, padded 0, peak 0.2667, 3 segments (600.0 / 600.01 / 599.71 s; 57,591,040 output bytes), `capture.err` empty, 423 events.
- Event flags: `no_speech_gate=8` (7 recovered, 1 rejected `Al-Fatiha` at 18:22:19), `overlap_removed=6`, `repetition_collapsed=5` (including 36-loop at 18:25:53), duplicates 0, errors 0.

### B4 live vs exact sequence replay (capture-3 window)
- Live window 18:05:34–18:35:39 (424 log lines): 186 emitted, 16 no-speech skips (including the Al-Fatiha low-confidence reject), 7 gate recoveries, 6 overlap removals, 5 repetition collapses, 0 duplicates, 0 errors.
- Replay result file: `recordings/refinement-bench-20261227/sequence_B4_medium_live3_30m.json` (`policy=B4`, medium, CUDA float16): 203 chunks, 187 emitted, 16 empty, 8 retries used, 8 overlap removals, 4 repetition collapses. Match within ~1 chunk (chunk boundary/decoder nondeterminism; replay slightly more overlap removals/collapses).
- Replay empty classification: 1 `Al-Fatiha` retry reject (2.62 s chunk, VAD 2.32 s) + 1 retry-empty at 1301.8–1310.8 s (VAD 1.152 s) + 14 `skipped_low_speech` chunks (VAD 0–0.78 s; mostly 18:28–18:31 program break/silence).
- Replay-only suspicious sign-off: 1292.78–1301.78 s “That's all for now. Thank you for watching and see you next time.” Matches live 18:27:17 output; followed by silence/no-speech and a new program at ~18:31 → likely genuine broadcast sign-off (not hallucination). Clip saved.
- Live-only anomaly: 18:25:53 (offset 1218.96 s) `no_speech_gate` + `repetition_collapsed (36 repeated) | There is no murder, no murder,`; replay in that region decoded clean normal text (no collapse) → nondeterministic/live-only repetition collapse; clip saved for ear review.
- Live after capture-3 end: 18:36:20 rejected real-speech-sounding “Saudi Arabia broke up two bridges and even after the attacks that targeted the S…” (2 segments dropped low-confidence); audio unavailable because capture ended 18:35:34 — new false-negative residual. 18:37:04 one repetition collapse. Capture 4 started 18:42:21 to catch future cases.
- `Al-Fatiha` 18:22:19 chunk probe (2.62 s, RMS .0232, VAD 2.32 s): small VAD “Thank you” (.537/-1.125), small plain “Allah is the Greatest” (.478/-1.039), medium VAD “Don't” (.831/-.958), large-v3 VAD/plain “3.” (.888/-.793 / .901/-.971); live and replay both produced “Al-Fatiha” then rejected low confidence. Ambiguous short-speech/recitation candidate, not clearly hallucination; clip saved for ear review.

### Review clips saved
- New tool `scripts/review_clips.py` (+ `tests/test_review_clips.py`): saves 25 s padded clips (10 s before / 15 s after) for every flagged/suspicious capture event into a review folder with `manifest.json` + `README.txt`; groups simultaneous flags; treats windows crossing open segments as pending; also flags sign-off/hallucination-cue lines for review only.
- Saved 19 event clips + 2 replay-only collapse clips in untracked `recordings/live3-review-20261227/`:
  - `review-18-22-19-no-speech-gate.wav` (Al-Fatiha reject)
  - `review-18-25-53-no-speech-gate-repetition-collapsed.wav` (36-loop live anomaly)
  - `review-18-27-17-suspicious.wav` (real sign-off check)
  - all gate/overlap/repetition clips + `review-sequence-18-18-48-repetition-collapsed.wav`, `review-sequence-18-31-10-repetition-collapsed.wav`.
- Full capture stays intact in `recordings/debug-live3-20261227-1805/` for re-extraction/replay.

### Capture 4 / automation
- Capture 4: `recordings/debug-live4-20261227-1841/`, PID 49232, started 18:42:21 for 3600 s (ends 19:42:21), FreeTube PID 33704, B4 log tail. Active timer: `aut_2ba5019a1001jbXy33fHvcc2EH` at 19:42:21; Phase 4 continuation timer `aut_2ba33f988001x2rt8996pUPm4I` remains at 19:01:38.
- No baseline promotion: B4 stays current; capture-3 evidence is consistency/regression data, not a new baseline.
