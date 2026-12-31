# HarmoChrono live test plan and evaluation (2026-12-30)

Status: **active implementation track — governed by the Master implementation plan below**
(`Master implementation plan — preserve the music, dub the speech`). That user-directed plan
supersedes conflicting rough-build behavior described in the later historical sections.

HarmoChrono is now a selectable background backend in Setup / Models (`Background voice remover`:
`HarmoChrono (default)` or `Demucs`), with `harmochrono_bed=True` in repo defaults. It is optional
and its model weights are **not** bundled: weights are **CC-BY-NC-SA-4.0** (non-commercial;
package code Apache-2.0). Package `harmochrono>=1.2.0` is installed on this test machine; models are
cached under `models/.cache/harmochrono-hf`.

## Pre-test backup (revert point)

- Backup time: 2026-12-30 14:45–14:50 local.
- Repo backup branch: `backup/pre-harmochrono-20261230` at **`ccc6758`** (`dev` before integration).
- Archive folder: `D:\AI\Audio\Zen-Audio\recordings\backup-pre-harmochrono-20261230\`
  - `repo-ccc6758.zip` — full tracked repo at the backup commit.
  - `installed-source-snapshot.zip` — installed app source/docs/tests/config snapshot
    (excludes models, recordings, .venv, runtime).
  - `installed-opendub-config.json`, `installed-.opendub-build.json` — config/build snapshot at backup time
    (installed app was `2d8c5d5`, synced 06:21:39).
  - `RESTORE.md` — exact restore steps (graceful close, checkout/reset to backup, sync, relaunch).
- HarmoChrono package and model cache may remain installed after a code revert; switch
  `harmochrono_bed` off or restore the config snapshot.

## Master implementation plan — preserve the music, dub the speech

Added 2026-12-30 after rough live HarmoChrono testing. **This is the authoritative plan for agents
implementing HarmoChrono routing, music/speech gating, segmentation interaction, and background loudness.**
Agents must also follow the matching section in root `AGENTS.md`. Update the phase status table and evidence
in this file (and `docs/REFINEMENT-NOTES-2026-12-27.md`) as work lands; do not erase the historical record below.

### M0. Product philosophy — non-negotiable user direction

The user's core point: a song is **a musical and cultural performance, not just words**. Removing the singer
and speaking translated lyrics with a normal voice-cloned TTS produces a monotone spoken line that loses
melody, phrasing, emotion, style, and cultural identity. The user explicitly values keeping **"the original
intention and style, and culture, and feel"** and prefers having the **original music altogether rather than
a poor translation** when lyric translation cannot preserve the performance.

Therefore:

1. **Music/singing is performance.** On a music-only or singing-dominant passage, the default is to hear the
   **original stereo performance with its vocals/lyrics intact** — not HarmoChrono vocals removed, and **not**
   a spoken TTS voice reading translated lyrics over an instrumental.
2. **No dub layered on top of a preserved song.** When original music is being presented as the content,
   spoken lyric TTS is suppressed. Original music replaces the dub for that scene instead of sitting
   underneath continuous dub. (Same-language Bypass and manual Bypass remain explicit user overrides.)
3. **Dub speech, not singing, in the near-term product.** Spoken narration, news, interviews, phone speech,
   and presenters are translated normally with Whisper + Hy-MT3 + Qwen3-TTS.
4. **Preserve musical feel under spoken speech — revised 2026-12-30 from live testing.** For spoken speech
   over loud music / news transition beds, playing only the voice-stripped HarmoChrono accompaniment sounded
   thin and "bad" to the user; the segment the user called "WOW" (`18:51:12`) was actually the **original stereo
   music layer under English dub**. Policy for Stage 3 onward: in **`speech_over_music`**, use the
   delay-aligned **original stereo mix** as the bed under translated speech at Bg, **deeply held-ducked**
   (~`0.16` ≈ −16 dB while speech is playing OR pending/queued, with ~1 s release tail) so original speech
   does not compete and the bed never surges between sentences. An optional original/stem blend ratio may be
   tuned in Stage 4 if raw speech bleed is objectionable, but default is original mix (not stripped stem).
   **`speech_only` / phone / no positive music evidence** never passes raw original — accompaniment only
   (naturally near-silent on a no-music call). `music_performance` plays original music alone with no TTS.
5. **Uncertainty fallback has two parts:**
   - Preserve original music **only when there is positive evidence of music/performance** (real
     accompaniment energy plus FireRed music/singing evidence, and no sustained spoken-speech evidence).
   - **Without positive music evidence** (phone calls, pure speech, near-silence, uncertain non-music audio):
     use the speech path with accompaniment only. **Never pass raw original background audio merely because
     it is "uncertain"** — that is how non-music background voices leak.
6. **Cultural sensitivity:** songs, anthems, religious/cultural chants, and recitation that sound like
   musical/ritual performance are preserved as original by default. Ordinary spoken recitation/poetry over
   speech-like delivery follows speech rules only when it is classified as spoken speech and passes gates.
7. **Lyric translation is a separate future opt-in feature**, and only with a **melody-preserving singing
   pipeline** (singing voice synthesis or singing voice conversion, rhythm/syllable-aware lyric translation,
   mixed into accompaniment). Normal spoken Qwen3-TTS cloning is **never** an acceptable singing engine by
   default. See Stage 5.

### M1. Two-axis scene model (replaces one-dimensional music-bypass logic)

Do not classify content with only `music_frac`. Model **two independent questions**:

- **Axis A — foreground vocal/performance type:** `speech` | `singing_or_performance` | `none_or_nonvoice`.
  Use FireRed's separate speech and singing probabilities with temporal context; do not treat singing as
  failed speech or speech over music as pure music because `music_frac` is high.
- **Axis B — musical background presence:** `music_bed_present` | `no_music_bed`.
  Estimate from **HarmoChrono accompaniment energy** (absolute level relative to noise floor and relative
  to vocal stem energy), confirmed by FireRed music probability. HarmoChrono must be running continuously
  so this estimate exists even while original music is playing.

Derived routing states (HarmoChrono backend selected, App mode, no manual override):

| Scene | What the listener hears | Whisper / MT / TTS behavior | Original vs stem background |
|---|---|---|---|
| **`speech_only`** (phone call, pure speech, spoken recitation without music bed) | Translated speech (at Vol); music/background toggle controls only stem bed, which is naturally near-silent on a no-music call | Speech-guided VAD segments spoken speech; Whisper on **original PCM**; B8 → MT → TTS | **Never raw original background.** Accompaniment stem only (near-zero on zero-music input). Raising Bg must never bring back original phone voices. |
| **`speech_over_music`** (spoken announcer/presenter over music or loud transition bed) | Translated speech clearly in front + full-sounding music bed underneath | Same normal speech pipeline on original PCM; hold duck across playing + queued/pending speech (~1 s release) | Delay-aligned **original stereo mix** at Bg, **deeply held-ducked (~16% ≈ −16 dB) while speech is playing/pending/queued**; original speech competition is the accepted tradeoff and can be blended later if needed. Never true song/singing performance (that is `music_performance`). |
| **`music_performance`** (song/music-only/singing/performance; user wants original feel) | **Original stereo performance with lyrics/vocals at Bg** (primary content) | **No spoken TTS over the song.** Suppress new lyric/music TTS; drop/fade pending lyric TTS before or during entry; speech detector keeps listening for real speech | **Delay-aligned original stereo audio** (same source clock as stems), not accompaniment, so melody/lyrics/style remain intact. |
| **`transition` / uncertain non-music** | Brief smooth transition into the above, never an unbounded extra mode | Keep servers loaded; no 10–15 s reloads | Crossfade at matching source timestamps (~0.3–0.5 s candidate; tune offline). Non-music uncertainty resolves to speech path with accompaniment only. |

**Mutual exclusion rule:** outside a deliberately bounded, measured crossfade, **`music_performance`
(original song) and audible TTS never play together**. `speech_over_music` intentionally plays the aligned
original stereo bed under TTS, but only under the deep **held duck** (`~0.16`) while speech is playing,
queued, or pending TTS generation; ducking must release only after a ~1 s tail so the bed never surges
between sentences. `speech_only`/phone audio never passes raw original background.

**Section-level stability, not per-window flapping:**
- A song should not switch to spoken dub on one loud vocal or one FireRed speech spike.
- Tune enter/exit streaks and minimum dwell on labeled corpus. Starting hypotheses only (unverified):
  music-performance entry after ~1–2 s high-confidence music/performance; exit to `speech_over_music` or
  `speech_only` only after ~0.75–1.5 s sustained **speech** evidence with appropriate stem/energy support;
  minimum scene dwell of a few seconds where music is continuous. Never exit a song just because FireRed
  `speech_frac` briefly crossed 30% while `singing_frac` and `music_frac` are also high.

### M2. Where we are — verified code state and current live evidence

Repository state inspected 2026-12-30: `dev` HEAD `8b492a6`; installed app running `40a09d4` (session log
`logs/OpenDub-v0.1.28-20261230-160920.log`). Tests were **229/229 pass** (`CUDA_VISIBLE_DEVICES=""`).
Earlier items in the historical sections below are partly stale: Setup/Models backend selector, Demucs
Install/Delete gating, true 0.5 s crossfade, and Ramp-up disable under HarmoChrono **are implemented**.

What is implemented now:
- One `HarmoChronoStream` (`scripts/harmochrono_live.py`, preset `sep_base_48k`, GPU FP16+CUDA Graph,
  fallback CPU INT8 4 threads, 10 ms hops, ~52.7 ms algorithmic delay).
- `_bypass_passthrough_worker` in `opendub.pyw` captures selected-app 48 kHz stereo, optionally runs HC, and
  crossfades `layer_out` (raw original) against `hc_bed_out` (accompaniment). HC bed ducks to 25% while
  `self.playing` is set. Raw layer ducks only while `self.playing` is set too.
- FireRed `WindowMusicGate` (`scripts/music_gate.py`) still solely controls `music_gate_active`. In HC mode
  `early_speech_exit=True` only changes the bypass exit branch. Speech-guided Whisper chunking is **not**
  implemented; `_VadChunker` still uses RMS thresholds.

Measured root causes / gaps (evidence from `logs/OpenDub-v0.1.28-20261230-160920.log` and code):

1. **Quiet speech is blocked before Whisper (primary cause of recent missing speakers).**
   - From ~`16:15:23` to `16:17:32`, FireRed windows report **70–100% speech and music ~0%**, yet chunking
     emits only at `16:15:43` and `16:17:15` (the latter a skipped duplicate) — a **92 s gap** between
     emitted chunks despite sustained speech probability.
   - Logged source active levels on emitted dubs are **-52 to -54 dBFS** (`0.002–0.0025` RMS), whereas VAD
     floor `threshold=0.003` is **-50.5 dBFS** and `_VadChunker` uses `max(threshold, lvl*0.22)`. Only loud
     peaks cross the floor; chunks fragment or never start.
2. **Music passthrough layers raw original audio under continuous dub.**
   - While `music_gate_active`, `audio_bypass_active()` is true, so `music_layer_active()` is true and the
     raw original layer is written at **Bg** volume (`_passthrough_gain`), while Whisper/MT/TTS continue
     producing TTS played by `_player` (controlled by **Vol**). On non-music content this can produce
     original background voice + dub simultaneously; user raising Bg hears more original voice.
   - Raw layer `duck_active` requires `self.playing.is_set()`. Between TTS cues (while Whisper/MT/TTS run),
     `playing` clears and the raw layer releases to full Bg → background voices swell between sentences.
   - `MusicGateDecision` in bypass has **no silence/non-music timeout** unless `speech_frac >= 0.30` for 6
     windows. In this session's four bypass runs (15–94 s), **51–70% of windows had music <50%**, yet raw
     layer stayed on.
3. **HarmoChrono energy is not measured while original layer plays.**
   - In this log, **330 of 331** HarmoChrono summary windows had `layer off`; only **1** had `layer on`.
     So the exact moments when raw music is on have no stem vocal/accompaniment gate evidence, contrary to
     the pre-test plan ("stem energy primary, FireRed secondary").
4. **Crossfades mix misaligned clocks and reset HC.**
   - `layer_out` uses current `raw` capture samples; `hc_acc` is the causal splitter output delayed by
     ~52.7 ms. Summing them in crossfade overlaps slightly offset copies of music (comb/phasing smear).
     After crossfade, `hc_stream.reset()` runs, so every re-entry restarts causal state.
5. **Loudness matching scales TTS to raw mixture, not to a voice target.**
   - `level -32.0 dB (src -52 dBFS)` in logs is **applied gain dB**, not output level. `tts_level_gain`
     attenuates TTS by up to 32–37 dB down to ~-52 dBFS, close to accompaniment bed levels (-55 to -60 dBFS),
     leaving little speech-to-background margin. Raw source active RMS also includes background music.
6. **Pre-HC incidents vs current HC build:**
   - Phone-call false passthrough (~06:5x) and 07:01 hollering/echo were observed on morning **Demucs + FireRed**
     builds (`5e63de1` / `2d8c5d5`, logs `OpenDub-v0.1.28-20261230-060049.log`, `-062147.log`), **before**
     live HarmoChrono integration. They remain unverified on HC, but the raw-layer-under-dub mechanism above
     explains the Bg-controlled original voice symptom and remains live code.

### M3. Target technical architecture (no big-bang rewrite of working paths)

Implement new components alongside the current code and test offline first; keep legacy paths selectable
until every stage gate passes.

1. **Continuous sample-indexed Stem Bus (`scripts/harmochrono_live.py` or new `scripts/stem_bus.py`)**
   - Separate threads for:
     a) **Capture reader:** continuously reads ProcessLoopback 48 kHz stereo into a timestamped ring buffer
        (`src_start_sample` monotonic index).
     b) **Stem worker:** continuously runs HarmoChrono 10 ms hops while HC backend is enabled — **never**
        stops/resets on scene transitions. Publishes `vocals`, `accompaniment`, and `original_delayed`
        into aligned ring buffers indexed by the **same source sample time**.
        - `original_delayed` is raw source delayed by the splitter's effective algorithmic delay so index
          `n` in all three rings refers to the same acoustic moment.
        - Measure effective delay by **cross-correlation** between original stereo and stem sum/accompaniment
          on music-rich clips (expected near 52.7 ms, but verify to within ~1 ms rather than assume).
     c) **Audio mixer/output writer:** only reads ready samples from aligned rings at one play cursor and
        mixes/crossfades them. **No ONNX calls, separator calls, or model resets on the mixer thread.**
   - Ring sizing ~2–3 s stereo float32 is only a few MB. If the stem worker falls behind or an underrun
     happens, the mixer **never repeats stale audio** to fill time: advance to newest timestamp-safe
     samples or output a short fade-to-silence and increment an `underrun` counter in diagnostics.
   - Mixer writes fixed-size blocks continuously (including zeros when no background is selected) so
     output pacing stays steady. Keep `AUDIO_OUTPUT_BUFFER_FRAMES` and `sys.setswitchinterval(0.001)` fixes.
   - Consequence: `vocals` and `accompaniment` RMS features are available **continuously**, including
     while original music plays; crossfades between `original_delayed` and `accompaniment` are phase/time
     aligned; state changes never restart the neural model.

2. **Pure scene state machine (`scripts/music_scene.py`)**
   - Pure Python/NumPy, zero I/O or ORT imports, unit/replay-testable.
   - Inputs at regular cadence (e.g., 0.1–0.25 s updates): smoothed stem vocal/accompaniment active dBFS
     over trailing windows (e.g., 0.3 s and 1.5 s), FireRed rolling speech/singing/music probabilities,
     recent gate state, and manual overrides.
   - Outputs: `{scene, confidence, reason, music_confirmed, speech_confirmed, performance_confirmed}`.
   - Deterministic hysteresis + minimum dwell + explicit reason strings. Every transition log line states
     old→new scene and the numbers that triggered it (not just "speech detected").

3. **Speech-guided segmentation feeding unchanged Whisper B8**
   - Keep `WhisperPolicy` **B8** active; **B0–B7 frozen**. Do not modify frozen `transcribe_policy.py`
     snapshots. Any future change to Whisper decode policy gets a new policy ID (**B9**) and registry row.
   - Change **when chunks are cut**, not Whisper's decode settings or Whisper input source:
     - Whisper continues to receive **original 16 kHz mono PCM**, not the vocal stem (matches pre-test plan
       point 3; stem-fed ASR remains a separate offline experiment only).
     - Segment onset/hangover driven primarily by **FireRed speech probability/frames** (distinct from
       singing) with pre-roll and `silence` gap rules, plus a low anti-silence floor (~`0.0005` candidate)
       rather than `0.003` when speech probability is high. Amplitude adaptive threshold remains fallback
       when FireRed is disabled/unavailable.
     - Preserve `maxseg`, `ramp_up`, and `Post Silence` (`ramp_up_after_music`) limits. Validate lookahead of
       rolling FireRed windows offline (candidate ~0.5–0.6 s window every 0.1 s for speech timing vs current
       1.5 s/0.25 s music context window); measure added onset latency before choosing.
   - **Scene interaction:** pure `music_performance` / singing blocks do not enqueue lyric TTS. Speech
     segmentation keeps monitoring the source so real spoken speech exits music performance smoothly.
   - Every queued chunk carries metadata `(start_sample, end_sample, source_active_rms_db, speech_score,
     singing_score, music_score, stem_vocal_db, stem_acc_db)`. Downstream logs/guards read those exact
     per-chunk metrics rather than global "last FireRed window from ≤2 s ago".
   - B8 narrow whole-string source-label guard stays; speech-veto overlap is computed as the **fraction of
     that exact segment interval with speech activity**, not `_recent_gate_speech()`. Do not expand B8 into
     generic phrase blocklists.

4. **TTS queue and state transitions (no overlap, no stale lyrics)**
   - Keep Whisper/MT/TTS servers loaded always.
   - On entering `music_performance`: set a music-passthrough TTS-suppression flag checked before MT/TTS
     enqueue (and in `_player` for queued music-originating cues); quickly fade active TTS (~0.2–0.3 s
     candidate) and clear queued lyric/music cues. Tag `audio_q` items with their scene/segment metadata so
     only cues originating before entry are drained/cleared; never clear speech produced after a legitimate
     transition.
   - On leaving `music_performance` for speech: clear segment-overlap carry (`text_guards.clear_gap()` and
     matching overlap reset) so half a song lyric is not prepended to new speech. Preserve B7/B8 duplicate
     memory semantics deliberately and add tests for what should/shouldn't repeat after a song interlude.
   - Same-language bypass and manual raw Bypass remain explicit overrides and still win over scene routing.

5. **Loudness and musical balance (Stage 4, user listening verified)**
   - Replace raw-mixture 1:1 TTS level matching (`tts_level_match` current behavior) with:
     - consistent perceptual TTS loudness normalization (target active RMS/LUFS band chosen from listening
       candidates, applied **before** Vol); plus
     - optional **gentle ±6 dB source-level follow** relative to a rolling vocal-stem level baseline — never
       pulling TTS down to -52 dBFS just because raw mix is quiet or pulling it up for loud music.
   - Ducking/balance:
     - `Bg` controls background/music loudness. Under `music_performance`, original delayed music plays at
       Bg (primary content). Under `speech_over_music`, accompaniment stem plays at Bg and ducks by a target
       **speech-to-music margin** (not an inaudible extreme), with smooth attack/release.
     - Hold-duck active while **dub is playing OR speech is pending** (chunks queue non-empty, worker in an
       accepted speech segment before TTS, MT/TTS pending, `audio_q` non-empty) plus ~0.8–1.2 s release
       tail, so background does not pump up between sentences.
   - Log both applied gain dB and resulting TTS active dBFS, bed active dBFS, and duck target.

6. **Automatic incident evidence bundles (build in Stage 1)**
   - Keep a rolling **45–60 s** ring in RAM of source 48 kHz stereo (and 16 kHz mono tap); once Stage 2's bus
     exists, also retain stem snippets or recompute stems offline from saved source WAV.
   - Auto-flush a rate-limited bundle into **installed** untracked `recordings/incidents/<timestamp>/`
     containing `source_stereo.wav`, `source_mono16k.wav`, `events.jsonl` (gate windows, scenes, segment
     ranges, skips, gains, levels), and `metadata.json` (build commit, config subset, model/backend info).
     Cap retention (e.g., newest 10 bundles; minimum minutes between auto-flushes). Log bundle path visibly.
   - Auto-trigger reasons (minimum set):
     - `speech_high_no_chunks`: FireRed speech active/high for ≥8 s with zero chunk emissions;
     - `raw_layer_on_no_music`: original raw background layer on while accompaniment is very low / vocal-dominant;
     - `raw_layer_during_dub`: raw original layer overlapping TTS outside expected crossfade duration.
   - This directly fixes the recurring situation where we only have an output loopback WAV (`06:16:49`)
     and cannot inspect the source audio.

### M4. Staged execution plan, pass/fail gates, and status

**Rules for every stage:** develop on `dev` with small revertible commits via `git-id.cmd`; push `dev` only;
run tests with `CUDA_VISIBLE_DEVICES=""`; obey `bench_guard` / live-dubbing rules (GPU benchmarks never while
live; user explicitly authorized earlier *tiny HarmoChrono-only* tests live — do not generalize that exception
to Whisper/other GPU work); never sync/restart live app without user go; use `scripts/graceful_close_opendub.py`
for sync/restart. Unit tests passing alone **do not** complete a stage — offline metrics + live user A/B
evidence are required where marked.

| Stage | Scope | Status |
|---|---|---|
| **0** | User-directed philosophy + master plan recorded in docs and `AGENTS.md`; revert points confirmed | `[x]` docs recorded (this revision) |
| **1** | Speech-guided quiet-speech segmentation, exact segment metadata/veto overlap, incident ring bundles, clear level logging | `[~]` code in `e3a4d47` + offline gates pass (`scripts/eval_stage1_seg.py`); live user A/B pending |
| **2** | Continuous sample-aligned HarmoChrono Stem Bus off audio thread (parallel harness first; no scene change yet) | `[x]` gates passed: real GPU lag error **0.0 ms** (2528 frames), hop p95 **7.33 ms**, **0** underruns/drops in 900 s soak; `harmo_stem_bus_v2` promoted default `true` in repo; live sync/A-B with user approval still pending |
| **3** | Two-axis scene router + mutual exclusion of original music and TTS + TTS queue/scene transition handling | `[~]` implemented 2026-12-30 under revised `speech_over_music` original-bed policy (`scripts/music_scene.py`, engine/TTS/scene wiring, unit/synthetic simulator **276** tests); labeled real-capture corpus gate + live sync/A-B pending |
| **4** | Loudness/SNR listening tuning, live soak/A/B, UI label/info-card/README/i18n updates to new behavior | `[ ]` |
| **5** | **Future separate opt-in track:** melody-preserving lyric/singing dub pilot (not near-term default) | `[ ]` deferred research |

**Stage 1 implementation checkpoint (2026-12-30, commit `e3a4d47`, `dev` only; not synced to installed app):**
- `scripts/speech_guide.py`: thread-safe sample-indexed 10 ms FireRed frame timeline (`speech`, `singing`, `music`)
  with segment stats, recent-activity query (returns `None` when no frames -> legacy fallback), and chunk-meta merge.
- `scripts/music_gate.py`: added a dedicated speech-timing stream (`0.6 s` window / `0.1 s` hop,
  `analyze_decision=False`) alongside the unchanged `1.5 s / 0.25 s` music gate; rolling windows publish only new
  absolute-timestamped frames (`FramePublisher`). Onset detection latency is ~0.1 s steady state.
- `scripts/chunker.py`: optional `speech_guide`; when FireRed speech is active recently, threshold uses the
  anti-noise floor `~0.0005` (otherwise exact legacy `max(floor, 0.22*lvl)`), keeps `0.75 s` onset pre-roll trimmed
  of leading silence, preserves `silence`/`maxseg`/ramp/Post Silence, and emits exact `start_sample`/`end_sample`,
  active/RMS dBFS, and FireRed speech/singing/music stats. Legacy mode unchanged when guide has no data.
- `opendub.pyw`: shared 16 kHz capture clock; speech-guided chunker; `seg_meta` merges across worker fragments;
  B8 label speech-veto now uses the exact segment interval speech overlap (`_segment_has_speech`) with metadata /
  legacy fallback; TTS log now shows applied gain dB, source active dBFS, and final TTS active dBFS; config
  `speech_guided_vad` (default true) and incident settings; URI incident ring wired in App mode (48 kHz stereo
  from passthrough worker + 16 kHz mono from capture tap). Incident triggers: `speech_high_no_chunks` (8 s
  FireRed speech without chunk emission), `raw_layer_on_no_music` (gate bypass while music_frac < 0.50 for 2 s),
  `raw_layer_during_dub` (unexpected overlap outside gate/handoff; gate-overlap evidence deferred to Stage 3).
- `scripts/incident_ring.py`: rolling `AudioRing` (lazy allocation), `IncidentRecorder` writing
  `recordings/incidents/<timestamp>-<reason>/` (`source_stereo.wav`, `source_mono16k.wav`, `events.jsonl`,
  `metadata.json`) on a background thread with 180 s default rate limit and newest-10 retention.
- Verification so far: `CUDA_VISIBLE_DEVICES="" python -X utf8 -m unittest discover -s tests` -> **245/245 pass**.
  CPU real FireRed smoke (installed `fireredvad_aed.onnx`) on two real voice clips normalized to `-52 dBFS`:
  legacy chunker emitted 5 partial chunks totaling 7.96 s; guided chunker emitted 2 chunks covering
  `0.48–15.22 s` (8.6 s + 6.0 s, active dBFS `-51.7` / `-53.5`, `speech_frac 0.61/0.59`, `music_frac 0.0`);
  white-noise `-52 dBFS` negative produced **0** chunks and `speech_frac 0.0`.
- **Stage 1 offline gate (2026-12-30, `scripts/eval_stage1_seg.py`)** — artifacts untracked under installed
  `recordings/stage1-quiet-eval-20261230/` (`stage1_report.json`, `synth/` generated edge-tts clips + references).
  - Clean generated speech set (8 clips: 3 Arabic edge-tts + 4 English edge-tts + default voice reference, active
    RMS attenuated to `-52…-55 dBFS`): **active-speech recall 0.9997** (clean control 1.000; legacy quiet 0.3724),
    clip recall 0.9854, added onset **median 0.06 s / p95 0.12 s**; Whisper `medium` CUDA B8+TextGuard
    (`CUDA_VISIBLE_DEVICES` unset; no OpenDub running, bench_guard passed): reference token-F1 **clean 0.9247 vs
    quiet 0.9213 (Δ 0.0034 ≤ 0.02)**, quiet-vs-clean pair F1 0.9489. Pass.
  - Pure music/singing/non-speech negatives at recorded level (14 clips: 8 manifest `non_speech`, 4 chant, 2
    music-only): **mean added segment rate 0.0000**, 0 clips guided > legacy (legacy control already segments
    99% at normal level). Pass.
  - Broadcast manifest (125 labeled speech clips, same attenuation): quiet guided active-speech recall **0.952**
    (legacy 0.379); restricted to clips where clean FireRed confirms speech (`clean speech_frac ≥ 0.5`,
    `music_frac ≤ 0.5`, n=107) recall **0.9852**. Remaining full-manifest misses are clips FireRed AED labels
    music/uncertain even unattenuated (Stage 3 scene/HC routing scope), not quiet-floor misses.
  - Residual risk: quiet `-55 dBFS` attenuated music/singing/chants can still produce occasional FireRed speech
    false positives: pure-negative quiet55 added segment rate +0.0615 (5/14 clips) vs legacy 0.01; must be
    addressed/covered by Stage 3 scene routing; one `unknown_non_speech` interstitial also rose 0.853→0.880 at
    normal level (not a pure music/singing clip). Live user A/B still pending (installed app not synced).

#### Stage 1 — Quiet-speech segmentation + incident evidence (do first)
Code scope:
- Extend `_VadChunker` (or wrap it in a small speech-segmenter helper) with optional FireRed speech-frame
  activity input; default legacy behavior preserved when FireRed is absent/disabled.
- Pass per-chunk sample/time range and metrics to worker; compute B8 label speech-veto from segment overlap.
- Add bounded incident ring recorder (pure Python/NumPy ring; file writes on background thread so worker
  is never blocked writing WAVs) and trigger rules above.
- Unit tests for: threshold floor vs FireRed speech override, silence hangover, maxseg/ramp/Post Silence,
  singing/music not mis-segmented as speech, segment-overlap veto on 3 s and 12 s chunks, ring wrap/flush,
  retention cap, non-blocking file write.

Offline pass gates (run with `bench_guard`; GPU Whisper only when app is stopped/user approves idle window):
- Build synthetic attenuation set from clean known-transcript speech (exact scripts available; existing
  manifest speech plus clean generated speech via local edge-tts stack) attenuated so active RMS is
  **-52 to -55 dBFS**, plus unattenuated controls and pure music/singing negative clips.
- **Quiet speech segment recall ≥98%** (or ≥ baseline clean-control recall −2 percentage points, reported
  both ways) and Whisper transcript token-F1 within **0.02** of the same segmenter on unattenuated speech.
- Zero added speech-segment rate on pure music/singing negatives vs current B8 chunker control; report
  onset delay distribution (target median added onset latency ≤0.35 s after accounting window lookahead).
- Live A/B with user: set installed config temporarily to `threshold=0.001` **only if user wants a stopgap
  before sync**; after Stage 1 sync, test same quiet stream and confirm missing speakers are captured and
  incident bundles appear on any residual misses.

**Stage 2 implementation checkpoint 1 (2026-12-30, `dev` only; live app `685a849` untouched):**
- Added `scripts/stem_bus.py`: `StereoRing` (absolute source-sample indexed, overwritten slots invalidated),
  `StemBus` (capture writes original immediately; dedicated stem worker runs separator 10 ms hops
  sample-accurately at `source_index - delay_frames`; queue drop/discontinuity counters; hop timing
  p50/p95/p99/max; separator reset only at startup/capture discontinuity, never scene changes),
  `StemMixer` (reads only precomputed aligned rings at one play cursor; matched crossfade gains; on missing/
  stale data emits fade-to-silence, counts underruns, advances/jumps to timestamp-safe newest block — never
  replays stale audio), and `estimate_delay_samples`/`calibrate_delay` (FFT cross-correlation lag estimator).
- Added `tests/test_stem_bus.py` (10 tests): arbitrary capture/mixer block sizes, sample-accurate original+
  accompaniment crossfade alignment, no reset across scene gain changes, ring wrap validity, stale-audio
  underrun guard + jump to newest safe block, missing-future fade, original-only path, threaded worker,
  synthetic delay estimator error ≤1 sample for D = 0/480/2530/4321 frames, StereoRing invalidation.
- Config `harmo_stem_bus_v2` default `False` added (no UI, no behavior change until worker wiring).
- Pending Stage 2 gate items: integrate StemBus behind `harmo_stem_bus_v2` in bypass worker while keeping old
  path; measure real separator lag by cross-correlation (≤1 ms error) and hop p95 <10 ms + zero mixer
  underruns in idle-GPU 15–30 min soak (requires OpenDub stopped/user-approved idle window; cannot run live).

**Stage 2 implementation checkpoint 2 (2026-12-30, `dev` only; live app `3f7bcb6` untouched by GPU work):**
- `scripts/stem_bus.py`: added `measure_separator_delay` (streams a short clip through the real separator,
  cross-correlates sum(vocals+accompaniment) against original, resets separator before/after, marks
  `used_calibration` only for score >=0.10) and `start_live_stem_bus` (measured lag with nominal
  `algebraic_delay_samples`/2528-frame fallback, starts threaded `StemBus` + `StemMixer`, returns calibration
  info). `StemMixer.render` now accepts scalar or per-frame `[n]`/`[n,2]` gains so existing layer/bed/duck
  envelopes apply to prepopulated aligned rings with one cursor.
- `opendub.pyw`: `_bypass_passthrough_worker` dispatches to new `_bypass_passthrough_worker_v2` only when
  `harmo_stem_bus_v2` is true; otherwise legacy worker is byte-for-byte path unchanged. v2 behavior:
  - collects a 1.0 s capture calibration clip, starts calibrated threaded StemBus (3 s rings) once per
    session/backend enable, then pre-fills 0.30 s before writing output; feed is continuous while HarmoChrono
    is enabled (including raw/music layer and bypass), so separator never stops/resets on scene transitions;
  - output thread has no ONNX/separator calls: reads aligned rings at one cursor, computes layer_gain +
    duck_gain and `hc_mix` + `hc_duck` **envelope arrays** at 48 kHz, renders `original*orig_env +
    accompaniment*bed_env` in one `StemMixer.render`, then resamples/downmixes to device format;
  - keeps same FireRed gate/duck conditions/log/incident triggers; `hc_duck` still active while `playing`;
    raw-layer direct fallback runs when HarmoChrono is not used (Demucs/keep-background off) or separator
    unavailable after lazy-load failure (retry 5 s); on scene changes separator state persists; mixer underrun
    fades/counts/jumps instead of stale audio;
  - still internal alone (`harmo_stem_bus_v2` default `False`, no UI).
- `scripts/bench_stage2_stem_bus.py`: guarded Stage 2 gate harness. Real mode calls
  `enforce_benchmark_allowed(needs_gpu=True)` before loading `sep_base_48k`; measures cross-correlation lag
  against delay-removed `process_array` reference, runs paced 48 kHz StemBus/mixer soak (default 900 s;
  use 1800 s for 30 min), reports calibration lag/error, hop p50/p95/p99/max, mixer underruns/frames, dropped
  blocks, discontinuities, resets, render errors, GPU memory before/after, JSON to `--out`. Checks:
  calibration error <=1 ms, hop p95 <10 ms, zero underruns/drops/discontinuities/render errors, single
  startup reset. Fake-separator smoke mode (`--fake-delay 2528 --soak-seconds 2`) is CPU-only/live-safe;
  result: lag 2528 exact (error 0), hop p95 0.258 ms, 0 underruns, all checks pass.
- Tests: `tests/test_stem_bus.py` now 13 tests (per-frame envelope crossfade, live calibration/fallback,
  delay measurement); `tests/test_stage2_harness.py` adds fake soak regression. Full suite **260/260 pass**
  (`CUDA_VISIBLE_DEVICES=""`).
- Pending real Stage 2 gates (must run after gracefully closing live OpenDub; `bench_guard` refuses GPU while
  any OpenDub process/lock exists): load real `sep_base_48k` GPU FP16+CUDA Graph, run harness on real stereo
  source (`recordings/harmochrono-20261230/source_40s/source_40s_48k_stereo.wav` or current capture), confirm
  lag error <=1 ms, hop p95 <10 ms, and zero underruns/drops in 15–30 min soak. Only after these pass should
  `harmo_stem_bus_v2` be promoted (then live A/B sync with user approval).

**Stage 2 real GPU gate results (2026-12-30 18:25–18:41; OpenDub gracefully closed by user; NO GPU work while live):**
- Harness: `scripts/bench_stage2_stem_bus.py --audio D:\AI\Audio\Zen-Audio\recordings\harmochrono-20261230\source_40s\source_40s_48k_stereo.wav --cache-dir <installed>/models/.cache/harmochrono-hf --soak-seconds 900 --out D:\AI\Audio\Zen-Audio\recordings\stage2-gates-20261230-182603.json`; log `stage2-gates-20261230-182603.log`.
- Separator: **GPU FP16 + CUDA Graph in 1.8 s**. Measured lag **2528 frames / 52.667 ms**, cross-correlation score `0.9884`; reference (delay-removed `process_array` comparison) also **2528 frames**, score `0.9999`; calibration error **0.0 ms** (<=1 ms pass).
- 30 s quick soak (18:25, `tmp/stage2_quick.json` deleted after recording): hops 3000, p50 `5.771 ms`, p95 `7.257 ms`, p99 `8.110 ms`, max `36.629 ms`; 0 underruns, 0 drops, 0 discontinuities, 1 reset; GPU 1054 -> 1080 MiB.
- **900 s soak (`900.055 s`, 90,000 hops, 44,986 mixer blocks):** p50 **5.867 ms**, p95 **7.325 ms**, p99 **8.208 ms**, max **11.311 ms**; `mixer_underruns=0`, `underrun_frames=0`, `dropped_blocks=0`, `discontinuities=0`, `separator_resets=1`, `render_errors=0`. GPU memory 1054 -> 1126 MiB (+72 MiB over process lifetime, including warmup/CUDA graph; no underruns/stale playback; 30 min soak optional). **All checks pass (`pass=true`).**
- Promotion: repo defaults/config `harmo_stem_bus_v2` changed to `true` (legacy path remains via `false`). Running app was closed and not relaunched; next **sync restart** (user go) is required for live A/B of the v2 worker path. Review clips from finalized `OpenDub-output-20261230-180616.wav` saved under untracked installed `recordings/review-stage1-live-20261230/` (metadata + 3 clips).

#### Stage 2 — Continuous aligned Stem Bus (prove timing/audio first, keep current FireRed scene gate)
Code scope:
- Implement threaded Stem Bus + aligned rings + lag calibration + underrun counters in a module testable
  with a fake separator (`step_10ms` deterministic delay) and real `sep_base_48k` in benchmark harness.
- Integrate behind an internal config flag (e.g. `harmo_stem_bus_v2`, default `False` in initial commits;
  no extra user checkbox needed unless user wants one) while old `_bypass_passthrough_worker` path remains.

Offline & live gates:
- Fake-separator unit tests: arbitrary block sizes, ring wrap, crossfade between `original_delayed` and
  `accompaniment` has zero time misalignment, stale data never emitted after underrun, no resets across
  scene state changes.
- Measured lag calibration error within **≤1 ms** of cross-correlation reference on real stereo music stems.
- Performance: HC step p95 **<10 ms/hop** sustained, no growth in VRAM across repeated crossfades, output
  write continuity with **0 buffer underruns** in a 15–30 min idle-GPU soak (OpenDub stopped for GPU tests
  per safety rule). Record RAM/VRAM and hop p50/p95/p99 in `docs/REFINEMENT-NOTES-2026-12-27.md`.

**Stage 3 revised plan checkpoint (2026-12-30, user-directed after 18:51–18:54 live test):**
- **Live evidence driving the revision:** 18:51:12 `music gate: music detected ...` + TTS cue was the user's
  "WOW" moment — raw/original music under English dub with full production. 18:51:32–18:53:19 was a song with
  FireRed `singing 100% / music 100%` flipping to `speech detected` every 2–7 s, producing lyric fragments
  (`Basterra Cases`, `Fensina`, `Fensrof`), no-speech skips, and ramp resets (`3.6→5.4→3.6`). 18:53:23–18:54:15
  was loud news music (`layer off | bed on`, stem bed `-23…-34 dB`, TTS `-21…-24 dB`, duck releasing on `dub idle`
  gaps) which made stripped accompaniment sound bad/loud.
- **Policy now:** `music_performance` = original stereo projection alone, **no spoken TTS**; `speech_over_music`
  = **original stereo mix under dub**, deeply hold-ducked (`0.16`, attack ~0.12 s, release ~1.0 s) while speech is
  playing **or pending/queued**, no stem bed; `speech_only`/phone = accompaniment stem only (no raw original).
- **Stage 3 implementation steps:** add pure `scripts/music_scene.py` router (two-axis stem energy + FireRed
  hysteresis/min dwell), publish scene transitions from v2 worker (`harmo_scene_router` default **false** since 2026-12-30 evening after live flapping; opt-in until rewrite), suppress/
  fade queued TTS for `music_performance` with per-cue scene metadata and clear overlap gap on exit, held duck
  for both layer/bed while speech is playing or pending, disable isolated skip ramp resets under scene router
  + speech-guided VAD, and log/incident-count v2 bus underruns/drops/discontinuities. Keep legacy Demucs /
  `music_passthrough` off paths unchanged.
- **Stage 3 starting thresholds (tune with offline corpus before promotion):** enter `music_performance` after
  ~1.0 s sustained performance evidence (real accompaniment stem + FireRed music/singing high, speech low);
  minimum dwell ~2.0 s; exit only after ~1.0 s sustained speech evidence with low singing/performance support,
  or ~1.5 s music-bed absence; never per-window flips on brief speech spikes.

**Stage 3 disabled checkpoint (2026-12-30 19:45, user chose stable fallback):**
- Live test on `03ba06d` (log `OpenDub-v0.1.28-20261230-193303.log`, 19:40:57–19:42:35) showed the scene router flapping
  `speech_only ↔ speech_over_music ↔ music_performance` every 0.25–1.5 s, cutting original music and fading real TTS.
  Root causes: zero entry dwell for `speech_over_music`, 0.75 s release shorter than FireRed music dropouts, strict
  `accompaniment >= vocal - 18 dB` guard failing at `-41.3` vs `-41.2` (19:42:04) while music was still present,
  and `music_performance` exiting directly to `speech_only` on brief speech windows.
- **Action:** `harmo_scene_router` default changed to **`False`** in DEFAULTS/config_store/`scene_router_enabled`/
  `_collect_cfg` (explicit `true` still opt-in for tests/dev); Stage 2 `harmo_stem_bus_v2` + legacy FireRed gate
  remains active. Log lies (`duck: off — music performance scene`) and legacy `music gate window` log spam remain
  to fix in the router rewrite. Router rewrite must add sustained/EMA bed evidence, relaxed accompaniment presence,
  entry dwell + hold, and performance exit to `speech_over_music` whenever accompaniment/music remains.

**Stage 3 implementation checkpoint (2026-12-30, `dev` only; live app `7ed2943` untouched):**
- **New pure router `scripts/music_scene.py`:** `MusicSceneRouter` / `SceneDecision` two-axis state machine
  using stem active dB + latest FireRed speech/singing/music fractions, with time hysteresis and min dwell:
  entries for `music_performance` after `1.25 s` sustained performance evidence (accompaniment >= `-68 dBFS`
  and singing >= `0.50` or music >= `0.70` with speech <= `0.35`); stays through brief speech spikes; exits
  only after >=`1.0 s` sustained speech (`speech >= 0.55`, `singing < 0.30`, vocal stem present) once minimum
  dwell `2.0 s` has passed, or after `1.5 s` music-bed absence; `speech_over_music` uses accompaniment-real
  + FireRed music/singing with `0.75 s` bed-release hysteresis; uncertainty/no real accompaniment ->
  `speech_only`. Every decision carries reason/dwell/streak/metrics.
- **Engine/audio wiring (`opendub.pyw`):**
  - config `harmo_scene_router` default **`False`** (disabled after 2026-12-30 19:37–19:42 live flapping; Stage 2 Stem Bus + legacy FireRed gate is the default until the router rewrite passes live tests); active only with HarmoChrono + `harmo_stem_bus_v2` +
    `music_passthrough` + App mode + no manual/same-language bypass.
  - v2 StemBus worker updates the router every `0.25 s` from valid aligned stem windows + latest FireRed
    metrics (`_gate_last_speech_frac/singing/music`, freshness `1.5 s`) and publishes transitions:
    `music scene: old -> new | speech/singing/music % | stem vocal/accompaniment dB | reason`; incident event
    `music_scene_transition`; original-layer event is true for `music_performance` + `speech_over_music`, false
    for `speech_only`. Gate worker still computes FireRed windows/speech-guided VAD but stops driving legacy
    music-flip transitions while scene routing owns the scene.
  - `speech_over_music`: original stereo layer at Bg with scene hold-duck **`0.16` (~-16 dB)**, attack
    `0.12 s`, release `1.0 s`, active while speech is **playing or pending/queued**; `music_performance`:
    original layer at Bg, no TTS, scene duck released; `speech_only`: accompaniment bed only (no raw original),
    bed hold-duck now also spans playing + pending/queued speech with `1.0 s` release. Legacy Demucs /
    `music_passthrough=false` paths unchanged.
  - `music_performance` TTS mutual exclusion: worker suppresses MT/TTS at three checkpoints (post-text-guard,
    post-MT, pre-enqueue), clears overlap guard while suppressing and on leaving performance; audio queue cues
    carry `{scene, performance}` metadata; Windows/Linux players skip `performance` cues, skip live cues while
    performance active, and fade any currently playing cue over `~0.22 s` when entering performance. Speech
    after leaving performance is not cleared because suppression requires a fresh performance scene.
  - Hardening: isolated no-speech skip ramp reset disabled when scene router active (avoid `3.6→5.4→3.6`
    churn); v2 bus stats now logged as warnings on change (`harmochrono Stem Bus v2 warning: underruns=… dropped=…
    discontinuities=…`) and recorded in `harmochrono_window` incident fields; pending-speech event + queue
    non-empty/playing checks cover the hold-duck window.
- **Tests:** `tests/test_music_scene.py` (10 router/simulator tests; includes speech-bleed guard requiring
  accompaniment near vocal level, not merely above floor), `tests/test_scene_integration.py` (6 engine/player
  assertions/regressions); full suite **276/276 pass** with `CUDA_VISIBLE_DEVICES=""`.
- **Synthetic offline simulator:** `scripts/eval_stage3_scene.py` -> installed untracked
  `recordings/stage3-scene-sim-20261230.json`; all 8 deterministic scenarios pass: phone steady raw original
  **0.0 s**, performance TTS allowed **0.0 s**, music preservation **1.0**, song-to-phone transition raw overlap
  `0.75 s` inside the documented `1.25 s` grace (transition latency `0.75 s`), brief music gaps no flips. This is
  a synthetic router check, **not** the labeled real-capture corpus gate.
- **Pending before Stage 3 completion:** offline labeled real-capture corpus evaluation (phone/no-music, songs/
  chants, speech+music, transitions; user labels ear-visible; no human Arabic transcription needed) and live
  user A/B after the next approved sync/restart. Watch especially (a) speech-over-music original bed bleed vs
  ducking, (b) whether FireRed labels sung vocals as speech with low singing and prematurely exits performance,
  (c) scene switch/swell timing and UI/i18n wording (Stage 4 docs).

#### Stage 3 — Two-axis scene router (offline corpus first, then live A/B)
Dataset requirements (store manifest + labels under installed untracked `recordings/`; keep only small
manifests/hashes in tracked docs, not workstation paths):
- **Phone-call / zero music:** capture real source stereo via Stage 1 incident bundles (20–60 s). This is a
  **must-have** new ground-truth category. Target: zero original voice background.
- **Pure instrumental music, music with lyrics, song with vocals entering/leaving speech, anthem/chant:**
  reuse existing user-verified chant review clips, `music-gate-test-20261230` clips, labeled manifest clips,
  and new captured source clips from incident bundles. User can judge **presence of original singing
  voice/lyrics and musical feel** by ear without needing Arabic lyric transcription.
- **Speech over music:** light/medium/heavy instrumental and vocal-background music, plus fast transitions.
- Labels are two-axis (`foreground`: speech/singing/none; `background_music`: yes/no), marked as
  user-labeled vs proxy-labeled. Do not invent human labels.

Offline simulator pass gates (compare current FireRed+raw-layer router vs new router on identical inputs):
- **Phone/no-music raw original background seconds:** current vs new — new target **0.0 s** (pass must be 0).
- **Speech-over-music raw original vocal layer seconds:** new target **0.0 s** (only accompaniment stem).
- **Audible original song + TTS simultaneous time:** new target **0.0 s** outside explicitly measured
  transition crossfade; report max continuous overlap and total seconds per hour (acceptance threshold set
  with user after baseline simulation; goal effectively zero lyric-dub overlap).
- **Music-performance preservation:** ≥**95%** of labeled music/song time stays in `music_performance`
  with original audio (not flipped to spoken TTS by brief spikes).
- **Speech recovery:** spoken-speech recall on labeled speech+music and speech-only not worse than current
  by >1–2 percentage points (exact number pre-registered once baseline simulation numbers exist — write
  numbers into this section before running router promotion).
- Steady-song scene flaps per minute and transition crossfade duration reported; no `hc_stream.reset()`
  transitions.
- Live A/B pass (user ear, with What you Hear + Verbose): user confirms songs keep original voice/feel,
  speech over music stays clear with music feel, phone/no-music has no raw background voice, and Vol/Bg
  behave predictably.

#### Stage 4 — Loudness/musicality listening pass and user-facing docs
- Render **3 short mix candidates** on a representative speech-over-music clip and a quiet speech clip:
  e.g., (A) speech target ~-23 dBFS pre-Vol + moderate duck, (B) slightly stronger voice + deeper/longer duck,
  (C) closer to current natural source feel. Use spoken English TTS so user can judge loudness/intelligibility
  directly. User picks preferred balance; record chosen targets in config defaults/docs.
- Verify Bg at low/medium/100 values and Vol at low/medium/100 values; Bg on phone/no-music must not bring
  raw voice back. What you Hear recording dB statistics confirm targets; zero clipping.
- Update user-facing behavior only when code is synced:
  - `Pass through music` `(i)` text and logs: under HarmoChrono, it now means **play original music instead
    of dubbing when music/singing is the content** (preserving lyrics/feel), not "layer original under
    continuous dub." For Demucs legacy mode, keep wording accurate to what Demucs mode actually does until
    Demucs is migrated or explicitly left legacy.
  - `Background voice remover` / `Keep background music/noise` info cards, `tts_level_match` README/config
    description, `README.md` audio behavior table, and `docs/HARMOCRONO-2026-12-30.md` status updated to match.
  - Translate every new/changed UI label and info-card title/body into **all 10 non-English UI languages**
    (11 languages total including English); extend `tests/test_info_tips.py` so missing translations fail.

#### Stage 5 — Future opt-in singing/lyric dubbing pilot (separate user-approved research track)
Not started until user explicitly asks after Stages 1–4 are stable. Product rules:

- **Never** use ordinary spoken Qwen3-TTS to speak translated lyrics as "singing dub" by default.
- Pipeline concept (all components evaluated separately for quality and license):
  1. HarmoChrono `vocals` stem → singing/lyric ASR with word/line timing (handle melisma, sustained vowels,
     repeated hooks, background ad-libs; filter instrumental-only stretches).
  2. Lyric-aware MT: preserve meaning/cultural register while constraining syllable count, stress positions,
     line length, and where appropriate rhyme/repetition of refrains. Generic sentence MT is insufficient.
  3. **Melody-conditioned singing synthesis or singing voice conversion**: target melody/F0, vibrato,
     duration, and phrasing derived from the original vocal performance (the HC vocal stem is a natural
     melody/timing reference; voice conversion preserves original melody directly but requires target
     lyrics sung/synthesized to that melody or phonetic alignment — evaluate architectures honestly).
  4. Mix target singing into HarmoChrono `accompaniment` (so instruments/arrangement stay authentic), with
     loudness matched to original vocal stem.
- **Section-level switching, never mid-phrase voice changes:** a song's chorus/verse/phrase is either
  presented as original singer or as translated singing. Switch only at phrase/section boundaries (or
  pauses) with short aligned crossfades. If a line/section fails confidence/style/quality gates, **keep
  that whole section original** rather than mixing half-spoken/half-sung fragments.
- Style policy: pop, ballad, rap/rhythmic chant, traditional music, anthem, religious chant have very
  different tolerances. Evaluate by style and target language separately. Sacred/ritual chants and anthems
  remain original by default even when lyric dub is enabled unless user explicitly overrides.
- Quality gates before live use: syllable/line timing fit, melody/pitch contour preservation (for SVS) or
  intelligible target lyric words at correct pitch (for SVC), no TTS monotonous speech prosody, user
  listening A/B on languages/styles the user can judge (English↔target) plus external/community feedback.
- **License gate (mandatory):** HarmoChrono weights are CC-BY-NC-SA-4.0; any singing model weights must be
  checked before bundling/downloading. Optional local non-commercial use is fine when user knows; never
  silently bundle non-commercial weights into release ZIPs or enable by default. Surface license notice in
  the install UI. Release/tag/`main` still require explicit ask-first confirmation.

### M5. Immediate diagnostics available before code stages (user choice)

No restart required for (1); (2) applies live:
1. Set **VAD floor** slider from `0.003` to **`0.001`** to verify quiet speech reaches Whisper on current build.
2. Turn **Pass through music** OFF while leaving **Keep background music/noise** ON and HarmoChrono selected:
   this disables raw original-layer passthrough and plays HC accompaniment bed under continuous dub. It is
   only a **diagnostic baseline** (lyrics are not preserved); it verifies whether raw-layer leaks/flapping
   vanish without raw passthrough.

### M6. Revert points and bookkeeping

- Pre-HarmoChrono code revert point: local branch `backup/pre-harmochrono-20261230` (`ccc6758`) and archive
  folder `recordings/backup-pre-harmochrono-20261230/` (`RESTORE.md` inside).
- Before Stage 1 code and again before Stage 3 router code, create local snapshot ZIPs of tracked source +
  installed config/build metadata under untracked `recordings/backup-<stage>-<date>/` (no git tags, no `main`
  movement). Each stage's commits on `dev` are individually revertible.
- After every stage or failed gate, append dated results (commit refs, exact commands, metrics, artifacts
  paths relative to installed root, listening verdicts, and residual limits) to
  `docs/REFINEMENT-NOTES-2026-12-27.md` and update the status table in M4. Never rewrite frozen B0–B8 rows.

### M7. Planned tooling — offline full-engine replay CLI (`scripts/opendub_cli.py`, future)

**Status: deferred — plan only; not started (recorded 2026-12-30).**

Build **`scripts/opendub_cli.py` as an offline full-engine replay tool first**, not live headless yet.

- **Reuse `DubEngine` directly:** import `opendub.pyw` via `importlib` (like tests do) — do not write a
  second pipeline.
- **Input:** `--wav`, `--config-json` (exported from the GUI so all internal flags match `_collect_cfg`),
  `--realtime` (optional speed factor), and `--backend` / `--gate` / `--router` overrides.
- **Plumbing only:** inject WAV blocks where `ProcessLoopback` feeds capture, and replace PortAudio
  speakers with a buffer writing `output.wav` (never touch system audio or the silent sink).
- **Lifecycle:** start/stop Whisper, MT (`llama-server`), and TTS servers cleanly; write `run.log`,
  `events.jsonl`, and cue timings.
- **Scoring against the baseline:** compare predicted 0–5 timeline, raw music exposure, skipped speech,
  and TTS lag against `recordings/clip-baseline-20261230-almyadeen/timeline.csv`.
- **Why first:** deterministic, repeatable A/B tests on the exact problem clip without UI, speaker routing,
  or manual rewinding.
- **Later:** add live headless mode (`--pid`, Ctrl-C stop) only if needed.

Estimated effort recorded for planning: **~4–8 hours of agent work** for a solid offline replay version
(minimal replay path ~2–3 h); live headless mode adds **~1–2 days**. Do not start this work without user
confirmation, and keep the existing GUI/live behavior untouched.

---

## Full design response (recorded verbatim from the pre-test answer)

**1. Is HarmoChrono superior here?**
**For real-time music/background separation and dynamics, yes — based on your 40 s clip and the live-stack timings.** On `sep_base_48k` it ran at ~**4.3–4.5 ms per 10 ms hop** on GPU with CUDA Graphs, with **~52.7 ms** algorithmic delay, and fit alongside your live 30B + Whisper stack without hurting it. Demucs is heavier, has much longer pipeline/bed lag, and the bed was the source of stale repeats and handoff seams. Caveat: it’s only proven on one music-rich stereo clip so far, and weights are **CC-BY-NC-SA-4.0** (fine locally/non-commercially; keep optional with that notice).

**2. Best way to use it for better sound/music dynamics**
Use **one HarmoChrono stereo stream**, producing both stems continuously:
- **Music-only:** play the **original stereo app audio** (keeps lyrics intact, avoids stem artifacts), not Demucs.
- **Speech + music / dubbing over music:** play **HarmoChrono’s accompaniment stem** as the background bed. It keeps instruments without vocal bleed competing with your dub voice.
- **Never run original passthrough + accompaniment + Demucs together.** That double/triple layering is the likeliest cause of the 07:01 hollering/echo sound.
- Drive gate decisions from **vocal energy vs accompaniment energy** (ratio + minimum absolute accompaniment level). On phone calls with zero music, accompaniment energy should stay low → no music pass-through. Keep FireRed only as a secondary confirmation, not the solo trigger.
- Use short crossfades (**0.3–0.5 s**) between original music and accompaniment bed; keep **Ramp up music** on entry to soften edges and duck accompaniment to **25%** while dub speech plays.

**3. What to change/disable in the app**
- When HarmoChrono bed mode is active: **skip loading/running Demucs** and disable its CPU/GPU toggles in UI. This removes the ~5 GB RAM (CPU) / ~8 GB VRAM (GPU) cost and Demucs lag.
- For HarmoChrono mode: **bypass the 7.5 s stale-bed hold/freshness logic** — that exists only for Demucs lag. Use a direct crossfade from original music to fresh continuous accompaniment.
- Keep **Vol**, **Bg**, **Ramp up music**, **manual Bypass**, **same-language Bypass**, and **What you Hear** unchanged.
- **Leave Whisper/B8 and Post Silence alone at first** — don’t feed Whisper the separated vocal stem until tested separately.

**4. Best test plan**
1. Capture a **30–60 s source-audio phone-call sample** (input side, not just output recording) plus speech-over-music, pure music, chant/recitation, and fast music↔speech clips.
2. Run offline A/B on identical clips: **current Demucs+FireRed** vs **HarmoChrono accompaniment + stem-ratio gate + original-on-music**.
3. Measure: false original-voice pass-through seconds (phone call target **0**), vocal bleed into bed, handoff delay, simultaneous-layer time (target **0** outside brief crossfade), ms/hop, VRAM/RAM.
4. Then live A/B with **What you Hear** + Verbose logging of vocal/accompaniment levels and gains. Pass criteria: phone voice never leaks raw, Vol/Bg behave cleanly, no hollering/echo, and ms/hop stays under 10 ms consistently.

Suggested next step: build it as a **selectable background mode** (Demucs or HarmoChrono), never both at once.

## Historical: rough live implementation (early rough build snapshot — M0–M4 govern now)

The items below are kept verbatim as a snapshot of the first rough live build (where `harmochrono_bed`
defaulted `false` and setup UI was still missing). Many UI/backend items are now implemented; where behavior
differs from M0–M4, M0–M4 is authoritative.

- New Engine checkbox `HarmoChrono splitter` + `(i)` card (translated 10 languages), config key
  `harmochrono_bed` default `false`; applies live and persists.
- `scripts/harmochrono_live.py`: `HarmoChronoStream` feeds arbitrary 48 kHz stereo blocks in 10 ms hops
  to `sep_base_48k`; `load_harmochrono_separator()` prefers **GPU FP16 + CUDA Graph**, falls back to
  **CPU INT8 4 threads**; `prepare_ort_gpu_overlay()` activates the app-local onnxruntime-gpu overlay.
- Existing App-mode selected-app 48 kHz stereo passthrough worker now feeds HarmoChrono continuously:
  - **Normal dubbing / speech with music:** plays the **accompaniment stem** at live `Bg` volume,
    ducked to 25% with 0.2 s attack / 0.6 s release while TTS dub is playing; 0.3 s fade-in on entry.
  - **Pass through music / Ramp up music / raw or same-language bypass:** existing original-audio
    layer path is unchanged and takes priority (HC bed is suppressed while layer output is active).
  - **Music-gate early speech exit (HarmoChrono mode only):** after 6 consecutive speech windows
    (~1.5 s, unchanged thresholds) gate exits to dubbing even if music keeps playing, handing off to
    the accompaniment bed; singing alone still holds the original layer.
  - **Demucs paused while HarmoChrono is on:** `_bed_active()` is false, `_bed_worker` does not load/run
    Demucs, and the 7.5 s Demucs handoff hold is disabled.
- Verbose diagnostics: `harmochrono window: vocal X dB / accompaniment Y dB | layer on/off | bed on/off | dub playing/idle`
  every ~2 s, hidden from the default log view and shown in Verbose (stored in session log).
- Startup/worker logs visible: `harmochrono: live splitter ready (sep_base_48k, GPU FP16 + CUDA Graph ...)`
  or CPU fallback / error line. On engine start with this option on, the app prepares the GPU ORT
  overlay before worker threads import onnxruntime.
- Rough-test gaps still open: HarmoChrono bed requires the optional `harmochrono` package in the app
  venv (not bundled/downloaded by Setup); no UI download button yet; no stem-energy gate yet
  (FireRed still decides music pass-through; HarmoChrono energy is logged for evaluation and future
  ratio gate); UI graphics/layout polish and tests around Settings layout still pending; phone-call
  false passthrough and 07:01 echo need live verification with this mode.

## Verification commands

```powershell
$env:CUDA_VISIBLE_DEVICES=''
'D:\AI\Audio\Zen-Audio\.venv\Scripts\python.exe' -X utf8 -m unittest discover -s tests
```

## Historical immediate test checklist (early rough build; active gates are in M4)

1. Test pure music with vocals: expect original audio while music gate active, Harmony accompaniment
   under dub if speech starts; no hollering/echo.
2. Test music → speech → music transitions: accompaniment bed under dub, original layer when music only.
3. Test phone-call/no-music: accompaniment should be near silent; if original voice still passes through,
   attach Verbose log + capture source clip for ratio-gate refinement.
4. Test Vol / Bg sliders and What you Hear recording; enable Verbose to collect `harmochrono window`
   vocal/accompaniment dB lines for next tuning pass.
