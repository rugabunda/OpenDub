# AGENTS.md — OpenDub

Project rules for agents working in this repository. See also `docs/UPDATER.md` (release workflow, manifest, portable runtime), `docs/RELEASE-NOTES-DRAFT.md` (draft notes for the next release), and `docs/REFINEMENT-NOTES-*.md` (dated refinement logs, benchmark results, thresholds, and residual issues).

## Branches, versions, and releases

- Develop on `dev`; release by fast-forwarding `main` to `dev`, then tagging `vX.Y.Z` matching `VERSION`. **Never move or delete a published tag** (including `v0.1.0`, `v0.1.1`, `v0.1.2`).
- **Development pushes go to `dev` ONLY.** Never fast-forward or push `main` for ordinary commits, fixes, docs, benchmarks, or sync steps. `main` is the official/release branch; main-tracked auto-updaters would pick up unreleased code. Only move/push `main` as part of an explicitly confirmed release, following the ask-first rule below (show the plan and wait for the user's go). If unreleased commits were pushed to `main` by mistake, stop, report exact refs/state, and do not force-push/reset `main` without explicit user confirmation. Installed copies synced for testing track `dev` (`source_repo`/branch in `.opendub-build.json`).
- Keep tracked files free of workstation-specific paths, credentials, or local config.
- Release notes are **incremental only**: list changes since the previous published tag. Never copy or carry forward older release notes.
- Run tests before tagging; never rewrite published releases or notes silently.

### Ask-first rule (mandatory)

- **Releases require explicit user confirmation before acting.** Do not jump ahead or start release work in an unconfirmed burst. Before fast-forwarding `main`, creating or pushing a tag, creating/publishing/editing/deleting a GitHub release, creating/uploading/replacing/renaming/deleting release assets, changing `latest.json` or `SHA256SUMS.txt`, or editing published release notes: present the exact plan and wait for the user's clear “go”.
- The plan must state: version/tag, exact asset filenames + sizes (and total upload size), which assets are manual vs updater-only, release title and notes body summary, manifest contents, and the publish/verification steps. Keep the steps separate — draft/verify first, publish only after confirmation.
- **Never rename, replace, or delete a published asset or edit published notes without the user's explicit confirmation** (unless they just asked for that exact fix). Report the current state first.
- Long uploads are silent with `gh`; say how big the upload is and that it will take a few minutes before starting. If interrupted, inspect release/draft state, clean up orphaned `gh` processes, report what exists, and ask before retrying.
- If a release mistake happens, stop, report exact state, and ask before repairing it.

## Publishing a GitHub release (mandatory checklist)

Read `docs/UPDATER.md` → **Release workflow** before tagging or publishing, and follow it exactly. In particular:

0. **Get explicit confirmation first** (see the ask-first rule above): show the full plan with asset names/sizes, notes title/body, manifest details, and upload/publish steps. Do not tag, push `main`, create/edit releases, or upload/replace/delete assets until the user confirms. Verify locally before touching GitHub; publish only after the user approves.
1. **The GitHub release title is the headline; the release body must NOT contain an H1 (`# ...`) or repeat the title.** GitHub renders the title above the body, so a leading H1 duplicates the heading.
2. `docs/RELEASE-NOTES-DRAFT.md` carries **no H1** — its visible body starts with the upgrade callout or summary. Strip the hidden internal `<!-- ... -->` metadata comment, pass the headline with `--title`, and pass the stripped body with `--notes-file`.
3. Before and after publishing, verify the rendered title/body:
   ```bash
   gh release view vX.Y.Z --repo rugabunda/OpenDub --json name,body --jq '.name, (.body | split("\n")[0])'
   ```
   The first body line must **not** start with `# `. If it does, immediately fix the release body with `gh release edit vX.Y.Z --notes-file ...` and fix the draft/workflow note that allowed it.
4. Verify the release is **published (not a draft)**, non-prerelease and latest, all manifest-referenced assets are `uploaded`, and `https://github.com/rugabunda/OpenDub/releases/latest/download/latest.json` is byte-identical to the local `outputs/latest.json` (SHA-256 match).
5. **Asset naming (mandatory from the start):**
   - Manual download: **`OpenDub-<version>-win64-portable.zip`** — the only file users should download by hand.
   - Updater payloads (automatic, named so humans can tell what they are):
     - **`OpenDub-<version>-patch-only.zip`** — code-only payload (manifest `app`)
     - **`OpenDub-<version>-assets-only.zip`** — optional static-assets payload (manifest `assets`)
     - **`OpenDub-<version>-runtime-only.zip`** — optional Python runtime payload (manifest `runtime`)
   - Never name payloads `-app.zip`, `-assets.zip`, or `OpenDub-runtime-<id>.zip`. Manifest schema-1 keys stay `app`/`assets`/`runtime`; only filenames/URLs use the `*-only` convention.
   - Attach only what the manifest references plus the manual downloads: full portable ZIP, `SHA256SUMS.txt`, `latest.json`, and the referenced `*-only` payloads. Do not upload duplicate payloads the manifest does not reference (e.g. a runtime payload when `latest.json` has no `runtime` section — the full portable ZIP already contains the runtime).
6. `SHA256SUMS.txt` must cover every downloadable non-source file attached to the release, with matching hashes and sizes.

## Documentation

- User-facing behavior/commands belong in `README.md`; updater/release architecture and the release checklist belong in `docs/UPDATER.md`; next-release notes belong in `docs/RELEASE-NOTES-DRAFT.md` (reset it for each release; no H1 in the body).
- Refinement work and tuning results belong in `docs/REFINEMENT-NOTES-*.md` (dated files): read the latest notes before refining Whisper/VAD/recording behavior, maintain a baseline registry (ID, date, exact settings, dataset, results, status, commit ref), keep older baseline rows for comparison/switching, and record new benchmark results, per-model validation, and residual issues there for future agents.
- Always save padded review clips of flagged/suspicious audio sections (retry rejected/low-confidence, repetition collapse, overlap/duplicate flags, suspicious sign-off/hallucination, user-reported missing text) under untracked `recordings/...` with metadata using `scripts/review_clips.py` (or `replay_capture.py`), while keeping full capture segments intact for re-extraction and benchmarks.
- While live dubbing continues, keep a rolling capture running and **always** schedule an automation timer for its end analysis immediately when the capture starts (and before ending any turn that starts a new capture). After analyzing a capture, start the next capture and schedule its timer before finishing; never leave live capture without a scheduled analysis timer. Timers/automation IDs go in the status snapshot.
- When a release mistake happens, update the relevant doc **and** this file's checklist in the same fix so it cannot recur.
- Next-phase refinement plan and gates: `docs/REFINEMENT-PLAN-2026-12-29.md` (alongside `docs/REFINEMENT-NOTES-*.md`). Update phase status and exact evidence there without erasing older baseline rows or frozen policies.

## Live dubbing safety during benchmarks (mandatory)

- **Never run GPU inference benchmarks, load a second Whisper/CUDA model, or run a second multi-threaded Demucs job while OpenDub is dubbing live**, unless the user explicitly authorizes CPU-only overlap (GPU overlap is never allowed). On 2026-12-29 a concurrent test `large-v3` CUDA process + second 8-thread Demucs session pushed a live 30B-A3B session to 97% VRAM, caused 78.7 s / 112.9 s TTS stalls, 3 MT 20 s read timeouts, and 19 stale-drop log lines; it recovered immediately when the probe exited.
- New benchmark/model-loading scripts must call `enforce_benchmark_allowed` from `scripts/bench_guard.py` before loading models (GPU stages always refuse while any `opendub.pyw` process or held instance lock is present). Passive log reads and `nvidia-smi`/NVML memory queries (no CUDA context) are safe during live dubbing.
- Do **not** sync code into or restart a running live OpenDub without explicit user confirmation. Edit in the repo checkout, run unit/worker tests with `CUDA_VISIBLE_DEVICES=""`, and sync to the installed app only when the user stops OpenDub or authorizes a restart. Never kill OpenDub-owned PIDs from a benchmark cleanup path.
- For sync/relaunch, close OpenDub gracefully first with `python scripts/graceful_close_opendub.py --config <installed>/opendub-config.json` (posts `WM_CLOSE`, waits for teardown, and restores the default output from the Voicemeeter/CABLE silent sink if needed). Do not force-kill OpenDub while it holds the silent sink; force-kill skips teardown and leaves system audio muted.

## HarmoChrono / music-feel & speech-clarity track (mandatory for this work)

Applies to any change in music gate / scene routing, background backend (HarmoChrono/Demucs), stem
separation, VAD/chunk segmentation, audio passthrough/crossfade/mixing, or `tts_level_match`.

Before editing, read **`docs/HARMOCRONO-2026-12-30.md`** (`Master implementation plan — preserve the music,
dub the speech`, sections M0–M6) and the HarmoChrono cross-reference in `docs/REFINEMENT-PLAN-2026-12-29.md`.
Follow the stages in order and update the M4 status table and `docs/REFINEMENT-NOTES-2026-12-27.md` with exact
commands, commits, metrics, listening verdicts, and residual limits. Unit tests alone never complete a stage.

### Non-negotiable user product rules

- **Music is a performance, not just text.** Preserve its original melody, singing voice, style, culture, and
  feel — in the user's words, its **"original intention and style, and culture, and feel"**. When lyric
  translation cannot preserve the performance, prefer the **original music altogether**.
- **Never replace singing by default with monotone spoken Qwen3-TTS reading translated lyrics over an
  instrumental.** Normal spoken voice cloning is not a singing engine.
- **In HarmoChrono mode (automatic routing, App mode, no manual override):**
  - **Music-only / song / singing / performance:** play **delay-aligned original stereo audio (vocals/lyrics
    intact) at Bg** as the primary content. Suppress/drain/fade spoken TTS over it; do not put lyric TTS
    underneath or on top. Speech detection keeps monitoring for real spoken speech.
  - **Speech-only / phone call / non-music without positive music evidence:** play translated speech + HarmoChrono
    **accompaniment** only (naturally near-silent on a no-music call). **Never play raw original background.**
    Raising Bg must never restore original phone voices.
  - **Speech over music (revised 2026-12-30 from live testing):** play translated speech over the delay-aligned
    **original stereo mix** at Bg, **deeply hold-ducked** (~0.16 ≈ −16 dB) while speech is **playing or
    pending/queued**, with ~1 s release tail, so musical feel is preserved without gaps surging or original
    speech competing. This replaced the earlier "accompaniment stem only" rule after the user confirmed
    original-music-under-dub sounded best and stripped stems sounded thin. An optional original/stem blend may be
    tuned later, but default is original mix. **Never do this in `speech_only`/phone/no-music** — those use the
    accompaniment stem only (near silent) and no raw original background.
  - **Mutual exclusion:** outside a short measured crossfade, `music_performance` (original song) and audible
    TTS never overlap. Same-language Bypass and manual raw Bypass are explicit user overrides and stay unchanged.
  - **Uncertainty fallback:** original music requires *positive* music/performance evidence (real accompaniment
    energy + FireRed music/singing, no sustained speech). Uncertain non-music/phone audio goes to speech with
    accompaniment only — never "pass raw audio because unsure."
- **Two-axis classification:** keep foreground vocal type (`speech` vs `singing_or_performance` vs none) separate
  from background music presence (`music_bed_present` from HC accompaniment energy + FireRed music). Do not let
  `music_frac` or a sticky bypass flag hold raw original vocals under dub indefinitely. Switch songs at phrase/
  section stability scales, not on single 0.25 s window spikes.
- **Songs/cultural chants/anthems/recitation:** preserve musical/ritual performance by default; lyric translation
  of songs is a **future opt-in** only via a melody-conditioned singing synthesis/voice-conversion pipeline,
  rhythm/syllable-aware lyric translation, mixed into accompaniment, with **section-level** quality fallback to
  original (never mid-phrase voice switching). User approval is required before starting that research stage.

### Engineering invariants for this track

- **Continuous HarmoChrono splitter, one clock:** run HC continuously on a dedicated stem worker while enabled
  (no stop/`reset()` on scene transitions), producing `vocals`, `accompaniment`, and delay-aligned `original_delayed`
  indexed by the same source sample time. Calibrate lag by cross-correlation. Keep model inference off the audio
  mixer/write thread; mixer only mixes precomputed aligned rings, writes fixed-size blocks continuously, and never
  repeats stale audio on underrun (advance/fade and count underruns).
- **Keep servers loaded:** never stop/unload Whisper/MT/TTS on scene changes. Fade/clear queued lyric TTS on
  entering `music_performance` using per-cue scene/segment metadata so real post-transition speech is not lost.
- **Whisper input and guards:** Whisper receives **original PCM**, not the stem (stem-fed ASR only as separate
  offline experiment). Active policy stays **B8**; **B0–B7 frozen** — VAD segmentation changes do not rewrite
  `WhisperPolicy` snapshots (a Whisper decode change needs new ID **B9** + baseline-registry row). Compute B8
  label speech-veto from the exact segment interval's speech overlap, not a global last-2 s window. No generic
  runtime phrase blocklists beyond B8's narrow frozen whole-string source-label guard. Handle `text_guards`
  overlap resets and duplicate memory deliberately on music↔speech transitions, with tests.
- **Loudness / balance:** do not scale TTS 1:1 to raw mixture RMS (music contaminates it and quiet/loud sources
  pull TTS off target). Use consistent perceptual TTS normalization plus bounded source-level follow; hold-duck
  across **playing + pending/queued speech** with release tail so background never surges between sentences
  (`speech_over_music` original bed ~0.16; speech-only accompaniment bed held similarly). Log applied gain dB and
  resulting TTS/bed active dBFS. Do not reset chunk ramp on isolated no-speech skips under
  HarmoChrono/speech-guided/scene routing (avoid `3.6→5.4→3.6` churn); log v2 Stem Bus underruns/drops/discontinuities.
- **Evidence on failures:** keep rolling source capture ring and auto-save rate-limited incident bundles
  (`source_stereo.wav`, `source_mono16k.wav`, `events.jsonl`, `metadata.json`) into untracked installed
  `recordings/incidents/...` on quiet-speech-without-chunks, raw-layer-without-music, or raw-layer-overlap events.
  Also save review clips per the general rule above.
- **Docs/UI consistency:** user-facing labels, `(i)` cards, `README.md`, and logs must describe the behavior the
  selected backend actually runs (HarmoChrono `Pass through music` = original music *instead of* dub on music
  scenes; Demucs legacy behavior stated accurately until migrated). Translate all UI strings/info-card bodies
  into all 10 non-English UI languages when shipped.
- **Licensing:** HarmoChrono weights are **CC-BY-NC-SA-4.0** (non-commercial; package code Apache-2.0). Optional
  local use is fine with notice; **never silently bundle non-commercial weights into release ZIPs or enable
  weights by default download without notice**. Check every singing-model license before release bundling.

### Stage order and gates (summary — full gates in M4 of the doc)

1. **Stage 1 first:** speech-guided FireRed speech-probability chunking on original PCM (preserve silence/maxseg/
   ramp/Post Silence), exact segment metrics, segment-overlap B8 veto, incident ring bundles. Prove offline on
   attenuated quiet speech (~-52 to -55 dBFS, exact-text references) with ≥98% recall (or baseline clean−2 pp) and
   transcript F1 within 0.02 of clean control, no added music/singing speech segments, then live user A/B.
2. **Stage 2:** continuous aligned Stem Bus behind internal flag, fake-separator unit tests + lag calibration ≤1 ms
   error, HC hop p95 <10 ms, zero buffer underruns in idle-GPU soak before switching routing.
3. **Stage 3:** two-axis `music_scene.py` pure state machine + TTS queue transition handling. Run offline simulator
   on labeled phone/no-music, speech+music, lyric music/chant, and transition clips; pre-register numeric thresholds
   from baseline simulation before promotion. Required targets: 0.0 s raw original background on phone/no-music,
   0.0 s raw vocal background under speech+music, no song+TTS overlap outside measured crossfade, ≥95% music-time
   preservation on labeled music-only. Then live A/B with What you Hear + Verbose and user ear verdict.
4. **Stage 4:** render 3 loudness/duck mix candidates with spoken English TTS for user ear choice, verify Vol/Bg across
   ranges, then sync/docs/i18n updates (user approves sync/restart).
5. **Stage 5 (deferred, ask user first):** melody-preserving lyric/singing dub research only.

All live safety, `bench_guard`, graceful close, temp/artifact, and release ask-first rules above apply in full.
Commits via `git-id.cmd`, push **`dev` only**; never move/push `main` or create tags/releases for this work.

## Release notes style

- Keep release notes **terse and user-facing**: describe what changed for users and why it matters, not internal implementation details or micro-changes.
- Do **not** enumerate minor UI/copy/info-card wording tweaks, small polish, or meta notes like “drops the X intro” or “mentions Y instead.” Those are noise and waste space.
- Collect all such small items into a single closing note at the **bottom** of the release notes: **“Other bug fixes and improvements.”** Do not expand it into a list unless a change materially affects users.
- Prefer one short bullet per meaningful change. Omit details that do not help someone decide to upgrade or understand behavior.
