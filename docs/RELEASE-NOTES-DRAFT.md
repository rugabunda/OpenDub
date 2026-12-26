# Draft release notes — v0.1.2 (not yet published)

<!-- Internal draft metadata (not part of the published release body):
Status: working notes accumulated on `dev`; edit/prune before tagging. Latest published release is `v0.1.1`.
Scope: incremental only — list changes since the previous published release (`v0.1.1`). Do not copy or carry forward prior release notes (`v0.1.1`, `v0.1.0`, …); older notes stay on their own release pages.
-->

> ## ⚠ Upgrading from v0.1.1 — portable ZIP users must update manually once
>
> The `v0.1.1` portable ZIP predates the updater and **cannot auto-update to v0.1.2**.
> 1. Download `OpenDub-0.1.2-win64-portable.zip` and `SHA256SUMS.txt`, then extract to a new folder.
> 2. Copy over your data: `opendub-config.json`, `models\`, `llama-cpp\` / `llama-cpp-linux\`, `outputs\`, `_clips\`, and any custom files.
> 3. Run the new `OpenDub.vbs` or `OpenDub.cmd`.
>
> Source/git installs can update normally (`Check for updates` / `git pull`).
>
> **From v0.1.2 onward:** with Auto-update off (default), checks show **Update available** → click **Install update** → restart OpenDub. With Auto-update on, updates install at startup and every 4 h; restart to apply. Only changed app/assets/runtime pieces are downloaded (SHA-256 verified); models, config, outputs, and user files are never touched.

## Realtime clone (live speaker)

- New default **Voice** option **Realtime clone (live speaker)** clones the actual speaker from live captured audio instead of a saved clip.
- The previous built-in voice is renamed **Bundled voice (reference clip)** and remains selectable; configs that saved the old `Default voice (bundled)` selection move to Realtime clone on first load.
- Builds a per-session reference from speech-active audio only: VAD silence/pauses are trimmed, whole utterances are joined with short fades and silence gaps, level is normalized, and the profile grows to about 8 s (10 s speech hard cap) and then freezes for stable timbre.
- Works with **Different voice per speaker (diarization)**: one live profile per tracked speaker (up to 8 speakers; extra speakers fold into speaker 1). Chunks whose speaker cannot be identified reuse the previous live voice instead of updating speaker profiles, and profiles are namespaced per mode so toggling diarization cannot mix voices. With diarization off, one shared live profile follows the capture. In long sessions with more than 8 speakers, extra speakers fold into speaker 1 (`sid 0`) and keep reusing the voices locked earlier at the beginning of the session rather than creating new ones.
  - **Diarization off:** one shared profile grows with all captured speech until ~8 s, then freezes. Early chunks may shift, and with multiple speakers the voice may blend or skew toward whoever spoke most. No speaker IDs to misassign; lowest latency.
  - **Diarization on:** each tracked speaker's sliced turns build a separate profile (freeze ~8 s), and the voice switches as speakers change. Uncertain chunks reuse the last live voice without touching profiles. Correct when tracking is right; a bad merge/split or first-match ID can lock the wrong voice for the session. Polyvoice adds ~0.4–0.6 s CPU per 4 s chunk.
  - **Live toggle (no restart):** turning diarization on loads polyvoice lazily on the next chunk and starts per-speaker profiles from that point (no retroactive speaker history); turning it off returns to the separately kept shared profile. Overlapping speakers in one chunk still receive one TTS voice in either mode; gender matching is ignored/disabled while realtime clone is selected.
- Gender classification is skipped in this mode (**Match voice to speaker gender** is disabled): the dub follows the speaker's own live timbre, removing bank-voice gender misclassification/wobble.
- **Preview voice** does not synthesize for realtime clone; it explains there is no clip to preview yet.
- New **Clear voices** button next to Preview voice (with `(i)` card): clears live voice profiles and resets diarization speaker IDs/anchors live, so the next chunks rebuild voices from fresh speech without restarting.
- Each chunk log shows the active live reference (`→ live spk 1 (6.2s)`, `→ live voice (4.1s)`), and profiles log once when locked.

### Cost and efficiency

- The live profile itself adds little per-chunk work: gender classification is skipped (roughly **5 ms/chunk** saved), reference encoding is cached once the profile locks, and `/tts` already carried a similarly sized reference clip for preset voices, so TTS cost is unchanged.
- With **Different voice per speaker (diarization)** on, polyvoice adds about **0.4–0.6 s CPU per 4 s chunk** on the critical path before TTS (measured on a 12-core desktop). With diarization off (one shared live profile), realtime clone is the lowest-latency voice mode.
- Memory for up to 8 live profiles is about **4 MB**.

## Portable auto-updates (release manifest)

- Portable installs now check the published release manifest (`latest.json`, schema 1, stable channel only) from the footer like git installs; **Auto-update** remains opt-in.
- New footer **Changelog** button opens the release notes (`notes_url` from the manifest) or a GitHub compare/releases page for git source installs. Source git checks and update sync no longer flash console windows (git child processes use `CREATE_NO_WINDOW`).
- New app version is `0.1.2` (`VERSION` file). Portable updates download `OpenDub-<version>-app.zip` and verify SHA-256/size before applying changed app files atomically; models, config, outputs, llama.cpp runtimes and user files are never touched.
- Runtimes are versioned: `runtime/runtimes/<runtime-id>/python/` with `runtime/active.txt` / `runtime/previous.txt`. A runtime archive (~200 MB) is downloaded only when the manifest runtime ID changes; the previous runtime is kept for fallback and older runtimes are pruned. Launchers (`OpenDub.vbs`, `OpenDub.cmd`, `opendub.sh`) resolve active → previous → legacy `runtime/python` → `.venv` → system Python.
- Source git installs keep the faster incremental `git fetch/pull --ff-only` + changed-file sync path (`runtime/` is now excluded from sync).
- Added `scripts/release_manifest.py` to generate and preflight-validate `latest.json` for releases; documented schema, layout, security, release steps, and rollback limits in `docs/UPDATER.md`.
- App-only updates now use a split app archive (without static `assets/`); an optional `assets` archive downloads only when its tree digest changes, and runtime archives carry `runtime.json` tying the runtime to `requirements.txt`.
- Hardened updater: SemVer ordering (build metadata/prerelease identifiers), resumable downloads (valid leftover `.part` promoted; HTTP 416 recovery), partial-apply reporting (footer prompts restart/retry rather than misreporting "Update available"), check-only error status preservation, and release-manifest archive preflight checks.

## Loop guard fix

- `collapse_repeats` now collapses repeated consecutive sentence blocks anywhere after an intro, including sentences split by abbreviations or decimals (e.g. Whisper looping “The game is called Super Mario Bros. 3D.”), so repeated sentences are not dubbed multiple times.
