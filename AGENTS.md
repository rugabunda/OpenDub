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

## Release notes style

- Keep release notes **terse and user-facing**: describe what changed for users and why it matters, not internal implementation details or micro-changes.
- Do **not** enumerate minor UI/copy/info-card wording tweaks, small polish, or meta notes like “drops the X intro” or “mentions Y instead.” Those are noise and waste space.
- Collect all such small items into a single closing note at the **bottom** of the release notes: **“Other bug fixes and improvements.”** Do not expand it into a list unless a change materially affects users.
- Prefer one short bullet per meaningful change. Omit details that do not help someone decide to upgrade or understand behavior.
