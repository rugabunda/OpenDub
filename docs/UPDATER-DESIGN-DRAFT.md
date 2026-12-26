# Auto-update, releases, and portable runtime architecture — DRAFT

**Status:** design notes / open questions (2026-12-26). Nothing here is implemented or decided. For how updates currently behave, see [Updating and syncing an installed copy](../README.md#updating-and-syncing-an-installed-copy). Keep this file updated as decisions are made.

## Current behavior (v0.1.1)

- **Source checkout / synced install:** `scripts/updater.py` resolves a git source checkout, fetches `origin/<current branch>`, optionally runs `git pull --ff-only` when the tracked tree is clean, then copies changed non-ignored app files into the installed folder via `scripts/sync_installed.py`. It has no tag, SemVer, branch-policy, or GitHub Release awareness.
- **Portable ZIP (`OpenDub-0.1.1-win64-portable.zip`):** contains source plus `runtime\python` (CPython 3.12.16, Tcl/Tk, all Python dependencies), with no `.git` and no `.opendub-build.json`. Its footer has no update source, so updates are manual (download a new ZIP).
- **Sync exclusions today:** `.git`, `.venv`, `__pycache__`, `tmp`, `models`, `llama-cpp`, `llama-cpp-linux`, `outputs`, `_clips`, `.pyc/.pyo/.log`. `runtime/` is not yet an excluded/package-managed boundary because it has only existed in the portable archive, not in the repo layout.
- **Update scheduling:** checks run ~3 s after launch and every 4 h; `auto_update` defaults to off (check only). Auto-update is opt-in.
- **Models and runtimes:** Qwen3-TTS, Hy-MT3, Whisper, Demucs, gender-classifier, polyvoice models and `llama.cpp` binaries are managed by **Setup / Models…**; they are not part of app-code sync.
- **Branches:** `dev` is for development/testing before merges to `main`; release tags (`v0.1.1`) sit on `main`. The git updater currently follows whatever branch the source checkout is on, not a configured channel.

## Why this needs an early decision

1. **Portable users have no update path.** v0.1.1 does not contain release-aware code, so any future automatic updater can only take over after one manual ZIP replacement (or a small launcher-side updater shipped separately first).
2. **Running files cannot be replaced in place.** `runtime\python\pythonw.exe` and loaded DLLs/extensions are locked while the app runs. Runtime updates must stage into a new folder and activate at next start, or run a helper outside the locked runtime.
3. **Runtime, app code, and models have different lifecycles.** App code changes often and is small; the bundled Python runtime/wheels change rarely and are large; models are multi-GB and user-managed. Mixing them recreates the exact “redownload everything” / accidental-deletion failure mode.
4. **Branches are not release channels.** `dev` must not leak into installed installs or portable builds; release consumers need a stable pointer.
5. **Storage isn't free.** Keeping old runtimes for rollback adds ~570 MB per runtime version unless bounded (e.g. keep current + previous).

## Goals for the eventual updater

- Safe, explicit, and reversible; never delete/overwrite models, `llama-cpp`, config, outputs, custom clips, or user data.
- No admin rights; work offline or with flaky networks (resume/retry/stage, no half-updated runnable state).
- Integrity checks on every downloaded artifact (SHA-256, HTTPS, and a stable manifest); no arbitrary post-install scripts.
- Stable channel for normal installs, opt-in dev channel; never auto-cross channels or branch unexpectedly.
- Two install kinds:
  - **Source/git install:** branch-aware git updates + app-file sync; optional venv rebuild when `requirements.txt`/lock changes.
  - **Portable install:** release-manifest driven app + runtime updates without requiring Python, pip, or Git.
- Clear version display and release notes; user can decline, and auto-update is off by default.

## Candidate design (not final)

### 1. Version and channel identity

- Add a single authoritative app version (e.g. `VERSION` file or `__version__`) matching the Git tag without the `v`, plus runtime version.
- Separate channels visually: `stable` (Release assets/latest manifest) and `dev` (opt-in only; manual ZIP or source checkout). A local build records its channel.

### 2. Source-checkout updates

- Prefer an explicit `update_branch` (default `main`, optionally set to `dev` in dev configs) instead of implicitly using the checkout's current branch. This prevents switching a working tree to `dev` from redirecting installed copies onto unreleased code.
- Keep `origin` fetch / behind-ahead reporting and `--ff-only` pull only when clean and attached.
- After pull, compare pinned `requirements.txt`/lock hash with the last successful value; only then update `.venv` with the matching Python 3.12 runtime. Never use generic file sync for `.venv`.
- Reuse `sync_installed.py` for app files only; extend exclusions to cover `runtime/` and update artifacts.

### 3. Portable release updates (manifest)

- Publish a small machine-readable manifest with each stable Release, e.g. at a stable URL such as a `latest.json` release asset (or GitHub API as fallback), containing: schema version, app version/channel, notes URL, app-file archive URL + SHA-256, and optional runtime archive metadata (`python` version, URL, SHA-256, supported platform/arch).
- Update flow:
  1. Fetch manifest, compare versions; show availability (manual or auto).
  2. Download app and/or runtime archive into `tmp/updates/`; verify SHA-256 and safe extraction paths.
  3. Stage app files; update runtime into a **new versioned directory**, not over the running `runtime/python`.
  4. At next launch, a tiny launcher/bootstrap layer activates the new runtime pointer; keep previous runtime for rollback until the new one starts successfully.
  5. Cleanup old staged/previous runtimes with a bounded retention policy.
- Schema, hosting URL, and rollback layout are deliberately **undecided**.

### 4. Runtime layout transition

Current v0.1.1 portable layout: `runtime/python/pythonw.exe`.

Possible future layout: `runtime/runtimes/<python-version>/...` + `runtime/state.json` (active version), with launchers reading `state.json` and falling back to `runtime/python`. Any launcher change must remain compatible with already-distributed v0.1.1 ZIPs; the first release-manifest updater needs a bootstrap path from the old layout.

### 5. Release workflow

- Regular work stays on `dev`; tested changes fast-forward into `main`.
- Tag stable releases as `vX.Y.Z`; produce reproducible portable ZIP + `SHA256SUMS.txt` + manifest; never overwrite/retag published releases.
- Keep full portable ZIP available for offline/manual installs even after manifest updates exist.
- Do not bundle models in release assets by default; Setup / Models remains the model manager.

## Open decisions

- Manifest source: static release asset (`latest.json`) vs GitHub Releases API vs both; what is the stable URL before a release exists?
- Manifest signing: SHA-256 + HTTPS sufficient, or add minisign/Sigstore?
- Runtime layout: versioned dirs + state pointer vs helper process swapping `runtime/python` on exit. Where does the bootstrap launcher live, and how are executable locks handled on Windows?
- First updater migration: how do v0.1.1 portable users get the first release-aware update? (Likely one manual ZIP replacement, documented clearly.)
- Source channel behavior: default `main` with explicit `update_branch`; should `auto_update` allow `dev` at all?
- Version source of truth: `VERSION` file, Python constant, or derived from Git tag/build metadata.
- Release asset granularity: app archive separate from runtime archive, or one full ZIP for small releases? What rollback retention (previous runtime only)?
- Model/runtime migration when minimum runtime changes; minimum supported app version for updaters.

## Suggested near-term steps (when implementation starts)

1. Decide and freeze manifest v1 schema + stable URL + version source.
2. Add `runtime/` to sync exclusions and launcher version-pointer support before embedding a runtime in the repo layout.
3. Add branch-aware `update_branch` and explicit version/channel display.
4. Implement portable manifest updater and staged runtime swap; test clean VM, rollback, interrupted download, and v0.1.1-layout migration.
5. Refresh this document into an accepted design and update README; keep this draft linked until then.
