# Update, release, and portable runtime architecture

**Status:** implemented on `dev` (2026-12-26) for the next release (`VERSION` = `0.2.0`). For user-facing behavior and commands see [Updating and syncing an installed copy](../README.md#updating-and-syncing-an-installed-copy).

## Two update paths

`scripts/updater.py` picks the path automatically:

1. **Source git checkout / synced install** (when a git repository is found through `update_repo`, `OPENDUB_UPDATE_REPO`, the app folder's `.git`, or `.opendub-build.json`): `git fetch` the current branch, optionally `git pull --ff-only` when the tracked tree is clean and attached, then sync changed app files through `scripts/sync_installed.py`. Incremental git deltas make this the quickest path. `runtime/` is excluded from sync.
2. **Portable install** (no git source, `runtime/` present): fetch the published release manifest, compare versions, download SHA-256-verified archives, stage app files, and install changed runtimes into versioned directories.

Both paths run in the footer **Check for updates** / **Install update** controls, auto-check ~3 s after launch and every 4 hours, and support opt-in **Auto-update** (default off). A restart is always required for new Python code; runtime switching takes effect on the next launch through the normal launcher.

## Version identity and manifest

- **`VERSION`** at the app root is the single app-version source (`0.2.0`), matching the release tag without `v`. App archives must contain `VERSION` matching the manifest; `VERSION` is copied last so a partial apply never advertises the new version.
- **Manifest URL:** `update_manifest_url` config → `OPENDUB_UPDATE_MANIFEST` → `https://github.com/rugabunda/OpenDub/releases/latest/download/latest.json`.
- **Schema 1, stable only:** `schema` must be `1`; `channel` must be `stable` (non-stable manifests are rejected, so `dev` never reaches portable installs).
- **Trust model:** HTTPS plus SHA-256 (and size when present) verification of every downloaded archive from the manifest. The manifest itself is not separately signed yet; GitHub TLS is the current trust root. Adding minisign/Sigstore later can wrap the same schema.

```json
{
  "schema": 1,
  "channel": "stable",
  "published_at": "2026-12-26T00:00:00Z",
  "app": {
    "version": "0.2.0",
    "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.2.0/OpenDub-0.2.0-app.zip",
    "sha256": "<64 lowercase hex>",
    "size": 123456,
    "notes_url": "https://github.com/rugabunda/OpenDub/releases/tag/v0.2.0"
  },
  "runtime": {
    "id": "cpython-3.12.16-win64",
    "python": "3.12.16",
    "platform": "win64",
    "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.2.0/OpenDub-runtime-cpython-3.12.16-win64.zip",
    "sha256": "<64 lowercase hex>",
    "size": 209484071
  }
}
```

`runtime` is optional. Platforms use `win64` (Windows x64), or `linux-x86_64` later. A manifest runtime whose platform does not match the local platform is ignored.

## Portable layout

```text
OpenDub-<version>/
  opendub.pyw
  VERSION
  scripts/ ... assets/ ... docs/ ...
  runtime/
    active.txt                     # active runtime id (one line), e.g. cpython-3.12.16-win64
    previous.txt                   # previous runtime id (kept for fallback)
    runtimes/
      <runtime-id>/python/...      # CPython standalone + wheels (top-level python/ inside archive)
    python/                        # legacy v0.1.1-only layout fallback (never created by the new updater)
```

Launchers (`OpenDub.vbs`, `OpenDub.cmd`, `opendub.sh`) resolve:

1. `runtime/active.txt` → `runtime/runtimes/<id>/python/pythonw.exe` (or `bin/python3` on Linux)
2. `runtime/previous.txt` → same layout (rollback/fallback)
3. legacy `runtime/python/...`
4. `.venv`, environment override, standard Python installs, `py` launcher, PATH

The new portable ZIP should ship `runtime/runtimes/<id>/python/` plus `runtime/active.txt` (no legacy `runtime/python`).

## Portable check/update flow

- **Check:** read `VERSION`, fetch/validate manifest, compare app version (semver-like ordering: prereleases sort before the matching release), and compare manifest runtime `id` with `runtime/active.txt` when the platform matches. Report app updates and runtime updates separately.
- **Download:** stream into `tmp/updates/` with a resumable `.part` file (HTTP Range when supported), verify SHA-256 and size, then move into place. Checksum/size mismatches delete the `.part`.
- **App archive:** extract into `tmp/updates/` staging after rejecting unsafe paths (absolute, `..`, drive prefixes, symlinks, oversized expansion) and reserved top-level paths/files (`runtime`, `models`, `llama-cpp*`, `outputs`, `_clips`, `tmp`, `.git`, `.venv`, `opendub-config.json`, `.opendub-build.json`). Validate `opendub.pyw` and `VERSION` content; copy changed files atomically, with `VERSION` last. App archives are built from `git archive` (files at archive root).
- **Runtime archive:** top-level `python/` folder, extracted into `runtime/runtimes/<id>/python/` via a staging directory and atomic directory rename. Writes `previous.txt` from the old active id, then `active.txt`; prunes other `runtime/runtimes/*` directories so at most active + previous remain. Legacy `runtime/python/` is untouched.
- **Ordering/failure safety:** both downloads are verified before anything is written; app files apply first, then runtime install/activation. A failure reports `update failed: ...` without corrupting models/config/outputs; rerunning resumes/retries.
- **Never touched:** `models/`, `llama-cpp/`, `llama-cpp-linux/`, `opendub-config.json`, `outputs/`, `_clips/`, `tmp/` data (other than update staging), legacy `runtime/python/`, `.venv/`, `.git/`. App updates are additive (files removed from a newer app release are not deleted from an existing folder).

## Release workflow

1. Work on `dev`; update `VERSION` before the release; fast-forward `main`; tag `vX.Y.Z` (never move published tags).
2. App archive (root files only): `git archive --format=zip -o outputs/OpenDub-X.Y.Z-app.zip vX.Y.Z`.
3. Runtime archive: zip the runtime folder with a top-level `python/` (e.g. `runtime/runtimes/<runtime-id>/python` → `OpenDub-runtime-<runtime-id>.zip`). Runtime IDs are immutable; build a new ID when Python/wheels change.
4. Build manifest: `python scripts/release_manifest.py --tag vX.Y.Z --app-archive ... --runtime-archive ... --runtime-id ... --runtime-python ... --out outputs/latest.json`.
5. Attach to the GitHub Release: `latest.json`, app archive, runtime archive, full manual portable ZIP, `SHA256SUMS.txt`. The release must be non-prerelease so `/releases/latest/download/latest.json` resolves.

## Bootstrap and rollback

- **Bootstrap:** `v0.1.1` portable ZIPs contain neither the manifest updater nor the new runtime layout, so users need **one manual replacement** with the new portable ZIP. From that build onward in-app updates work (app-only updates download only the small app archive; runtime archive downloads only when the runtime ID changes).
- **Runtime rollback:** the previous runtime directory is kept and launchers fall back to it if the active runtime path is missing/incomplete. Optional manual rollback: write the previous id into `runtime/active.txt`. Automatic crash-loop rollback and app-version rollback (reinstalling the previous full ZIP) are not implemented yet.
- **Linux:** launcher pointer logic exists; shipping Linux portable archives/manifests is still future work.

## Open items

- Manifest signing (minisign/Sigstore) on top of HTTPS + SHA-256.
- Automatic crash-loop rollback and previous-app rollback.
- Deleting obsolete app files from previous versions safely.
- Removing/deprecating the legacy `runtime/python` fallback after all users have migrated.
