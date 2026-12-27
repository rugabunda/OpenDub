# Update, release, and portable runtime architecture

**Status:** implemented and shipped in `v0.1.2` (2026-12-26). For user-facing behavior and commands see [Updating and syncing an installed copy](../README.md#updating-and-syncing-an-installed-copy).

## Two update paths

`scripts/updater.py` picks the path automatically:

1. **Source git checkout / synced install** (when a git repository is found through `update_repo`, `OPENDUB_UPDATE_REPO`, the app folder's `.git`, or `.opendub-build.json`): `git fetch` the current branch, optionally `git pull --ff-only` when the tracked tree is clean and attached, then sync changed app files through `scripts/sync_installed.py`. Incremental git deltas make this the quickest path. `runtime/` is excluded from sync. Availability counts runtime files only (`sync_installed.is_runtime_file`): docs, notes, `.gitignore`, and dev-only helper scripts ride along with an app update but do not trigger **Update available** on their own.
2. **Portable install** (no git source, `runtime/` present): fetch the published release manifest, compare versions/digests, download SHA-256-verified archives, stage app/assets files, and install changed runtimes into versioned directories.

Both paths run in the footer **Check for updates** / **Install update** controls, auto-check ~3 s after launch and every 4 hours, and support opt-in **Auto-update** (default off). A restart is always required for new Python code; runtime switching takes effect on the next launch through the normal launcher. After an update applies, OpenDub asks **Restart Now?** (Yes/No): **Yes** closes cleanly and relaunches through the launcher after the old instance releases its lock; **No** leaves the update installed with a **Restart now** footer button for later.

## Version identity and manifest

- **`VERSION`** at the app root is the single app-version source (`0.1.2`), matching the release tag without `v`. App archives must contain `VERSION` matching the manifest; `VERSION` is copied last so a partial apply never advertises the new version.
- **Manifest URL:** `update_manifest_url` config → `OPENDUB_UPDATE_MANIFEST` → `https://github.com/rugabunda/OpenDub/releases/latest/download/latest.json`.
- **Schema 1, stable only:** `schema` must be `1`; `channel` must be `stable` (non-stable manifests are rejected, so `dev` never reaches portable installs).
- **Version ordering:** SemVer-style; `+build` metadata is ignored for precedence, dotted prerelease identifiers compare numerically when numeric, numeric identifiers sort below alphanumeric.
- **Trust model:** HTTPS plus SHA-256 (and size when present) verification of every downloaded archive from the manifest. The manifest itself is not separately signed yet; GitHub TLS is the current trust root. Adding minisign/Sigstore later can wrap the same schema.

```json
{
  "schema": 1,
  "channel": "stable",
  "published_at": "2026-12-26T00:00:00Z",
  "app": {
    "version": "0.1.2",
    "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-patch-only.zip",
    "sha256": "<64 lowercase hex>",
    "size": 123456,
    "notes_url": "https://github.com/rugabunda/OpenDub/releases/tag/v0.1.2",
    "requirements_sha256": "<64 hex sha256 of requirements.txt>"
  },
  "assets": {
    "digest": "<64 hex assets/ tree digest>",
    "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-assets-only.zip",
    "sha256": "<64 lowercase hex>",
    "size": 8123456
  },
  "runtime": {
    "id": "cpython-3.12.16-win64",
    "python": "3.12.16",
    "platform": "win64",
    "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-runtime-only.zip",
    "sha256": "<64 lowercase hex>",
    "size": 209484071,
    "requirements_sha256": "<64 hex; must equal app.requirements_sha256>"
  }
}
```

`assets` and `runtime` are optional. Platforms use `win64` (Windows x64), or `linux-x86_64` later; a runtime whose platform does not match is ignored. Manifest validation rejects app/runtime `requirements_sha256` mismatches so an app cannot require different wheels than its paired runtime.

- **`assets.digest`** is a deterministic hash over `(relative path under assets/, sha256 of file)` pairs sorted by path (see `updater._digest_pairs` / `release_manifest.validate_assets_archive`). This lets code-only updates skip re-downloading the ~8.5 MB static `assets/` tree (voice clips/demo media) unless it changed.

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
      <runtime-id>/
        runtime.json               # {"id": "...", "python": "...", "requirements_sha256": "..."}
        python/...                 # CPython standalone + wheels (top-level python/ inside archive)
    python/                        # legacy v0.1.1-only layout fallback (never created by the new updater)
```

Launchers (`OpenDub.vbs`, `OpenDub.cmd`, `opendub.sh`) resolve:

1. `runtime/active.txt` → `runtime/runtimes/<id>/python/pythonw.exe` (or `bin/python3` on Linux)
2. `runtime/previous.txt` → same layout (rollback/fallback)
3. legacy `runtime/python/...`
4. `.venv`, environment override, standard Python installs, `py` launcher, PATH

The new portable ZIP should ship `runtime/runtimes/<id>/python/` + `runtime.json` + `runtime/active.txt` (no legacy `runtime/python`).

## Portable check/update flow

- **Check:** read `VERSION`, fetch/validate manifest, compare app version, compare manifest runtime `id` with `runtime/active.txt` (when platform matches), verify active `runtime.json` requirements hash when present, and compare `assets.digest` with the local `assets/` tree digest. Reports app/assets/runtime updates separately. If the manifest check fails offline/404, check-only mode keeps the previous footer status (error still logged); apply failures show "Update failed".
- **Download:** stream into `tmp/updates/` with a resumable `.part` file (HTTP Range when supported). A leftover `.part` whose SHA-256/size already match is promoted without network; on HTTP 416 the `.part` is deleted and a fresh full download is attempted. Verify SHA-256 and size, then move into place. Checksum/size mismatches delete `.part`.
- **Patch-only archive (`OpenDub-<version>-patch-only.zip`, manifest `app`):** extract into `tmp/updates/` staging after rejecting unsafe paths (absolute, `..`, drive prefixes, symlinks, oversized expansion) and reserved top-level paths/files (`runtime`, `models`, `llama-cpp*`, `outputs`, `_clips`, `tmp`, `.git`, `.venv`, `opendub-config.json`, `.opendub-build.json`). Validate `opendub.pyw` and `VERSION` content; copy changed files atomically, with `VERSION` last. Split release workflow builds patch-only archives without `assets/` (files at archive root).
- **Assets-only archive (optional, `OpenDub-<version>-assets-only.zip`, manifest `assets`):** downloaded only when `assets.digest` differs; entries must all live under `assets/`, staged and copied atomically (unchanged files skipped).
- **Runtime-only archive (optional, `OpenDub-<version>-runtime-only.zip`, manifest `runtime`):** top-level `runtime.json` + `python/`, extracted into `runtime/runtimes/<id>/` via staging and atomic directory rename. Validates `runtime.json` id matches and `pythonw.exe`/`python.exe` (or Linux `python3`) exists. Writes `previous.txt` from the old active id, then `active.txt`; prunes older runtime dirs so at most active + previous remain. Legacy `runtime/python/` is untouched.
- **Ordering/failure safety:** all downloads are verified before anything is written; apply order is app files, assets, then runtime install/activation. If a copy fails after some files were replaced (`PartialApplyError`), the result reports `applied: true`, `available: false`, a `partial update applied ...` detail, and UI prompts restart + re-check; models/config/outputs are never corrupted.
- **Never touched:** `models/`, `llama-cpp/`, `llama-cpp-linux/`, `opendub-config.json`, `outputs/`, `_clips/`, `tmp/` data (other than update staging), legacy `runtime/python/`, `.venv/`, `.git/`. App/assets updates are additive (files removed from a newer release are not deleted from an existing folder).

## Release workflow

**Ask-first gate (mandatory):** releases are public and some actions are destructive. Before fast-forwarding `main`, tagging, creating/publishing/editing/deleting the GitHub release, uploading/replacing/renaming/deleting assets, changing `latest.json`/`SHA256SUMS.txt`, or editing published notes, show the user the exact plan and wait for explicit confirmation. The plan lists the version/tag, every asset name + size (and total upload size), which file is the single manual download, which files are updater-only, the release title and notes, manifest contents, and verification steps. Do the work in verifiable stages: build/verify locally, then publish only after the user's go. Do not run a silent multi-minute upload without warning the user of its size; if interrupted, inspect state, clean up orphaned `gh` processes, report, and ask before retrying. Never rename/delete published assets or edit published notes without confirmation unless the user explicitly asked for that exact fix.

1. Work on `dev`; update `VERSION` before the release; fast-forward `main`; tag `vX.Y.Z` (never move published tags).
   - Release notes are **incremental**: write only changes since the previous published release/tag (e.g. a `0.1.2` release lists only changes after `0.1.1`). Do not copy or carry forward previous release notes; older notes remain on their own release pages.
2. Full source archive: `git archive --format=zip -o outputs/OpenDub-full.zip vX.Y.Z`.
3. **Payload naming (mandatory from the start):** the manual download is `OpenDub-X.Y.Z-win64-portable.zip`; updater payloads are `OpenDub-X.Y.Z-patch-only.zip` (code; manifest `app`), optional `OpenDub-X.Y.Z-assets-only.zip` (manifest `assets`), and optional `OpenDub-X.Y.Z-runtime-only.zip` (manifest `runtime`). Never use `-app.zip`, `-assets.zip`, or `OpenDub-runtime-<id>.zip` — users must be able to tell a code patch payload from the full app.
4. Split into patch-only + assets-only archives: `python scripts/release_manifest.py --split-archive outputs/OpenDub-full.zip --app-out outputs/OpenDub-X.Y.Z-patch-only.zip --assets-out outputs/OpenDub-X.Y.Z-assets-only.zip`.
5. Runtime-only archive (only when needed): zip the runtime folder with top-level `runtime.json` and `python/` (e.g. `runtime/runtimes/<runtime-id>/runtime.json` + `python/`). `runtime.json` must contain `id`, `python`, and `requirements_sha256` = sha256 of `requirements.txt`. Runtime IDs are immutable; build a new ID when Python/wheels/requirements change.
6. Build manifest (preflight-validates paths, symlinks, `VERSION`, reserved paths, requirements hashes, assets digest, runtime id/executable):
   `python scripts/release_manifest.py --tag vX.Y.Z --app-archive outputs/OpenDub-X.Y.Z-patch-only.zip [--assets-archive outputs/OpenDub-X.Y.Z-assets-only.zip] [--runtime-archive outputs/OpenDub-X.Y.Z-runtime-only.zip] --runtime-id ... --runtime-python ... --out outputs/latest.json`
7. Attach to the GitHub Release the updater manifest and payloads (`latest.json`, `OpenDub-<version>-patch-only.zip`, and optional `-assets-only` / `-runtime-only` payloads only when the manifest references them), plus the full manual portable ZIP and `SHA256SUMS.txt`. The release must be non-prerelease so `/releases/latest/download/latest.json` resolves. Do not upload duplicate payloads the manifest does not reference (e.g. a runtime payload when the manifest omits `runtime`); the full portable ZIP already contains the runtime.
8. **Title vs body (mandatory — never duplicate the heading):**
   - The GitHub release **title** (`--title "OpenDub vX.Y.Z - ..."`) is the headline.
   - The release **body must not contain an H1 (`# ...`) or repeat the title** — GitHub renders the title above the body, so a leading H1 duplicates it.
   - `docs/RELEASE-NOTES-DRAFT.md` has **no H1**: its visible body starts with the upgrade callout or summary; strip the hidden internal `<!-- ... -->` metadata comment before publishing and pass the body with `--notes-file`.
   - Before/after publishing, verify the rendered fields:
     `gh release view vX.Y.Z --repo rugabunda/OpenDub --json name,body --jq '.name, (.body | split("\n")[0])'`
     The first body line must **not** start with `# `. If it does, edit the release body immediately (`gh release edit vX.Y.Z --notes-file ...`) and fix the draft/workflow note that allowed it.
   - Verify the release is published (not a draft), marked latest (non-prerelease), all referenced assets are `uploaded`, and `/releases/latest/download/latest.json` matches the local `outputs/latest.json` hash before declaring the release done.

## Bootstrap and rollback

- **Bootstrap:** `v0.1.1` portable ZIPs contain neither the manifest updater nor the new runtime layout, so users need **one manual replacement** with the new portable ZIP. From that build onward in-app updates work: code-only updates download a small patch-only archive (`OpenDub-<version>-patch-only.zip`, ~100s of KB), static assets are skipped when unchanged, and the ~200 MB runtime-only archive (`OpenDub-<version>-runtime-only.zip`) is downloaded only when the runtime ID changes.
- **Runtime rollback:** the previous runtime directory is kept and launchers fall back to it if the active runtime path is missing/incomplete. Optional manual rollback: write the previous id into `runtime/active.txt`. Automatic crash-loop rollback and app-version rollback (reinstalling the previous full ZIP) are not implemented yet.
- **Linux:** launcher pointer logic exists; shipping Linux portable archives/manifests is still future work.

## Open items

- Manifest signing (minisign/Sigstore) on top of HTTPS + SHA-256.
- Automatic crash-loop rollback and previous-app rollback.
- Deleting obsolete app files from previous versions safely.
- Removing/deprecating the legacy `runtime/python` fallback after all users have migrated.
