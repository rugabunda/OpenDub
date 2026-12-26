# AGENTS.md — OpenDub

Project rules for agents working in this repository. See also `docs/UPDATER.md` (release workflow, manifest, portable runtime) and `docs/RELEASE-NOTES-DRAFT.md` (draft notes for the next release).

## Branches, versions, and releases

- Develop on `dev`; release by fast-forwarding `main` to `dev`, then tagging `vX.Y.Z` matching `VERSION`. **Never move or delete a published tag** (including `v0.1.0`, `v0.1.1`, `v0.1.2`).
- Keep tracked files free of workstation-specific paths, credentials, or local config.
- Release notes are **incremental only**: list changes since the previous published tag. Never copy or carry forward older release notes.
- Run tests before tagging; never rewrite published releases or notes silently.

## Publishing a GitHub release (mandatory checklist)

Read `docs/UPDATER.md` → **Release workflow** before tagging or publishing, and follow it exactly. In particular:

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
- When a release mistake happens, update the relevant doc **and** this file's checklist in the same fix so it cannot recur.
