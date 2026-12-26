#!/usr/bin/env python3
"""Build the portable release manifest (`latest.json`, schema 1) for a release.

Release layout (assets attached to a GitHub Release tagged vX.Y.Z):
  - OpenDub-<version>-app.zip             app files only (build with: git archive --format=zip -o ... <tag>)
  - OpenDub-runtime-<runtime-id>.zip      one versioned runtime (top-level python/ folder)
  - latest.json                           this manifest (upload to the same release)
  - OpenDub-<version>-win64-portable.zip  full offline/manual install ZIP (optional, recommended)
  - SHA256SUMS.txt                        checksums for the manual assets

Portable installs read:
  https://github.com/<repo>/releases/latest/download/latest.json

Example:
  python scripts/release_manifest.py --tag v0.2.0 \
    --app-archive outputs/OpenDub-0.2.0-app.zip \
    --runtime-archive outputs/OpenDub-runtime-cpython-3.12.16-win64.zip \
    --runtime-id cpython-3.12.16-win64 --runtime-python 3.12.16 \
    --out outputs/latest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "rugabunda/OpenDub"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_version(root: Path = ROOT) -> str:
    lines = (Path(root) / "VERSION").read_text(encoding="utf-8").splitlines()
    return lines[0].strip() if lines else ""


def build_manifest(app_version: str, app_archive: Path, app_url: str, notes_url: str = "",
                   runtime_archive: Path | None = None, runtime_id: str = "",
                   runtime_python: str = "", runtime_platform: str = "win64",
                   runtime_url: str = "", channel: str = "stable",
                   published_at: str | None = None) -> dict:
    app_archive = Path(app_archive)
    if not app_archive.is_file():
        raise FileNotFoundError(f"app archive not found: {app_archive}")
    manifest = {
        "schema": 1,
        "channel": channel,
        "published_at": published_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "app": {
            "version": str(app_version).strip(),
            "archive_url": str(app_url).strip(),
            "sha256": sha256_file(app_archive),
            "size": app_archive.stat().st_size,
            "notes_url": str(notes_url).strip(),
        },
    }
    if runtime_archive is not None:
        if not runtime_id.strip():
            raise ValueError("--runtime-id is required with --runtime-archive")
        runtime_archive = Path(runtime_archive)
        if not runtime_archive.is_file():
            raise FileNotFoundError(f"runtime archive not found: {runtime_archive}")
        manifest["runtime"] = {
            "id": runtime_id.strip(),
            "python": str(runtime_python or "").strip(),
            "platform": str(runtime_platform or "win64").strip().lower(),
            "archive_url": str(runtime_url).strip(),
            "sha256": sha256_file(runtime_archive),
            "size": runtime_archive.stat().st_size,
        }
    return manifest


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenDub portable release manifest (latest.json).")
    ap.add_argument("--tag", default="", help="release tag (e.g. v0.2.0); used for default GitHub asset URLs")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo for default URLs")
    ap.add_argument("--version", default="", help="app version (default: VERSION file)")
    ap.add_argument("--app-archive", required=True, help="app files ZIP (files at archive root)")
    ap.add_argument("--runtime-archive", default="", help="versioned runtime ZIP (top-level python/ folder)")
    ap.add_argument("--runtime-id", default="", help="immutable runtime ID, e.g. cpython-3.12.16-win64")
    ap.add_argument("--runtime-python", default="", help="Python version inside the runtime, e.g. 3.12.16")
    ap.add_argument("--runtime-platform", default="win64", help="runtime platform tag (default: win64)")
    ap.add_argument("--app-url", default="", help="override app archive download URL")
    ap.add_argument("--runtime-url", default="", help="override runtime archive download URL")
    ap.add_argument("--notes-url", default="", help="override release notes URL")
    ap.add_argument("--channel", default="stable", help="manifest channel (must be stable for portable clients)")
    ap.add_argument("--out", default="", help="output JSON path (default: stdout)")
    a = ap.parse_args()

    tag = a.tag.strip()
    version = a.version.strip() or read_version(ROOT)
    app_archive = Path(a.app_archive)
    rt_archive = Path(a.runtime_archive) if a.runtime_archive else None
    if tag:
        base = f"https://github.com/{a.repo}/releases/download/{tag}/"
        app_url = a.app_url or (base + app_archive.name)
        notes_url = a.notes_url or f"https://github.com/{a.repo}/releases/tag/{tag}"
        runtime_url = a.runtime_url or ((base + rt_archive.name) if rt_archive else "")
    else:
        app_url = a.app_url
        notes_url = a.notes_url
        runtime_url = a.runtime_url
    if not app_url:
        ap.error("pass --tag or --app-url")

    manifest = build_manifest(
        version, app_archive, app_url, notes_url=notes_url,
        runtime_archive=rt_archive, runtime_id=a.runtime_id,
        runtime_python=a.runtime_python, runtime_platform=a.runtime_platform,
        runtime_url=runtime_url, channel=a.channel)
    if a.out:
        _atomic_write_json(Path(a.out), manifest)
        print(f"wrote {a.out}: app {version} ({manifest['app']['size']} bytes)"
              + (f", runtime {manifest['runtime']['id']}" if "runtime" in manifest else ""))
    else:
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
