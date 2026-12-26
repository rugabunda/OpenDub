#!/usr/bin/env python3
"""Build and preflight-validate the portable release manifest (`latest.json`, schema 1).

Release layout (assets attached to a GitHub Release tagged vX.Y.Z):
  - OpenDub-<version>-win64-portable.zip  full offline/manual install ZIP (the ONE manual download)
  - OpenDub-<version>-patch-only.zip      automatic updater payload: app files without assets/ (manifest `app`)
  - OpenDub-<version>-assets-only.zip     optional updater payload: assets/ tree (manifest `assets`; skipped when digest matches)
  - OpenDub-<version>-runtime-only.zip    optional updater payload: runtime.json + python/ (manifest `runtime`)
  - latest.json                           this manifest (upload to the same release; non-prerelease tag)
  - SHA256SUMS.txt                        checksums for every downloadable non-source release asset

Updater payload naming is mandatory: always `OpenDub-<version>-patch-only.zip` / `-assets-only.zip` /
`-runtime-only.zip` (never `-app.zip`, `-assets.zip`, or `OpenDub-runtime-<id>.zip`). The manifest's internal
schema-1 keys remain `app`, `assets`, and `runtime`; the filenames are what users see.

Runtime archive metadata (`runtime.json` at archive root; extracted to runtime/runtimes/<id>/runtime.json):
  {"id": "cpython-3.12.16-win64", "python": "3.12.16", "requirements_sha256": "<sha256 of requirements.txt>"}

Release example (from the tagged commit):
  git archive --format=zip -o outputs/OpenDub-full.zip v0.1.2
  python scripts/release_manifest.py --split-archive outputs/OpenDub-full.zip \
    --app-out outputs/OpenDub-0.1.2-patch-only.zip --assets-out outputs/OpenDub-0.1.2-assets-only.zip
  python scripts/release_manifest.py --tag v0.1.2 \
    --app-archive outputs/OpenDub-0.1.2-patch-only.zip \
    --assets-archive outputs/OpenDub-0.1.2-assets-only.zip \
    --runtime-archive outputs/OpenDub-0.1.2-runtime-only.zip \
    --runtime-id cpython-3.12.16-win64 --runtime-python 3.12.16 \
    --out outputs/latest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import updater

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "rugabunda/OpenDub"


def sha256_file(path: Path) -> str:
    return updater._sha256_file(Path(path))


def read_version(root: Path = ROOT) -> str:
    lines = (Path(root) / "VERSION").read_text(encoding="utf-8").splitlines()
    return lines[0].strip() if lines else ""


def _scan_zip(path: Path) -> dict:
    """Validate entry paths/symlinks/duplicates; return {rel_posix: ZipInfo} for files."""
    files = {}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            rel = updater._safe_rel(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symlink in archive: {info.filename}")
            if info.is_dir() or not rel:
                continue
            if rel in files:
                raise ValueError(f"duplicate archive entry: {rel}")
            files[rel] = info
    return files


def _zip_entry_sha(zf, info) -> str:
    h = hashlib.sha256()
    with zf.open(info) as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_app_archive(app_archive: Path, app_version: str) -> dict:
    app_archive = Path(app_archive)
    if not app_archive.is_file():
        raise FileNotFoundError(f"app archive not found: {app_archive}")
    files = _scan_zip(app_archive)
    for required in ("opendub.pyw", "VERSION", "requirements.txt"):
        if required not in files:
            raise ValueError(f"app archive missing {required}")
    for rel in files:
        top = rel.split("/")[0]
        if top in updater.RESERVED_APP_TOP or rel in updater.RESERVED_APP_FILES:
            raise ValueError(f"app archive contains reserved path: {rel}")
    with zipfile.ZipFile(app_archive) as zf:
        ver = zf.read(files["VERSION"]).decode("utf-8", "replace").splitlines()
        ver = ver[0].strip() if ver else ""
        if ver != str(app_version).strip():
            raise ValueError(f"app archive VERSION {ver!r} does not match --version {app_version!r}")
        req_sha = _zip_entry_sha(zf, files["requirements.txt"])
    assets = [r for r in files if r == "assets" or r.startswith("assets/")]
    return {"files": set(files), "requirements_sha256": req_sha, "has_assets": bool(assets)}


def validate_assets_archive(assets_archive: Path) -> str:
    assets_archive = Path(assets_archive)
    if not assets_archive.is_file():
        raise FileNotFoundError(f"assets archive not found: {assets_archive}")
    files = _scan_zip(assets_archive)
    if not files:
        raise ValueError("assets archive is empty")
    pairs = []
    with zipfile.ZipFile(assets_archive) as zf:
        for rel, info in files.items():
            if not rel.startswith("assets/"):
                raise ValueError(f"assets archive contains non-assets path: {rel}")
            sub = rel[len("assets/"):]
            if not sub:
                raise ValueError(f"invalid assets entry: {rel}")
            pairs.append((sub, _zip_entry_sha(zf, info)))
    return updater._digest_pairs(pairs)


def validate_runtime_archive(runtime_archive: Path, runtime_id: str, runtime_platform: str,
                             expected_req_sha: str | None = None) -> dict:
    runtime_archive = Path(runtime_archive)
    if not runtime_archive.is_file():
        raise FileNotFoundError(f"runtime archive not found: {runtime_archive}")
    if not updater.RUNTIME_ID_RE.match(str(runtime_id or "")):
        raise ValueError(f"invalid --runtime-id: {runtime_id!r}")
    files = _scan_zip(runtime_archive)
    if "runtime.json" not in files:
        raise ValueError("runtime archive missing runtime.json (id, python, requirements_sha256)")
    with zipfile.ZipFile(runtime_archive) as zf:
        try:
            meta = json.loads(zf.read(files["runtime.json"]).decode("utf-8"))
        except Exception as e:
            raise ValueError(f"runtime archive runtime.json unreadable: {e}")
    if not isinstance(meta, dict):
        raise ValueError("runtime archive runtime.json is not a JSON object")
    if str(meta.get("id") or "").strip() != runtime_id:
        raise ValueError(f"runtime.json id {meta.get('id')!r} does not match --runtime-id {runtime_id!r}")
    req_sha = str(meta.get("requirements_sha256") or "").strip().lower()
    if not updater.re.match(r"^[0-9a-f]{64}$", req_sha):
        raise ValueError("runtime.json missing/invalid requirements_sha256")
    if expected_req_sha is not None and req_sha != expected_req_sha.lower():
        raise ValueError("runtime archive requirements_sha256 does not match app archive requirements.txt "
                         "(build a new runtime for changed requirements)")
    py_files = [r for r in files if r.startswith("python/")]
    if not py_files:
        raise ValueError("runtime archive missing python/ folder")
    plat = str(runtime_platform or "win64").strip().lower()
    if plat.startswith("win"):
        if not any(r in files for r in ("python/pythonw.exe", "python/python.exe")):
            raise ValueError("runtime archive missing python/pythonw.exe (or python.exe)")
    elif not any(r.endswith("/python3") for r in py_files):
        raise ValueError("runtime archive missing python3 executable")
    return meta


def split_app_assets_zip(full_zip: Path, app_out: Path, assets_out: Path) -> dict:
    """Split a full git-archive zip into app files (no assets/) and an assets/ archive."""
    full_zip = Path(full_zip)
    app_out = Path(app_out)
    assets_out = Path(assets_out)
    if not full_zip.is_file():
        raise FileNotFoundError(f"archive not found: {full_zip}")
    app_out.parent.mkdir(parents=True, exist_ok=True)
    assets_out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"app": 0, "assets": 0}
    seen = set()
    with zipfile.ZipFile(full_zip) as src, \
            zipfile.ZipFile(app_out, "w", zipfile.ZIP_DEFLATED) as za, \
            zipfile.ZipFile(assets_out, "w", zipfile.ZIP_DEFLATED) as zs:
        for info in src.infolist():
            rel = updater._safe_rel(info.filename)
            if info.is_dir() or not rel:
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symlink in archive: {info.filename}")
            if rel in seen:
                raise ValueError(f"duplicate archive entry: {rel}")
            seen.add(rel)
            is_asset = rel == "assets" or rel.startswith("assets/")
            target = zs if is_asset else za
            ni = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            ni.external_attr = info.external_attr
            ni.compress_type = zipfile.ZIP_DEFLATED
            with src.open(info) as f:
                data = f.read()
            target.writestr(ni, data)
            counts["assets" if is_asset else "app"] += 1
    return counts


def build_manifest(app_version: str, app_archive: Path, app_url: str, notes_url: str = "",
                   runtime_archive: Path | None = None, runtime_id: str = "",
                   runtime_python: str = "", runtime_platform: str = "win64",
                   runtime_url: str = "", assets_archive: Path | None = None,
                   assets_url: str = "", channel: str = "stable",
                   published_at: str | None = None) -> dict:
    app_archive = Path(app_archive)
    if not app_archive.is_file():
        raise FileNotFoundError(f"app archive not found: {app_archive}")
    if not str(app_url or "").strip():
        raise ValueError("app archive URL is required")
    app_info = validate_app_archive(app_archive, app_version)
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
            "requirements_sha256": app_info["requirements_sha256"],
        },
    }
    if assets_archive is not None:
        if app_info["has_assets"]:
            raise ValueError("app archive must not include assets/ when --assets-archive is given; "
                             "build it with --split-archive")
        assets_archive = Path(assets_archive)
        digest = validate_assets_archive(assets_archive)
        if not str(assets_url or "").strip():
            raise ValueError("assets archive URL is required with --assets-archive")
        manifest["assets"] = {
            "digest": digest,
            "archive_url": str(assets_url).strip(),
            "sha256": sha256_file(assets_archive),
            "size": assets_archive.stat().st_size,
        }
    if runtime_archive is not None:
        if not runtime_id.strip():
            raise ValueError("--runtime-id is required with --runtime-archive")
        runtime_archive = Path(runtime_archive)
        meta = validate_runtime_archive(runtime_archive, runtime_id.strip(), runtime_platform,
                                        expected_req_sha=app_info["requirements_sha256"])
        if not str(runtime_url or "").strip():
            raise ValueError("runtime archive URL is required with --runtime-archive")
        manifest["runtime"] = {
            "id": runtime_id.strip(),
            "python": str(runtime_python or meta.get("python") or "").strip(),
            "platform": str(runtime_platform or "win64").strip().lower(),
            "archive_url": str(runtime_url).strip(),
            "sha256": sha256_file(runtime_archive),
            "size": runtime_archive.stat().st_size,
            "requirements_sha256": str(meta["requirements_sha256"]).strip().lower(),
        }
    updater.validate_manifest(manifest)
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
    ap.add_argument("--split-archive", default="", help="split a full git-archive zip into app/assets archives and exit")
    ap.add_argument("--app-out", default="", help="output app zip for --split-archive")
    ap.add_argument("--assets-out", default="", help="output assets zip for --split-archive")
    ap.add_argument("--tag", default="", help="release tag (e.g. v0.1.2); used for default GitHub asset URLs")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo for default URLs")
    ap.add_argument("--version", default="", help="app version (default: VERSION file)")
    ap.add_argument("--app-archive", default="", help="app files ZIP (files at archive root; no assets/ if --assets-archive)")
    ap.add_argument("--assets-archive", default="", help="optional assets/ ZIP (top-level assets/ folder)")
    ap.add_argument("--runtime-archive", default="", help="versioned runtime ZIP (runtime.json + python/)")
    ap.add_argument("--runtime-id", default="", help="immutable runtime ID, e.g. cpython-3.12.16-win64")
    ap.add_argument("--runtime-python", default="", help="Python version inside the runtime, e.g. 3.12.16")
    ap.add_argument("--runtime-platform", default="win64", help="runtime platform tag (default: win64)")
    ap.add_argument("--app-url", default="", help="override app archive download URL")
    ap.add_argument("--assets-url", default="", help="override assets archive download URL")
    ap.add_argument("--runtime-url", default="", help="override runtime archive download URL")
    ap.add_argument("--notes-url", default="", help="override release notes URL")
    ap.add_argument("--channel", default="stable", help="manifest channel (portable clients accept stable only)")
    ap.add_argument("--out", default="", help="output JSON path (default: stdout)")
    a = ap.parse_args()

    if a.split_archive:
        if not a.app_out or not a.assets_out:
            ap.error("--split-archive requires --app-out and --assets-out")
        counts = split_app_assets_zip(Path(a.split_archive), Path(a.app_out), Path(a.assets_out))
        print(f"split {a.split_archive}: app={counts['app']} files -> {a.app_out}; "
              f"assets={counts['assets']} files -> {a.assets_out}")
        return 0

    if not a.app_archive:
        ap.error("--app-archive is required unless --split-archive is used")
    tag = a.tag.strip()
    version = a.version.strip() or read_version(ROOT)
    app_archive = Path(a.app_archive)
    assets_archive = Path(a.assets_archive) if a.assets_archive else None
    rt_archive = Path(a.runtime_archive) if a.runtime_archive else None
    base = f"https://github.com/{a.repo}/releases/download/{tag}/" if tag else ""
    if tag:
        app_url = a.app_url or (base + app_archive.name)
        notes_url = a.notes_url or f"https://github.com/{a.repo}/releases/tag/{tag}"
        assets_url = a.assets_url or ((base + assets_archive.name) if assets_archive else "")
        runtime_url = a.runtime_url or ((base + rt_archive.name) if rt_archive else "")
    else:
        app_url = a.app_url
        notes_url = a.notes_url
        assets_url = a.assets_url
        runtime_url = a.runtime_url
    if not app_url:
        ap.error("pass --tag or --app-url")
    if assets_archive is not None and not assets_url:
        ap.error("pass --tag or --assets-url")

    manifest = build_manifest(
        version, app_archive, app_url, notes_url=notes_url,
        runtime_archive=rt_archive, runtime_id=a.runtime_id,
        runtime_python=a.runtime_python, runtime_platform=a.runtime_platform,
        runtime_url=runtime_url, assets_archive=assets_archive,
        assets_url=assets_url, channel=a.channel)
    if a.out:
        _atomic_write_json(Path(a.out), manifest)
        print(f"wrote {a.out}: app {version} ({manifest['app']['size']} bytes)"
              + (", assets" if "assets" in manifest else "")
              + (f", runtime {manifest['runtime']['id']}" if "runtime" in manifest else ""))
    else:
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
