#!/usr/bin/env python3
"""OpenDub update checker / updater.

Two update paths, chosen automatically:

1. Source git checkout / synced install (existing behavior): the source checkout is the source of
   truth. check() compares local app files with the installed copy and, if the checkout has an
   origin remote, fetches its current branch and counts commits behind. update() runs
   `git pull --ff-only` only when the checkout is clean and attached, then syncs changed app files
   into the installed copy.

2. Portable install (no git checkout; has a runtime/ folder): checks a published release manifest
   (`latest.json`, schema 1, stable channel only), verifies SHA-256 of the app and runtime archives,
   stages app files and installs runtimes into versioned `runtime/runtimes/<id>/` directories.
   Launchers read `runtime/active.txt` (falling back to `runtime/previous.txt` and the legacy
   `runtime/python/` layout). Models, llama.cpp runtimes, config, outputs and user files are never
   modified by either path.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import sync_installed

BUILD_FILE = sync_installed.BUILD_FILE
VERSION_FILE = "VERSION"
MANIFEST_SCHEMA = 1
PORTABLE_MANIFEST_URL = "https://github.com/rugabunda/OpenDub/releases/latest/download/latest.json"
DEFAULT_CHANGELOG_URL = "https://github.com/rugabunda/OpenDub/releases"
RUNTIME_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RESERVED_APP_TOP = {".git", ".venv", "runtime", "models", "llama-cpp", "llama-cpp-linux",
                    "outputs", "_clips", "tmp"}
RESERVED_APP_FILES = {"opendub-config.json", BUILD_FILE, ".opendub-portable.json"}
MAX_APP_ARCHIVE_BYTES = 512 * 1024 ** 2
MAX_RUNTIME_ARCHIVE_BYTES = 3 * 1024 ** 3


def _short_err(e) -> str:
    s = str(e) or type(e).__name__
    return s if len(s) <= 180 else s[:177] + "…"


def _safe(text: str) -> str:
    """Strip credentials from URLs shown in logs/errors."""
    return re.sub(r"://[^@/\s]+@", "://***@", str(text or "")).strip()


# --------------------------------------------------------------------------------------
# git checkout updater (existing behavior)
# --------------------------------------------------------------------------------------
def _git_env() -> dict:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("GIT_SSH_COMMAND", "ssh -oBatchMode=yes -oConnectTimeout=8")
    return env


def _git(repo: Path, *args: str, timeout: float = 20.0) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True, timeout=timeout, env=_git_env(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        return r.returncode, r.stdout.strip(), _safe(r.stderr.strip())
    except FileNotFoundError:
        return 127, "", "git executable not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"git {' '.join(args[:2])} timed out"
    except Exception as e:
        return 1, "", _safe(str(e))


def _is_git_repo(path: Path) -> bool:
    if not path.is_dir():
        return False
    rc, out, _ = _git(path, "rev-parse", "--is-inside-work-tree")
    return rc == 0 and out.strip().lower() == "true"


def _read_build_marker(folder: Path) -> dict:
    try:
        return json.loads((folder / BUILD_FILE).read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_source(app_root: Path, configured: str = "") -> Path | None:
    """Find the git checkout that is the update source for this app copy."""
    app_root = Path(app_root).resolve()
    raw_candidates = [
        configured,
        os.environ.get("OPENDUB_UPDATE_REPO", ""),
        str(app_root) if (app_root / ".git").exists() else "",
        str(_read_build_marker(app_root).get("source_repo") or ""),
    ]
    for raw in raw_candidates:
        raw = str(raw or "").strip().strip('"')
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (app_root / p)
        p = p.resolve()
        if not _is_git_repo(p):
            continue
        rc, top, _ = _git(p, "rev-parse", "--show-toplevel")
        if rc == 0 and top:
            p = Path(top).resolve()
        return p
    return None


def resolve_target(app_root: Path, source: Path, configured: str = "") -> Path | None:
    """Installed plain folder to sync into: an explicit/env target, or the running
    app folder when it is an installed copy rather than the source checkout."""
    app_root = Path(app_root).resolve()
    source = source.resolve()
    raw = str(configured or os.environ.get("OPENDUB_INSTALL_DIR") or "").strip().strip('"')
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (app_root / p)
        p = p.resolve()
        if p != source and p.is_dir() and (p / "opendub.pyw").is_file():
            return p
    if app_root != source:
        return app_root if (app_root / "opendub.pyw").is_file() else None
    return None


def _empty_info(app_root: Path) -> dict:
    return {
        "ok": False, "available": False, "applied": False, "error": "", "warning": "",
        "source": "", "target": "", "branch": "", "commit": "",
        "dirty": False, "behind": 0, "ahead": 0, "files": [], "file_count": 0,
        "pulled": 0, "files_applied": [], "remote": "", "no_remote": False,
        "detail": "", "notes_url": DEFAULT_CHANGELOG_URL,
    }


def _github_remote_base(url: str) -> str:
    """Return https://github.com/owner/repo for a GitHub remote URL, else ''."""
    u = str(url or "").strip()
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:",
                   "ssh://git@github.com/"):
        if u.startswith(prefix):
            rest = u[len(prefix):].strip("/")
            if rest.endswith(".git"):
                rest = rest[:-4]
            parts = rest.split("/")
            if len(parts) == 2 and all(parts):
                return f"https://github.com/{parts[0]}/{parts[1]}"
            return ""
    return ""


def _git_remote_url(source: Path) -> str:
    rc, url, _ = _git(source, "remote", "get-url", "origin")
    return url if rc == 0 else ""


def _git_check(app_root: Path, source: Path, target: str = "") -> dict:
    info = _empty_info(app_root)
    info["source"] = str(source)
    info["mode"] = "git"
    info["ok"] = True
    tgt = resolve_target(app_root, source, target)
    info["target"] = str(tgt) if tgt else ""
    target_p = tgt

    rc, head, err = _git(source, "rev-parse", "HEAD")
    if rc != 0:
        info["ok"] = False
        info["error"] = f"source checkout is not a readable git repo: {err}"
        info["detail"] = info["error"]
        return info
    info["commit"] = head[:12]
    _, branch, _ = _git(source, "rev-parse", "--abbrev-ref", "HEAD")
    info["branch"] = branch
    _, status, _ = _git(source, "status", "--porcelain", "--untracked-files=no")
    info["dirty"] = bool(status)

    # 1) local working files vs installed copy (ignore docs/notes/dev-tool changes)
    if target_p is not None:
        dry = sync_installed.sync_tree(source, target_p, dry_run=True)
        changed = dry.get("changed", [])
        info["files"] = [f for f in changed if sync_installed.is_runtime_file(f)]
        info["file_count"] = len(info["files"])
        ignored = [f for f in changed if not sync_installed.is_runtime_file(f)]
        if ignored:
            info["non_runtime_files"] = ignored
        if dry.get("error"):
            info["warning"] = dry["error"]

    # 2) git remote (origin) new commits
    remote_runtime_update = False
    rc, remotes, _ = _git(source, "remote")
    remote_names = remotes.splitlines()
    if "origin" in remote_names:
        info["remote"] = "origin"
        if branch and branch != "HEAD":
            frc, _, ferr = _git(source, "fetch", "--quiet", "--no-tags", "origin", branch, timeout=25.0)
            if frc != 0:
                info["warning"] = f"remote check failed: {ferr or 'git fetch failed'}"
                if not info["available"] and info["file_count"] == 0:
                    info["ok"] = False
                    info["error"] = info["warning"]
            else:
                crc, cnt, _ = _git(source, "rev-list", "--count", "HEAD..FETCH_HEAD")
                if crc == 0 and cnt.isdigit():
                    info["behind"] = int(cnt)
                crc, cnt, _ = _git(source, "rev-list", "--count", "FETCH_HEAD..HEAD")
                if crc == 0 and cnt.isdigit():
                    info["ahead"] = int(cnt)
                _, rsha, _ = _git(source, "rev-parse", "--short=12", "FETCH_HEAD")
                info["remote_commit"] = rsha
                _, full_remote, _ = _git(source, "rev-parse", "FETCH_HEAD")
                if info["behind"] > 0 and head and full_remote:
                    drc, dnames, _ = _git(source, "diff", "--name-only", f"{head}..{full_remote}")
                    if drc == 0:
                        remote_runtime_update = any(
                            sync_installed.is_runtime_file(n)
                            for n in dnames.splitlines() if n.strip())
                    else:
                        remote_runtime_update = True      # unknown diff: stay conservative
                gh = _github_remote_base(_git_remote_url(source))
                if gh:
                    if info["behind"] > 0 and head and full_remote:
                        info["notes_url"] = f"{gh}/compare/{head}...{full_remote}"
                    else:
                        info["notes_url"] = f"{gh}/releases"
        else:
            info["warning"] = "source checkout has a detached HEAD; cannot fast-forward pull"
    else:
        info["no_remote"] = True

    info["available"] = bool(remote_runtime_update or info["file_count"] > 0)
    if info["ok"] or info["available"]:
        info["ok"] = True
    if info["available"]:
        parts = []
        if remote_runtime_update and info["behind"] > 0:
            parts.append(f"{info['behind']} new commit(s) on origin/{info['branch'] or 'HEAD'}")
        if info["file_count"] > 0:
            parts.append(f"{info['file_count']} changed file(s) to sync")
        info["detail"] = "update available: " + ", ".join(parts)
    elif info["error"]:
        info["detail"] = info["error"]
    elif info["warning"] and info["no_remote"] is False and info["behind"] == 0:
        info["detail"] = info["warning"]
    else:
        where = f"origin/{info['branch']}" if not info["no_remote"] and info["branch"] != "HEAD" else "local files"
        info["detail"] = f"up to date ({where} {info['commit']})"
    return info


def _git_apply(app_root: Path, source: Path, info: dict) -> dict:
    target_p = Path(info["target"]) if info.get("target") else None
    pulled = 0

    if info["behind"] > 0:
        if info["dirty"]:
            info["ok"] = False
            info["error"] = "source checkout has uncommitted changes — commit or stash before updating"
            info["detail"] = info["error"]
            return info
        if not info["branch"] or info["branch"] == "HEAD":
            info["ok"] = False
            info["error"] = "source checkout has a detached HEAD; cannot fast-forward pull"
            info["detail"] = info["error"]
            return info
        rc, out, err = _git(source, "pull", "--ff-only", "--no-edit", "origin", info["branch"], timeout=90.0)
        if rc != 0:
            info["ok"] = False
            info["error"] = f"git pull --ff-only failed: {err or out or 'unknown error'}"
            info["detail"] = info["error"]
            return info
        pulled = info["behind"]
        _, head, _ = _git(source, "rev-parse", "HEAD")
        info["commit"] = head[:12]
        _, status, _ = _git(source, "status", "--porcelain", "--untracked-files=no")
        info["dirty"] = bool(status)
        info["behind"] = 0
        info["pulled"] = pulled

    applied: list[str] = []
    if target_p is not None:
        res = sync_installed.sync_tree(source, target_p)
        if res.get("error") or res.get("errors"):
            info["ok"] = False
            info["error"] = res.get("error") or "; ".join(res.get("errors", [])[:5])
            info["detail"] = info["error"]
            return info
        applied = res.get("changed", [])
        info["files_applied"] = applied
        info["file_count"] = len(applied)
        info["files"] = []

    info["applied"] = bool(pulled > 0 or applied)
    if info["applied"]:
        parts = []
        if pulled:
            parts.append(f"pulled {pulled} commit(s)")
        if applied:
            parts.append(f"synced {len(applied)} file(s)")
        tail = " — restart OpenDub to run the new code" if applied else ""
        info["detail"] = "updated: " + ", ".join(parts) + tail
        if not info["ok"]:
            info["ok"] = True
    else:
        info["detail"] = "already up to date"
    return info


# --------------------------------------------------------------------------------------
# portable release-manifest updater
# --------------------------------------------------------------------------------------
def version_key(v):
    """Parse SemVer-ish 'X.Y.Z[-pre]' (optional leading v) into a sortable key; None if invalid.

    Build metadata after '+' has no precedence; prerelease identifiers are compared per SemVer
    (dot-separated, numeric identifiers lower than non-numeric)."""
    s = str(v or "").strip().lstrip("vV")
    s = s.split("+", 1)[0]
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-_](.*))?$", s)
    if not m:
        return None
    base = (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))
    pre = (m.group(4) or "").strip()
    if not pre:
        return (base, (1, ()))
    ids = []
    for part in pre.split("."):
        if part.isdigit():
            ids.append((0, int(part), ""))
        else:
            ids.append((1, 0, part))
    return (base, (0, tuple(ids)))


def version_newer(candidate: str, current: str) -> bool:
    a = version_key(candidate)
    if a is None:
        return False
    b = version_key(current) if current else version_key("0.0.0")
    return b is None or a > b


def read_version(app_root) -> str:
    try:
        lines = (Path(app_root) / VERSION_FILE).read_text(encoding="utf-8").splitlines()
        return lines[0].strip() if lines else ""
    except Exception:
        return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest_pairs(pairs) -> str:
    """Digest a tree from (relative_posix_path, file_sha256) pairs (shared with release_manifest)."""
    h = hashlib.sha256()
    for rel, fh in sorted((str(r), str(f).lower()) for r, f in pairs):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fh.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def assets_digest(app_root, rel_root: str = "assets") -> str:
    """Deterministic digest over the local assets tree (relative path + file sha256)."""
    base = Path(app_root) / rel_root
    pairs = []
    if base.is_dir():
        for p in base.rglob("*"):
            if p.is_file():
                try:
                    fh = _sha256_file(p)
                except Exception:
                    fh = ""
                pairs.append((p.relative_to(base).as_posix(), fh))
    return _digest_pairs(pairs)


def read_runtime_meta(app_root, runtime_id: str) -> dict:
    """Read runtime/runtimes/<id>/runtime.json metadata (empty dict if missing/unreadable)."""
    try:
        meta = json.loads((runtime_dir(app_root) / "runtimes" / str(runtime_id) / "runtime.json")
                          .read_text(encoding="utf-8"))
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def portable_platform() -> str:
    m = platform.machine().lower()
    if os.name == "nt":
        return "win64" if (sys.maxsize > 2 ** 32 or "64" in m) else "win32"
    if sys.platform.startswith("linux"):
        arch = "x86_64" if m in ("x86_64", "amd64") else m
        return f"linux-{arch}"
    return f"{sys.platform}-{m}"


def runtime_dir(app_root) -> Path:
    return Path(app_root) / "runtime"


def is_portable_install(app_root) -> bool:
    rt = runtime_dir(app_root)
    return (rt / "python").is_dir() or (rt / "runtimes").is_dir()


def _read_pointer(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return lines[0].strip() if lines else ""
    except Exception:
        return ""


def runtime_state(app_root) -> dict:
    rt = runtime_dir(app_root)
    active = _read_pointer(rt / "active.txt")
    previous = _read_pointer(rt / "previous.txt")
    return {
        "active": active,
        "previous": previous,
        "has_legacy": (rt / "python").is_dir(),
        "has_versioned": bool(active and (rt / "runtimes" / active).is_dir()),
    }


def _local_url_path(url: str):
    s = str(url or "").strip()
    if s.startswith("file://"):
        try:
            parsed = urllib.parse.urlparse(s)
            return Path(urllib.request.url2pathname(parsed.path))
        except Exception:
            return None
    if s and "://" not in s and ":" not in s.split("/")[0]:
        p = Path(s)
        return p if p.is_file() else None
    return None


def manifest_url(app_root, configured: str = "") -> str:
    raw = str(configured or os.environ.get("OPENDUB_UPDATE_MANIFEST") or "").strip()
    if not raw:
        try:
            cfg = json.loads((Path(app_root) / "opendub-config.json").read_text(encoding="utf-8"))
            raw = str(cfg.get("update_manifest_url") or "").strip()
        except Exception:
            raw = ""
    return raw or PORTABLE_MANIFEST_URL


def _read_url_text(url: str, max_bytes: int = 1_000_000, timeout: float = 25.0) -> str:
    local = _local_url_path(url)
    if local is not None:
        data = local.read_bytes()
        if len(data) > max_bytes:
            raise ValueError("manifest too large")
        return data.decode("utf-8")
    req = urllib.request.Request(url, headers={"User-Agent": "OpenDub-updater"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("manifest too large")
    return data.decode("utf-8")


def _validate_artifact(obj: dict, name: str) -> None:
    url = str(obj.get("archive_url") or "").strip()
    if not url:
        raise ValueError(f"manifest {name}.archive_url missing")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https", "file"):
        raise ValueError(f"manifest {name}.archive_url unsupported scheme: {parsed.scheme!r}")
    sha = str(obj.get("sha256") or "").strip().lower()
    if not re.match(r"^[0-9a-f]{64}$", sha):
        raise ValueError(f"manifest {name}.sha256 invalid")
    if "size" in obj and obj.get("size") is not None:
        try:
            size = int(obj["size"])
        except Exception:
            raise ValueError(f"manifest {name}.size invalid")
        if size < 0:
            raise ValueError(f"manifest {name}.size invalid")


def validate_manifest(m) -> dict:
    if not isinstance(m, dict):
        raise ValueError("manifest is not a JSON object")
    try:
        schema = int(m.get("schema") or 0)
    except Exception:
        schema = 0
    if schema != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported manifest schema: {m.get('schema')!r}")
    channel = str(m.get("channel") or "stable").strip().lower()
    if channel != "stable":
        raise ValueError(f"refusing non-stable manifest channel: {channel}")
    app = m.get("app")
    if not isinstance(app, dict):
        raise ValueError("manifest missing app section")
    if version_key(app.get("version")) is None:
        raise ValueError("manifest app.version invalid")
    _validate_artifact(app, "app")
    req_app = app.get("requirements_sha256")
    if req_app is not None:
        req_app = str(req_app).strip().lower()
        if not re.match(r"^[0-9a-f]{64}$", req_app):
            raise ValueError("manifest app.requirements_sha256 invalid")
    rt = m.get("runtime")
    rt_req = None
    if rt is not None:
        if not isinstance(rt, dict):
            raise ValueError("manifest runtime section invalid")
        rid = str(rt.get("id") or "").strip()
        if not RUNTIME_ID_RE.match(rid):
            raise ValueError(f"manifest runtime.id invalid: {rid!r}")
        if not str(rt.get("platform") or "").strip():
            raise ValueError("manifest runtime.platform missing")
        _validate_artifact(rt, "runtime")
        rreq = rt.get("requirements_sha256")
        if rreq is not None:
            rt_req = str(rreq).strip().lower()
            if not re.match(r"^[0-9a-f]{64}$", rt_req):
                raise ValueError("manifest runtime.requirements_sha256 invalid")
    if req_app is not None and rt_req is not None and req_app != rt_req:
        raise ValueError("manifest app/runtime requirements_sha256 mismatch")
    assets = m.get("assets")
    if assets is not None:
        if not isinstance(assets, dict):
            raise ValueError("manifest assets section invalid")
        _validate_artifact(assets, "assets")
        digest = str(assets.get("digest") or "").strip().lower()
        if not re.match(r"^[0-9a-f]{64}$", digest):
            raise ValueError("manifest assets.digest invalid")
    return m


def _download_once(url: str, part: Path) -> None:
    local = _local_url_path(url)
    if local is not None:
        part.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, part)
        return
    have = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "OpenDub-updater"}
    if have > 0:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=30.0)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have > 0:
            # Existing .part is at/over the full size; restart from byte 0.
            try:
                part.unlink()
            except Exception:
                pass
            resp = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "OpenDub-updater"}), timeout=30.0)
            have = 0
        else:
            raise
    with resp as r:
        status = getattr(r, "status", None) or getattr(r, "code", None)
        mode = "ab" if (have > 0 and status == 206) else "wb"
        with open(part, mode) as f:
            shutil.copyfileobj(r, f, length=1024 * 256)


def download_file(url: str, dest: Path, sha256: str, size=None, retries: int = 3) -> None:
    """Download url to dest via resumable .part, verifying SHA-256 and optional byte size."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    want_sha = str(sha256).lower()

    def _part_ok() -> bool:
        try:
            if not part.is_file():
                return False
            if size is not None and part.stat().st_size != int(size):
                return False
            return _sha256_file(part).lower() == want_sha
        except Exception:
            return False

    # A leftover complete/valid download can be promoted without touching the network.
    if _part_ok():
        os.replace(part, dest)
        return

    last = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            _download_once(url, part)
            got = _sha256_file(part).lower()
            if got != want_sha:
                raise ValueError(f"SHA-256 mismatch (got {got[:12]}…, expected {want_sha[:12]}…)")
            if size is not None and part.stat().st_size != int(size):
                raise ValueError(f"size mismatch (got {part.stat().st_size}, expected {int(size)})")
            os.replace(part, dest)
            return
        except Exception as e:
            last = e
            if (isinstance(e, ValueError)
                    or (isinstance(e, urllib.error.HTTPError)
                        and e.code in (400, 401, 403, 404, 410, 416))):
                try:
                    part.unlink()
                except Exception:
                    pass
            if (isinstance(e, urllib.error.HTTPError)
                    and 400 <= e.code < 500 and e.code not in (408, 416, 429)):
                break
            if attempt < retries:
                time.sleep(min(2.0, 0.5 * attempt))
    raise ValueError(f"download failed: {_short_err(last)}")


def _safe_rel(name: str) -> str:
    rel = str(name or "").replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.rstrip("/")
    if not rel:
        return ""
    if rel.startswith("/") or ":" in rel.split("/")[0]:
        raise ValueError(f"unsafe archive path: {name!r}")
    if any(p in ("", ".", "..") for p in rel.split("/")):
        raise ValueError(f"unsafe archive path: {name!r}")
    return rel


def extract_zip_safe(zip_path: Path, dest: Path, max_bytes: int = MAX_RUNTIME_ARCHIVE_BYTES) -> list[str]:
    """Extract zip_path into dest after validating every entry path/size; returns file list."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    total = 0
    with zipfile.ZipFile(zip_path) as zf:
        entries = zf.infolist()
        for info in entries:
            rel = _safe_rel(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symlink in archive: {info.filename}")
            if info.is_dir() or not rel:
                continue
            if rel in files:
                raise ValueError(f"duplicate archive entry: {rel}")
            files.append(rel)
            total += int(info.file_size or 0)
            if total > max_bytes:
                raise ValueError("archive expands beyond allowed size")
        for info in entries:
            rel = _safe_rel(info.filename)
            if not rel:
                continue
            target = dest / rel
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() not in target.resolve().parents:
                raise ValueError(f"unsafe archive path: {info.filename!r}")
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 256)
            mode = (info.external_attr >> 16) & 0o777
            if os.name != "nt" and mode:
                try:
                    os.chmod(target, mode)
                except Exception:
                    pass
    return files


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + dst.name + ".", suffix=".upd-tmp", dir=str(dst.parent))
    os.close(fd)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


class PartialApplyError(Exception):
    """Raised when some files were already replaced before a later copy failed."""

    def __init__(self, changed: list[str], message: str, kind: str = "app"):
        super().__init__(message)
        self.changed = list(changed)
        self.kind = kind


def apply_app_archive(app_root: Path, zip_path: Path, expected_version: str) -> list[str]:
    """Extract app archive into a staging folder, verify, then copy changed app files atomically.
    Reserved paths (runtime, models, llama-cpp, config, outputs, ...) are rejected."""
    app_root = Path(app_root).resolve()
    updates = app_root / "tmp" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="app-", dir=str(updates)))
    try:
        files = extract_zip_safe(zip_path, stage, MAX_APP_ARCHIVE_BYTES)
        if "opendub.pyw" not in files:
            raise ValueError("app archive missing opendub.pyw")
        if VERSION_FILE not in files:
            raise ValueError("app archive missing VERSION")
        stage_ver = read_version(stage)
        if str(stage_ver).strip() != str(expected_version).strip():
            raise ValueError(f"app archive VERSION {stage_ver!r} does not match manifest {expected_version!r}")
        for rel in files:
            top = rel.split("/")[0]
            if top in RESERVED_APP_TOP or rel in RESERVED_APP_FILES:
                raise ValueError(f"app archive contains reserved path: {rel}")
        ordered = [r for r in sorted(files) if r != VERSION_FILE] + [VERSION_FILE]
        changed: list[str] = []
        for rel in ordered:
            src = stage / rel
            dst = app_root / rel
            if not src.is_file():
                continue
            if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
                continue
            try:
                _atomic_copy(src, dst)
            except Exception as e:
                raise PartialApplyError(changed, f"app file copy failed at {rel}: {e}", kind="app") from e
            changed.append(rel)
        return changed
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def apply_assets_archive(app_root: Path, zip_path: Path) -> list[str]:
    """Stage and copy an assets archive (all entries under assets/), skipping unchanged files."""
    app_root = Path(app_root).resolve()
    updates = app_root / "tmp" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="assets-", dir=str(updates)))
    try:
        files = extract_zip_safe(zip_path, stage, MAX_APP_ARCHIVE_BYTES)
        if not files:
            raise ValueError("assets archive is empty")
        for rel in files:
            if rel.split("/")[0] != "assets":
                raise ValueError(f"assets archive contains non-assets path: {rel}")
        changed: list[str] = []
        for rel in sorted(files):
            src = stage / rel
            dst = app_root / rel
            if not src.is_file():
                continue
            if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
                continue
            try:
                _atomic_copy(src, dst)
            except Exception as e:
                raise PartialApplyError(changed, f"asset copy failed at {rel}: {e}", kind="assets") from e
            changed.append(rel)
        return changed
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def install_runtime_archive(app_root: Path, zip_path: Path, runtime_id: str) -> list[str]:
    """Install runtime archive into runtime/runtimes/<id>/, activate it, keep previous for rollback."""
    if not RUNTIME_ID_RE.match(str(runtime_id or "")):
        raise ValueError(f"invalid runtime id: {runtime_id!r}")
    app_root = Path(app_root).resolve()
    rt = app_root / "runtime"
    runtimes = rt / "runtimes"
    runtimes.mkdir(parents=True, exist_ok=True)
    final = runtimes / runtime_id
    changed: list[str] = []
    if not final.is_dir():
        staging = Path(tempfile.mkdtemp(prefix=f".{runtime_id}-", dir=str(runtimes)))
        try:
            files = extract_zip_safe(zip_path, staging, MAX_RUNTIME_ARCHIVE_BYTES)
            if not any(f.startswith("python/") for f in files):
                raise ValueError("runtime archive missing python/ folder")
            py = staging / "python"
            exe_ok = any((py / n).is_file() for n in ("pythonw.exe", "python.exe", "bin/python3"))
            if not exe_ok:
                raise ValueError("runtime archive missing python executable")
            meta_path = staging / "runtime.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as e:
                    raise ValueError(f"runtime archive runtime.json unreadable: {e}")
                mid = str((meta or {}).get("id") or "").strip()
                if mid and mid != runtime_id:
                    raise ValueError(f"runtime archive id {mid!r} does not match expected {runtime_id!r}")
            try:
                os.replace(staging, final)
            except Exception:
                if not final.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        changed.append(f"runtime:{runtime_id}")
    else:
        py = final / "python"
        if not py.is_dir() or not any((py / n).is_file() for n in ("pythonw.exe", "python.exe", "bin/python3")):
            raise ValueError(f"existing runtime directory is incomplete: {final}")

    old_active = _read_pointer(rt / "active.txt")
    if old_active and old_active != runtime_id:
        _atomic_text(rt / "previous.txt", old_active + "\n")
    _atomic_text(rt / "active.txt", runtime_id + "\n")
    _cleanup_runtimes(rt, runtime_id)
    return changed


def _cleanup_runtimes(rt: Path, active_id: str) -> None:
    """Keep active + previous runtime directories only; remove older/staging dirs (best effort)."""
    previous = _read_pointer(rt / "previous.txt")
    keep = {active_id}
    if previous:
        keep.add(previous)
    runtimes = rt / "runtimes"
    if not runtimes.is_dir():
        return
    for child in runtimes.iterdir():
        try:
            if child.name in keep:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
        except Exception:
            pass


def _portable_check(app_root: Path, configured_manifest: str = "") -> tuple[dict, dict | None]:
    app_root = Path(app_root).resolve()
    url = manifest_url(app_root, configured_manifest)
    state = runtime_state(app_root)
    info = _empty_info(app_root)
    info.update({
        "mode": "portable",
        "target": str(app_root),
        "manifest_url": url,
        "app_version": read_version(app_root),
        "latest_version": "",
        "app_update": False,
        "runtime_update": False,
        "assets_update": False,
        "assets_digest": "",
        "runtime_active": state["active"],
        "runtime_previous": state["previous"],
        "runtime_latest": "",
        "notes_url": DEFAULT_CHANGELOG_URL,
        "ok": False,
    })
    try:
        manifest = validate_manifest(json.loads(_read_url_text(url)))
    except Exception as e:
        info["error"] = f"manifest check failed: {_short_err(e)}"
        info["detail"] = info["error"]
        return info, None
    info["ok"] = True
    app = manifest["app"]
    latest = str(app["version"]).strip()
    info["latest_version"] = latest
    info["notes_url"] = str(app.get("notes_url") or "").strip() or DEFAULT_CHANGELOG_URL
    app_update = version_newer(latest, info["app_version"])
    info["app_update"] = app_update
    rt = manifest.get("runtime")
    if isinstance(rt, dict):
        if str(rt.get("platform") or "").strip().lower() == portable_platform():
            rid = str(rt["id"]).strip()
            info["runtime_latest"] = rid
            if rid != state["active"]:
                info["runtime_update"] = True
            else:
                exp_req = str(rt.get("requirements_sha256") or "").strip().lower()
                if exp_req:
                    meta = read_runtime_meta(app_root, rid)
                    got_req = str(meta.get("requirements_sha256") or "").strip().lower()
                    if got_req and got_req != exp_req:
                        info["ok"] = False
                        info["error"] = ("runtime metadata mismatch: active runtime "
                                         f"{rid} does not match release requirements; reinstall the full portable ZIP")
                        info["detail"] = info["error"]
                        info["available"] = False
                        return info, manifest
    assets = manifest.get("assets")
    if isinstance(assets, dict):
        cur_dig = assets_digest(app_root)
        info["assets_digest"] = cur_dig
        info["assets_update"] = bool(str(assets.get("digest") or "").strip().lower() != cur_dig)
    assets_update = info["assets_update"]
    info["available"] = bool(app_update or info["runtime_update"] or assets_update)
    if info["available"]:
        parts = []
        if app_update:
            parts.append(f"app {info['app_version'] or 'unknown'} → {latest}")
        if assets_update:
            parts.append("assets")
        if info["runtime_update"]:
            parts.append(f"runtime {state['active'] or 'legacy'} → {info['runtime_latest']}")
        info["detail"] = "update available: " + ", ".join(parts)
    else:
        desc = f"app {info['app_version'] or 'unknown'}"
        if info["runtime_latest"]:
            desc += f", runtime {state['active'] or 'legacy'}"
        info["detail"] = f"up to date (portable {desc})"
    return info, manifest


def _portable_update(app_root: Path, configured_manifest: str = "") -> dict:
    app_root = Path(app_root).resolve()
    info, manifest = _portable_check(app_root, configured_manifest)
    if not info.get("ok") or manifest is None:
        return info
    if not info.get("available"):
        info["detail"] = "already up to date"
        return info

    updates = app_root / "tmp" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    app_changed: list[str] = []
    assets_changed: list[str] = []
    runtime_changed: list[str] = []
    try:
        app = manifest["app"]
        app_zip = None
        if info.get("app_update"):
            ver = str(app["version"]).strip()
            safe_ver = re.sub(r"[^A-Za-z0-9._-]", "_", ver)[:40] or "app"
            app_zip = updates / f"app-{safe_ver}.zip"
            download_file(str(app["archive_url"]), app_zip, str(app["sha256"]).lower(), app.get("size"))
        assets = manifest.get("assets")
        assets_zip = None
        if info.get("assets_update") and isinstance(assets, dict):
            dig = str(assets.get("digest") or "").strip().lower() or "assets"
            assets_zip = updates / f"assets-{dig[:12]}.zip"
            download_file(str(assets["archive_url"]), assets_zip, str(assets["sha256"]).lower(), assets.get("size"))
        rt = manifest.get("runtime")
        rt_zip = None
        do_runtime = bool(isinstance(rt, dict) and info.get("runtime_update")
                          and str(rt.get("platform") or "").strip().lower() == portable_platform())
        if do_runtime:
            rid = str(rt["id"]).strip()
            rt_zip = updates / f"runtime-{rid}.zip"
            download_file(str(rt["archive_url"]), rt_zip, str(rt["sha256"]).lower(), rt.get("size"))

        # Everything verified: apply app files, then assets, then install/activate the new runtime.
        if app_zip is not None:
            app_changed = apply_app_archive(app_root, app_zip, str(app["version"]).strip())
            info["files_applied"] = app_changed
            info["files"] = []
            info["file_count"] = len(app_changed)
            info["app_version"] = read_version(app_root)
            try:
                app_zip.unlink()
            except Exception:
                pass
        if assets_zip is not None:
            assets_changed = apply_assets_archive(app_root, assets_zip)
            try:
                assets_zip.unlink()
            except Exception:
                pass
        if rt_zip is not None:
            rid = str(rt["id"]).strip()
            runtime_changed = install_runtime_archive(app_root, rt_zip, rid)
            try:
                rt_zip.unlink()
            except Exception:
                pass
            st = runtime_state(app_root)
            info["runtime_active"] = st["active"]
            info["runtime_previous"] = st["previous"]
    except Exception as e:
        if isinstance(e, PartialApplyError):
            if e.kind == "assets":
                assets_changed = e.changed
            else:
                app_changed = e.changed
        partial = bool(app_changed or assets_changed or runtime_changed)
        info["ok"] = False
        info["applied"] = partial
        info["available"] = False
        info["error"] = f"update failed: {_short_err(e)}"
        if partial:
            done = []
            if app_changed:
                done.append(f"app files ({len(app_changed)})")
            if assets_changed:
                done.append(f"asset files ({len(assets_changed)})")
            if runtime_changed:
                done.append("runtime")
            info["detail"] = ("partial update applied: " + ", ".join(done)
                              + f"; then failed: {_short_err(e)} — restart OpenDub and check for updates again")
        else:
            info["detail"] = info["error"]
        return info

    info["applied"] = bool(app_changed or assets_changed or runtime_changed)
    if info["applied"]:
        info["app_update"] = False
        info["assets_update"] = False
        info["runtime_update"] = False
        info["available"] = False
        parts = []
        if app_changed:
            parts.append(f"app {info.get('latest_version') or app.get('version')}")
        if assets_changed:
            parts.append("assets")
        if runtime_changed:
            parts.append(f"runtime {info.get('runtime_active') or manifest.get('runtime', {}).get('id', '')}")
        info["detail"] = "updated: " + ", ".join(parts) + " — restart OpenDub to run the new code"
    else:
        info["detail"] = "already up to date"
    return info


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------
def check(app_root, repo: str = "", target: str = "", manifest_url_override: str = "") -> dict:
    app_root = Path(app_root).resolve()
    source = resolve_source(app_root, repo)
    if source is not None:
        return _git_check(app_root, source, target)
    if is_portable_install(app_root):
        info, _ = _portable_check(app_root, manifest_url_override)
        return info
    info = _empty_info(app_root)
    info["error"] = "no update source configured (source git checkout not found; portable runtime not present)"
    info["detail"] = info["error"]
    return info


def update(app_root, repo: str = "", target: str = "", manifest_url_override: str = "") -> dict:
    app_root = Path(app_root).resolve()
    source = resolve_source(app_root, repo)
    if source is not None:
        info = _git_check(app_root, source, target)
        if not info["ok"] or not info["available"]:
            return info
        return _git_apply(app_root, source, info)
    if is_portable_install(app_root):
        return _portable_update(app_root, manifest_url_override)
    info = _empty_info(app_root)
    info["error"] = "no update source configured (source git checkout not found; portable runtime not present)"
    info["detail"] = info["error"]
    return info


def describe(info: dict) -> str:
    if not info:
        return "update check failed"
    return str(info.get("detail") or info.get("error") or ("up to date" if info.get("ok") else "update check failed"))


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenDub update checker / updater.")
    ap.add_argument("action", nargs="?", choices=("check", "update"), default="check")
    ap.add_argument("--repo", default="", help="source git checkout (default: auto-detect)")
    ap.add_argument("--target", default="", help="installed folder to sync (default: OPENDUB_INSTALL_DIR or the running install)")
    ap.add_argument("--app-root", default=str(sync_installed.REPO), help="app folder being run")
    ap.add_argument("--manifest", default="", help="portable release manifest URL (default: config/env/GitHub latest.json)")
    ap.add_argument("--json", action="store_true", help="print the result dict as JSON")
    a = ap.parse_args()
    fn = update if a.action == "update" else check
    res = fn(Path(a.app_root), a.repo, a.target, a.manifest)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(("OK " if res.get("ok") else "FAIL ") + describe(res))
        if res.get("source"):
            print("  source:", res["source"])
        if res.get("target"):
            print("  target:", res["target"])
        if res.get("manifest_url"):
            print("  manifest:", res["manifest_url"])
        for rel in (res.get("files") or res.get("files_applied") or [])[:20]:
            print("   ", rel)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
