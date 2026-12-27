#!/usr/bin/env python3
"""Sync this OpenDub checkout into a separate installed copy.

Usage: python scripts/sync_installed.py TARGET [--dry-run]
TARGET may also be supplied through the OPENDUB_INSTALL_DIR environment variable.

Copies only app files tracked / not-ignored by git; models, llama-cpp runtimes, outputs,
tmp and opendub-config.json in the installed folder are left untouched. Files whose
contents already match are skipped. Writes a short log to tmp/sync-installed.log and an
.opendub-build.json marker in the target (source repo + commit, used by the updater).
"""
from __future__ import annotations

import argparse
import ctypes
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG_FILE = REPO / "tmp" / "sync-installed.log"
BUILD_FILE = ".opendub-build.json"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0   # hide git console popups
SKIP_PARTS = {".git", ".venv", "__pycache__", "tmp", "models", "llama-cpp",
              "llama-cpp-linux", "outputs", "_clips", "runtime"}
FALLBACK_ROOTS = ["opendub.pyw", "OpenDub.vbs", "OpenDub.cmd", "opendub.sh",
                  "requirements.txt", "README.md", ".gitignore", "assets", "docs", "scripts"]


def _say(msg: str, log: list[str]) -> None:
    log.append(msg)
    try:
        if sys.stdout is not None:
            print(msg, flush=True)
    except Exception:
        pass


def _write_log(lines: list[str]) -> None:
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
    except Exception:
        pass


def _gui_error(msg: str) -> None:
    """Show a native error box only when launched hidden (no console)."""
    if sys.stdout is not None:
        return
    try:
        ctypes.windll.user32.MessageBoxW(0, msg, "OpenDub sync", 0x10)
    except Exception:
        pass


def _skip(rel: str) -> bool:
    parts = Path(rel).parts
    if any(p in SKIP_PARTS for p in parts):
        return True
    low = rel.lower()
    return low.endswith((".pyc", ".pyo", ".log"))


# Synced files whose changes do not alter app behavior; they should not by themselves make the
# updater report "update available" (they still ride along when an actual app update applies).
_NON_RUNTIME_FILES = {"readme.md", ".gitignore", "license", "notice"}
_NON_RUNTIME_PREFIXES = ("docs/",)
_NON_RUNTIME_DEV_SCRIPTS = {
    "scripts/dub-file.py", "scripts/live-dub.py", "scripts/make_splash_gif.py",
    "scripts/release_manifest.py", "scripts/test-audio-routing.py", "scripts/test-whisper-ar.py",
    "scripts/test-whisper-quality.py", "scripts/win-clip-recorder.pyw",
}


def is_runtime_file(rel: str) -> bool:
    """True when a changed file counts as an app update (false for docs, notes, and dev tools)."""
    low = str(rel or "").replace("\\", "/").strip("/").lower()
    if not low or low in _NON_RUNTIME_FILES or low in _NON_RUNTIME_DEV_SCRIPTS:
        return False
    return not any(low.startswith(pref) for pref in _NON_RUNTIME_PREFIXES)


def _list_repo_files(repo: Path) -> list[str]:
    """Tracked + untracked non-ignored files from git; fallback to the app dirs."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True, capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        ).stdout
        files = [p.decode("utf-8", "replace") for p in out.split(b"\0") if p]
        if files:
            return sorted({p.replace("\\", "/") for p in files if not _skip(p.replace("\\", "/"))})
    except Exception:
        pass
    files: list[str] = []
    for root in FALLBACK_ROOTS:
        p = repo / root
        if p.is_file():
            files.append(root)
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(repo).as_posix()
                    if not _skip(rel):
                        files.append(rel)
    return sorted(set(files))


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + dst.name + ".", suffix=".sync-tmp", dir=str(dst.parent))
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


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def _git_out(repo: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10,
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def write_build_marker(repo: Path, target: Path) -> dict:
    """Record source checkout + commit in the installed copy (for the update checker)."""
    build = {
        "source_repo": str(repo),
        "commit": _git_out(repo, "rev-parse", "--short=12", "HEAD"),
        "branch": _git_out(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git_out(repo, "status", "--porcelain", "--untracked-files=no")),
        "synced_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        _atomic_write_json(target / BUILD_FILE, build)
    except Exception:
        pass
    return build


def sync_tree(repo: Path, target: Path, dry_run: bool = False, write_build: bool = True) -> dict:
    """Copy repo app files to target; returns dict(changed, unchanged, errors, ...)."""
    repo = Path(repo).resolve()
    target = Path(target).resolve()
    if target == repo or repo in target.parents or target in repo.parents:
        return {"ok": False, "error": f"refusing to sync into/from the same tree: repo={repo} target={target}",
                "changed": [], "unchanged": 0, "errors": [], "dry_run": dry_run}
    if not target.is_dir() or not (target / "opendub.pyw").is_file():
        return {"ok": False, "error": f"install folder not found or not an OpenDub install: {target}",
                "changed": [], "unchanged": 0, "errors": [], "dry_run": dry_run}

    files = _list_repo_files(repo)
    changed: list[str] = []
    errors: list[str] = []
    unchanged = 0
    for rel in files:
        src = repo / rel
        if not src.is_file():
            continue
        dst = target / rel
        try:
            if dst.is_file() and filecmp.cmp(src, dst, shallow=False):
                unchanged += 1
                continue
            changed.append(rel)
            if not dry_run:
                _atomic_copy(src, dst)
        except Exception as e:
            errors.append(f"{rel}: {e}")

    build = None
    if not dry_run and write_build:
        build = write_build_marker(repo, target)
    return {"ok": not errors, "error": "", "changed": changed, "unchanged": unchanged,
            "errors": errors, "dry_run": dry_run, "build": build, "repo": str(repo), "target": str(target)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync this OpenDub checkout into the installed copy.")
    ap.add_argument("target", nargs="?", default=None,
                    help="install folder (or set OPENDUB_INSTALL_DIR)")
    ap.add_argument("--dry-run", action="store_true", help="list changes without copying")
    a = ap.parse_args()

    raw_target = (a.target or os.environ.get("OPENDUB_INSTALL_DIR") or "").strip()
    if not raw_target:
        ap.error("install folder is required (pass TARGET or set OPENDUB_INSTALL_DIR)")
    target = Path(raw_target).expanduser().resolve()
    repo = REPO.resolve()
    lines = [f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] sync -> {target}"]
    res = sync_tree(repo, target, dry_run=a.dry_run)
    if res.get("error"):
        _say("ERROR: " + str(res["error"]), lines)
        _write_log(lines)
        _gui_error(str(res["error"]))
        return 1
    changed, errors, unchanged = res["changed"], res["errors"], res["unchanged"]
    verb = "would update" if a.dry_run else "updated"
    head = f"{verb} {len(changed)}, unchanged {unchanged}" + (f", errors {len(errors)}" if errors else "")
    _say(head, lines)
    for rel in changed:
        _say("  " + rel, lines)
    for e in errors:
        _say("  ERROR " + e, lines)
    if changed and not a.dry_run:
        _say("Restart OpenDub to load the changes.", lines)
    _write_log(lines)
    if errors:
        _gui_error("Sync finished with errors:\n" + "\n".join(errors[:8]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
