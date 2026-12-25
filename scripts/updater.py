#!/usr/bin/env python3
"""OpenDub update checker / updater.

Model: the source of truth is a git checkout (default: this repo, or the path recorded
in the installed copy's .opendub-build.json / config update_repo / OPENDUB_UPDATE_REPO).
The installed copy is a plain folder (models, config, outputs) kept in sync from that
checkout by sync_installed.py.

check(): compares local source files with the installed copy and, if the checkout has a
git remote 'origin', fetches its branch and counts commits behind.
update(): if behind and the checkout is clean, runs `git pull --ff-only`, then syncs
changed app files into the installed copy (models/config/outputs untouched).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import sync_installed

DEFAULT_INSTALL = sync_installed.DEFAULT_TARGET
BUILD_FILE = sync_installed.BUILD_FILE


def _safe(text: str) -> str:
    """Strip credentials from URLs shown in logs/errors."""
    return re.sub(r"://[^@/\s]+@", "://***@", str(text or "")).strip()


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
    """Installed plain folder to sync into (None when the app runs from the source repo
    and no installed copy is known)."""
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
    # running from the git checkout: default installed copy on this machine, if present
    p = DEFAULT_INSTALL.resolve()
    if p != source and p.is_dir() and (p / "opendub.pyw").is_file():
        return p
    return None


def _base_info(app_root: Path, repo: str = "", target: str = "") -> dict:
    source = resolve_source(Path(app_root), repo)
    info = {
        "ok": False, "available": False, "applied": False, "error": "", "warning": "",
        "source": str(source) if source else "", "target": "", "branch": "", "commit": "",
        "dirty": False, "behind": 0, "ahead": 0, "files": [], "file_count": 0,
        "pulled": 0, "files_applied": [], "remote": "", "no_remote": False,
        "detail": "",
    }
    if source is None:
        info["error"] = "no update source configured (source git checkout not found)"
        info["detail"] = info["error"]
        return info
    info["ok"] = True
    tgt = resolve_target(Path(app_root), source, target)
    info["target"] = str(tgt) if tgt else ""
    return info


def check(app_root, repo: str = "", target: str = "") -> dict:
    app_root = Path(app_root).resolve()
    info = _base_info(app_root, repo, target)
    if not info["source"]:
        return info
    source = Path(info["source"])
    target_p = Path(info["target"]) if info["target"] else None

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

    # 1) local working files vs installed copy
    if target_p is not None:
        dry = sync_installed.sync_tree(source, target_p, dry_run=True)
        info["files"] = dry.get("changed", [])
        info["file_count"] = len(info["files"])
        if dry.get("error"):
            info["warning"] = dry["error"]

    # 2) git remote (origin) new commits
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
        else:
            info["warning"] = "source checkout has a detached HEAD; cannot fast-forward pull"
    else:
        info["no_remote"] = True

    info["available"] = bool(info["behind"] > 0 or info["file_count"] > 0)
    if info["ok"] or info["available"]:
        info["ok"] = True
    if info["available"]:
        parts = []
        if info["behind"] > 0:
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


def update(app_root, repo: str = "", target: str = "") -> dict:
    app_root = Path(app_root).resolve()
    info = check(app_root, repo, target)
    if not info["ok"] or not info["available"]:
        return info
    source = Path(info["source"])
    target_p = Path(info["target"]) if info["target"] else None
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


def describe(info: dict) -> str:
    if not info:
        return "update check failed"
    return str(info.get("detail") or info.get("error") or ("up to date" if info.get("ok") else "update check failed"))


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenDub update checker / updater.")
    ap.add_argument("action", nargs="?", choices=("check", "update"), default="check")
    ap.add_argument("--repo", default="", help="source git checkout (default: auto-detect)")
    ap.add_argument("--target", default="", help="installed folder to sync (default: auto-detect)")
    ap.add_argument("--app-root", default=str(sync_installed.REPO), help="app folder being run")
    ap.add_argument("--json", action="store_true", help="print the result dict as JSON")
    a = ap.parse_args()
    fn = update if a.action == "update" else check
    res = fn(Path(a.app_root), a.repo, a.target)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(("OK " if res.get("ok") else "FAIL ") + describe(res))
        if res.get("source"):
            print("  source:", res["source"])
        if res.get("target"):
            print("  target:", res["target"])
        for rel in (res.get("files") or res.get("files_applied") or [])[:20]:
            print("   ", rel)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
