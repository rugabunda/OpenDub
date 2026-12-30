#!/usr/bin/env python3
"""Gracefully close a running OpenDub window, then ensure Windows default audio is restored.

OpenDub's own close handler stops dubbing and restores the default output device; force-killing
the process skips that, leaving the default output on the Voicemeeter/CABLE silent sink. This
helper posts WM_CLOSE to the visible Tk main window and waits for teardown. If OpenDub is no
longer running and the default endpoint is still the silent sink, it restores `last_out_id` from
opendub-config.json as a crash/kill safety net.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

SILENT_SINK_PREFIXES = ("Voicemeeter Input", "CABLE Input")
WM_CLOSE = 0x0010


def is_opendub_window(title: str, cls: str) -> bool:
    return str(title or "").startswith("OpenDub") and str(cls or "") == "TkTopLevel"


def is_silent_sink_name(name: str) -> bool:
    return str(name or "").startswith(SILENT_SINK_PREFIXES)


def _opendub_windows() -> list[tuple[int, str]]:
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            title = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, title, 512)
            cls = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls, 128)
            if is_opendub_window(title.value, cls.value):
                found.append((int(hwnd), title.value))
        except Exception:
            pass
        return True

    user32.EnumWindows(_cb, 0)
    return found


def close_gracefully(timeout: float = 20.0) -> tuple[bool, bool]:
    """Return (had_window, closed_cleanly)."""
    wins = _opendub_windows()
    if not wins:
        return False, True
    if sys.platform != "win32":
        return True, False
    user32 = ctypes.windll.user32
    for hwnd, _title in wins:
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    deadline = time.time() + max(1.0, float(timeout))
    while time.time() < deadline:
        time.sleep(0.2)
        if not _opendub_windows():
            time.sleep(0.4)      # let the main thread join teardown / close servers
            return True, True
    return True, not _opendub_windows()


def restore_default_if_silent(config_path: Path) -> bool:
    """Restore the last real output device if the default endpoint is still a silent sink."""
    if sys.platform != "win32":
        return False
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception:
        return False
    prev = str(cfg.get("last_out_id") or "").strip()
    if not prev:
        return False
    try:
        import comtypes
        try:
            comtypes.CoInitialize()
        except Exception:
            pass
        from pycaw.pycaw import AudioUtilities
        from pycaw.constants import ERole
        sp = AudioUtilities.GetSpeakers()
        if not is_silent_sink_name(sp.FriendlyName):
            return False
        if sp.id == prev:
            return False
        roles = [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications]
        AudioUtilities.SetDefaultDevice(prev, roles=roles)
        return True
    except Exception:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--config", default=str((Path(__file__).resolve().parent.parent / "opendub-config.json")))
    ap.add_argument("--no-restore", action="store_true")
    args = ap.parse_args(argv)
    had, closed = close_gracefully(args.timeout)
    if not had:
        print("OpenDub: no visible window to close")
    elif closed:
        print("OpenDub: closed gracefully")
    else:
        print("OpenDub: close timed out (window still open)")
        return 1
    if not args.no_restore:
        if restore_default_if_silent(Path(args.config)):
            print("OpenDub: default output restored from silent sink")
        else:
            print("OpenDub: default output already restored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
