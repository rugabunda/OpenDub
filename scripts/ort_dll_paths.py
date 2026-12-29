"""Discover and register CUDA/cuDNN DLL directories for ONNX Runtime GPU on Windows.

Uses only environment variables (CUDA_PATH*), PATH, and sys.path package locations (nvidia/*/bin),
so no workstation-specific paths are stored. `os.add_dll_directory` handles are kept alive for the
process lifetime so Windows keeps the directories on the DLL search path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HANDLES = []
_DONE = False


def discover_cuda_dll_dirs(env=None, path_entries=None, sys_path=None) -> list[str]:
    env = os.environ if env is None else env
    if path_entries is None:
        path_entries = env.get("PATH", "").split(os.pathsep)
    if sys_path is None:
        sys_path = sys.path
    dirs: list[str] = []
    seen: set[str] = set()

    def add(p):
        try:
            q = Path(p)
            if q.is_dir():
                r = str(q.resolve())
                if r not in seen:
                    seen.add(r)
                    dirs.append(r)
        except Exception:
            pass

    for k, v in env.items():
        if str(k).upper().startswith("CUDA_PATH") and v:
            add(Path(v) / "bin")
            add(Path(v) / "bin" / "x64")
    for ent in path_entries or ():
        if not ent:
            continue
        try:
            p = Path(ent)
            if p.is_dir() and (next(p.glob("cublas*64*.dll"), None) or next(p.glob("cudart64_*.dll"), None)):
                add(p)
        except Exception:
            pass
    for sp in sys_path or ():
        if not sp:
            continue
        try:
            nd = Path(sp) / "nvidia"
            if nd.is_dir():
                for child in nd.iterdir():
                    add(child / "bin")
                    add(child / "bin" / "x64")
        except Exception:
            pass
    return dirs


def prepare_cuda_dll_paths(env=None, path_entries=None, sys_path=None) -> list:
    global _DONE
    if _DONE:
        return list(_HANDLES)
    _DONE = True
    dirs = discover_cuda_dll_dirs(env=env, path_entries=path_entries, sys_path=sys_path)
    if os.name == "nt":
        for d in dirs:
            try:
                _HANDLES.append(os.add_dll_directory(d))
            except Exception:
                pass
    return list(_HANDLES)
