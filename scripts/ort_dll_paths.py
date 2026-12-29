"""Discover/register CUDA and cuDNN DLL directories for ONNX Runtime GPU, plus app-local overlay.

The optional `onnxruntime-gpu` wheel is installed into an isolated overlay folder inside the app's
venv site-packages (`opendub_ort_gpu/`) so CPU onnxruntime in the base environment is never touched
and removal only deletes the overlay. `activate_gpu_overlay()` puts that folder at the front of
`sys.path` when present.

DLL directories come from environment variables (`CUDA_PATH*`), PATH entries containing CUDA DLLs,
`nvidia/*/bin` packages on sys.path (including the overlay), and bundled `llama-cpp*` dirs under
the app root. No workstation-specific paths are stored.
"""
from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path

ORT_GPU_DIR_NAME = "opendub_ort_gpu"

_HANDLES = []
_DONE = False


def gpu_overlay_dir(purelib=None) -> Path:
    base = purelib if purelib else (sysconfig.get_paths().get("purelib") or "")
    return Path(base) / ORT_GPU_DIR_NAME


def activate_gpu_overlay(purelib=None) -> bool:
    """Prepend the app-local onnxruntime-gpu overlay to sys.path when it is installed."""
    try:
        overlay = gpu_overlay_dir(purelib)
        if (overlay / "onnxruntime").is_dir():
            sp = str(overlay)
            if sp not in sys.path:
                sys.path.insert(0, sp)
            return True
    except Exception:
        pass
    return False


def discover_cuda_dll_dirs(env=None, path_entries=None, sys_path=None, app_root=None) -> list[str]:
    env = os.environ if env is None else env
    if path_entries is None:
        path_entries = env.get("PATH", "").split(os.pathsep)
    if sys_path is None:
        sys_path = sys.path
    if app_root is None:
        try:
            app_root = Path(__file__).resolve().parents[1]
        except Exception:
            app_root = None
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
                for dll in nd.rglob("*.dll"):
                    add(dll.parent)
        except Exception:
            pass
    if app_root is not None:
        for sub in ("llama-cpp", "llama-cpp/bin", "llama-cpp/lib",
                    "llama-cpp-exp", "llama-cpp-exp/bin", "llama-cpp-exp/lib"):
            try:
                p = Path(app_root) / sub
                if p.is_dir() and (next(p.glob("cublas*64*.dll"), None) or next(p.glob("cudart64_*.dll"), None)):
                    add(p)
            except Exception:
                pass
    return dirs


def prepare_cuda_dll_paths(env=None, path_entries=None, sys_path=None, app_root=None) -> list:
    global _DONE
    if _DONE:
        return list(_HANDLES)
    _DONE = True
    dirs = discover_cuda_dll_dirs(env=env, path_entries=path_entries, sys_path=sys_path, app_root=app_root)
    if os.name == "nt":
        for d in dirs:
            try:
                _HANDLES.append(os.add_dll_directory(d))
            except Exception:
                pass
    return list(_HANDLES)
