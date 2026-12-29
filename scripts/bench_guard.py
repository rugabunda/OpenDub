"""Safety preflight for offline benchmarks so they never disrupt live OpenDub dubbing.

Why: on 2026-12-29 a test Whisper large-v3 CUDA process plus a second 8-thread Demucs
session overlapped a live OpenDub session using Hy-MT3-30B-A3B. VRAM rose to 97%, TTS
stalled for 78.7 s / 112.9 s, the MT server hit 20 s read timeouts, and stale chunks
were dropped. Passive `nvidia-smi` queries do not allocate CUDA context and are safe.

Rules enforced here:
- GPU benchmarks (`needs_gpu=True`) always refuse while any `opendub.pyw` process or
  held OpenDub instance lock is detected (no override flag).
- CPU-heavy benchmarks (`cpu_threads > 2`) refuse during live OpenDub unless the caller
  explicitly passes `allow_live_cpu=True`.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LiveSessionActiveError(RuntimeError):
    """Raised when a benchmark would compete with a running OpenDub instance."""


def default_lock_paths() -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    return [root / "tmp" / "opendub.lock"]


def is_lock_held(path) -> bool:
    """True if another process holds the 1-byte OpenDub instance lock at `path`."""
    p = Path(path)
    if not p.exists():
        return False
    try:
        f = open(p, "a+b")
    except OSError:
        return True
    try:
        f.seek(0, os.SEEK_END)
        if f.tell() == 0:
            f.write(b"x")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return False
        import fcntl
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return False
    finally:
        f.close()


def query_opendub_pids(processes=None) -> list[int]:
    """Return PIDs of python processes running opendub.pyw.

    `processes` may be injected as an iterable of dicts with keys `pid`, `name`/`ProcessId`
    and `cmdline`/`CommandLine` (used by unit tests; skips subprocess calls).
    """
    if processes is None:
        processes = _query_system_python_processes()
    out = set()
    me = os.getpid()
    for proc in processes or ():
        try:
            pid = int(proc.get("pid", proc.get("ProcessId")))
        except Exception:
            continue
        name = str(proc.get("name", proc.get("Name", "")) or "").lower()
        cmd = str(proc.get("cmdline", proc.get("CommandLine", "")) or "")
        if pid == me:
            continue
        if name.startswith("python") and "opendub.pyw" in cmd.replace("/", "\\").lower():
            out.add(pid)
    return sorted(out)


def _query_system_python_processes() -> list[dict]:
    if os.name == "nt":
        cmd = [
            "powershell", "-NoProfile", "-NonInteractive", "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
            "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                               creationflags=_NO_WINDOW)
            data = json.loads(r.stdout or "[]")
            if isinstance(data, dict):
                return [data]
            return list(data or [])
        except Exception:
            return []
    try:
        r = subprocess.run(["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True, timeout=10)
        rows = []
        for line in (r.stdout or "").splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) >= 2:
                rows.append({"pid": parts[0], "name": parts[1],
                             "cmdline": parts[2] if len(parts) > 2 else ""})
        return rows
    except Exception:
        return []


def query_gpu_memory() -> dict | None:
    """Passive nvidia-smi memory query (MiB); never creates a CUDA context."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW)
        line = (r.stdout or "").strip().splitlines()[0]
        used, free, total = [int(x.strip()) for x in line.split(",")[:3]]
        return {"memory_used_mib": used, "memory_free_mib": free, "memory_total_mib": total}
    except Exception:
        return None


def check_benchmark_allowed(*, needs_gpu: bool = True, cpu_threads: int = 1,
                            allow_live_cpu: bool = False, processes=None,
                            lock_held=None, lock_paths=None, gpu_info=None,
                            min_free_vram_mib: int | None = None) -> dict:
    """Validate that a benchmark will not compete with live OpenDub; raise otherwise.

    Returns a small report dict on success (useful for logging/benchmark metadata).
    """
    pids = query_opendub_pids(processes=processes)
    if lock_held is None:
        paths = lock_paths if lock_paths is not None else default_lock_paths()
        lock_held = any(is_lock_held(p) for p in paths)
    live = bool(pids) or bool(lock_held)
    if live and needs_gpu:
        raise LiveSessionActiveError(
            f"Refusing GPU benchmark while OpenDub is running (opendub PIDs={pids}, "
            f"instance_lock_held={bool(lock_held)}). Stop live OpenDub first; do not kill "
            "OpenDub from a benchmark script. Passive log/nvidia-smi checks only.")
    if live and not needs_gpu and int(cpu_threads or 1) > 2 and not allow_live_cpu:
        raise LiveSessionActiveError(
            f"Refusing {cpu_threads}-thread CPU benchmark while OpenDub is running "
            f"(PIDs={pids}); live Demucs/Whisper/MT share the CPU. Pass allow_live_cpu=True "
            "only with explicit user authorization.")
    gpu = gpu_info if gpu_info is not None else (query_gpu_memory() if needs_gpu and min_free_vram_mib is not None else None)
    if needs_gpu and min_free_vram_mib is not None:
        if not gpu or int(gpu.get("memory_free_mib", 0)) < int(min_free_vram_mib):
            raise RuntimeError(
                f"Insufficient free GPU memory for benchmark: {gpu} "
                f"(need >= {min_free_vram_mib} MiB free).")
    return {
        "live_detected": live,
        "opendub_pids": pids,
        "lock_held": bool(lock_held),
        "gpu": gpu,
    }


# Convenience alias with the verb used by benchmark scripts.
enforce_benchmark_allowed = check_benchmark_allowed
