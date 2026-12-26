# pulse.py — Linux audio backend for OpenDub (PulseAudio, or PipeWire's pulse layer)
#
# Uses the standard PulseAudio CLI tools (pactl / pacat / parec):
#   * list sinks / default sink / sink-inputs (= apps currently playing audio)
#   * move an app's stream to a silent null sink      -> App (Mute and Dub Over) mode
#   * capture a monitor source (parec, raw s16le)     -> system loopback / muted app mix
#   * play raw PCM to a sink (pacat)                  -> English dub / preview
#
# Tools are looked up on PATH first; if missing, a user-extracted copy under
# ~/.local/opt/wslpulse/root (see D:\Tools\wsl\WSL-NOTES.md) is used automatically.
# Override the location with OPENDUB_PULSE_ROOT=<root containing usr/bin/...>.
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

APP_SINK = "OpenDub"          # null-sink name used in App (Mute and Dub Over) mode
_TOOLS_CACHE = {"done": False, "tools": None}


def _make_env(root: Path | None) -> dict:
    env = os.environ.copy()
    if root is not None:
        lib1 = root / "usr" / "lib" / "x86_64-linux-gnu"
        lib2 = lib1 / "pulseaudio"
        paths = [str(p) for p in (lib1, lib2) if p.is_dir()]
        old = env.get("LD_LIBRARY_PATH")
        if old:
            paths.append(old)
        env["LD_LIBRARY_PATH"] = ":".join(paths)
    if not env.get("PULSE_SERVER") and Path("/mnt/wslg/PulseServer").exists():
        env["PULSE_SERVER"] = "unix:/mnt/wslg/PulseServer"
    return env


def find_tools() -> dict | None:
    """{'pactl','pacat','parec','env'} or None when PulseAudio tools are unavailable."""
    if _TOOLS_CACHE["done"]:
        return _TOOLS_CACHE["tools"]
    res = None
    tools = {t: shutil.which(t) for t in ("pactl", "pacat", "parec")}
    if all(tools.values()):
        res = {**tools, "env": _make_env(None)}
    else:
        roots = []
        if os.environ.get("OPENDUB_PULSE_ROOT"):
            roots.append(Path(os.environ["OPENDUB_PULSE_ROOT"]))
        roots.append(Path.home() / ".local" / "opt" / "wslpulse" / "root")
        for root in roots:
            b = root / "usr" / "bin"
            if all((b / t).is_file() for t in ("pactl", "pacat", "parec")):
                res = {t: str(b / t) for t in ("pactl", "pacat", "parec")}
                res["env"] = _make_env(root)
                break
    _TOOLS_CACHE["done"] = True
    _TOOLS_CACHE["tools"] = res
    return res


def available() -> bool:
    return find_tools() is not None


def _run(args, timeout: float = 6.0):
    t = find_tools()
    if not t:
        raise RuntimeError("PulseAudio tools not found (pactl/pacat/parec)")
    return subprocess.run([t[args[0]]] + [str(a) for a in args[1:]], env=t["env"],
                          capture_output=True, text=True, timeout=timeout)


def _json(args):
    r = _run(args, timeout=6.0)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "pactl failed").strip()[:200])
    return json.loads(r.stdout or "[]")


def list_sinks() -> list[dict]:
    """[{index, name, description, state, monitor}] — monitor is '<sink>.monitor'."""
    out = []
    for s in _json(["pactl", "-f", "json", "list", "sinks"]):
        name = s.get("name") or ""
        out.append({"index": s.get("index"), "name": name,
                    "description": s.get("description") or name,
                    "state": s.get("state") or "", "monitor": name + ".monitor"})
    return out


def list_sources() -> list[dict]:
    """[{name, description}] — non-monitor input sources (microphones, headsets, virtual inputs)."""
    out = []
    try:
        items = _json(["pactl", "-f", "json", "list", "sources"])
    except Exception:
        return []
    for s in items:
        name = s.get("name") or ""
        if not name or name.endswith(".monitor"):
            continue
        out.append({"name": name, "description": s.get("description") or name})
    return out


def default_sink() -> str:
    try:
        r = _run(["pactl", "get-default-sink"], timeout=4.0)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    try:
        r = _run(["pactl", "info"], timeout=4.0)
        for line in r.stdout.splitlines():
            if line.lower().startswith("default sink:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def default_source() -> str:
    try:
        r = _run(["pactl", "get-default-source"], timeout=4.0)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    try:
        r = _run(["pactl", "info"], timeout=4.0)
        for line in r.stdout.splitlines():
            if line.lower().startswith("default source:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def list_sink_inputs() -> list[dict]:
    """[{index, name, pid, media, sink, corked}] — the apps/streams currently playing audio."""
    try:
        items = _json(["pactl", "-f", "json", "list", "sink-inputs"])
    except Exception:
        return []
    out = []
    for it in items:
        props = it.get("properties") or {}
        name = (props.get("application.name") or props.get("application.process.binary")
                or props.get("media.name") or "unknown")
        try:
            pid = int(str(props.get("application.process.id") or "0").strip() or 0)
        except Exception:
            pid = 0
        out.append({"index": it.get("index"), "name": str(name), "pid": pid,
                    "media": str(props.get("media.name") or ""), "sink": it.get("sink"),
                    "corked": bool(it.get("corked"))})
    return out


def move_sink_input(index, sink) -> bool:
    try:
        return _run(["pactl", "move-sink-input", int(index), sink], timeout=5.0).returncode == 0
    except Exception:
        return False


def set_default_sink(name) -> bool:
    try:
        return _run(["pactl", "set-default-sink", name], timeout=5.0).returncode == 0
    except Exception:
        return False


def load_null_sink(name: str = APP_SINK, description: str = "OpenDubSilent") -> int:
    """Load module-null-sink. `description` must NOT contain spaces (pactl splits module args on
    whitespace -> 'Module initialization failed')."""
    r = _run(["pactl", "load-module", "module-null-sink", f"sink_name={name}",
              f"sink_properties=device.description={description}"], timeout=6.0)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "load-module failed").strip()[:200])
    txt = (r.stdout or "").strip().splitlines()
    return int(txt[-1]) if txt and txt[-1].strip().isdigit() else 0


def unload_module(module_id):
    if not module_id:
        return
    try:
        _run(["pactl", "unload-module", int(module_id)], timeout=6.0)
    except Exception:
        pass


def start_capture(device: str, rate: int, channels: int = 1, name: str = "OpenDub capture"):
    """Start recording raw s16le PCM from a Pulse source (e.g. 'RDPSink.monitor') -> Popen(stdout=PIPE)."""
    t = find_tools()
    if not t:
        raise RuntimeError("PulseAudio tools not found (parec missing)")
    cmd = [t["parec"], "--raw", "--format=s16le", f"--rate={int(rate)}", f"--channels={int(channels)}",
           f"--device={device}", f"--client-name={name}", "--latency-msec=60"]
    return subprocess.Popen(cmd, env=t["env"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0)


def start_playback(device: str, rate: int, channels: int = 1, name: str = "OpenDub"):
    """Start playback of raw s16le PCM to a sink -> Popen(stdin=PIPE)."""
    t = find_tools()
    if not t:
        raise RuntimeError("PulseAudio tools not found (pacat missing)")
    cmd = [t["pacat"], "--playback", "--raw", "--format=s16le", f"--rate={int(rate)}",
           f"--channels={int(channels)}", f"--device={device}", f"--client-name={name}"]
    return subprocess.Popen(cmd, env=t["env"], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)


def play_file(path: str, device: str | None = None, timeout: float = 120.0) -> bool:
    """Play a WAV/audio file to a sink (blocking). Returns True on success."""
    t = find_tools()
    if not t:
        return False
    cmd = [t["pacat"], "--playback", "--client-name=OpenDub preview"]
    if device:
        cmd.append(f"--device={device}")
    cmd.append(str(path))
    try:
        return subprocess.run(cmd, env=t["env"], timeout=timeout,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except Exception:
        return False
