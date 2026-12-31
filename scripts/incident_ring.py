"""Rolling source-audio ring and rate-limited incident evidence bundles.

Stage 1 diagnostics: keep the last N seconds of selected-app audio (48 kHz stereo when
available, plus the 16 kHz mono capture tap) in RAM and write a bundle on specific failure
signatures (speech active but no chunks emitted, raw original layer held over no-music
windows, unexpected raw-layer/dub overlap).  File writes happen on a background thread so
capture/worker threads never block on disk.
"""
from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np


class AudioRing:
    """Fixed-capacity multichannel float32 ring buffer with chronological snapshots."""

    def __init__(self, channels: int, sample_rate: int, seconds: float):
        self.channels = max(1, int(channels))
        self.sample_rate = int(sample_rate)
        self.cap = max(1, int(round(float(seconds) * float(self.sample_rate))))
        self._buf = None
        self._pos = 0
        self._total = 0
        self._lock = threading.Lock()

    def append(self, samples):
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2 or x.shape[1] != self.channels or x.shape[0] == 0:
            return
        n = int(x.shape[0])
        with self._lock:
            if self._buf is None:
                self._buf = np.zeros((self.cap, self.channels), dtype=np.float32)
            if n >= self.cap:
                self._buf[:] = x[-self.cap:]
                self._pos = 0
            else:
                end = self._pos + n
                if end <= self.cap:
                    self._buf[self._pos:end] = x
                else:
                    k = self.cap - self._pos
                    self._buf[self._pos:] = x[:k]
                    self._buf[:n - k] = x[k:]
                self._pos = end % self.cap
            self._total = min(self.cap, self._total + n)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            total = int(self._total)
            if total <= 0 or self._buf is None:
                return np.zeros((0, self.channels), dtype=np.float32)
            if total < self.cap or self._pos == 0:
                return self._buf[:total].copy()
            return np.concatenate([self._buf[self._pos:], self._buf[:self._pos]], axis=0)

    def __len__(self) -> int:
        with self._lock:
            return int(self._total)


class SpeechNoChunkTrigger:
    """True once when FireRed speech stays high for `min_duration_s` without chunk emission."""

    def __init__(self, min_duration_s: float = 8.0, speech_frac: float = 0.30):
        self.min_duration_s = max(0.5, float(min_duration_s))
        self.speech_frac = max(0.0, float(speech_frac))
        self.start = None
        self.fired = False

    def on_window(self, now: float, speech_frac: float) -> bool:
        if float(speech_frac) >= self.speech_frac:
            if self.start is None:
                self.start = float(now)
            if not self.fired and (float(now) - self.start) >= self.min_duration_s:
                self.fired = True
                return True
            return False
        self.start = None
        self.fired = False
        return False

    def on_chunk(self):
        self.start = None
        self.fired = False


class SustainedCondition:
    """True once while a condition remains true for `min_duration_s`; re-arms when false."""

    def __init__(self, min_duration_s: float = 1.0):
        self.min_duration_s = max(0.0, float(min_duration_s))
        self.start = None
        self.fired = False

    def update(self, cond: bool, now: float) -> bool:
        if not cond:
            self.start = None
            self.fired = False
            return False
        if self.start is None:
            self.start = float(now)
        if not self.fired and (float(now) - self.start) >= self.min_duration_s:
            self.fired = True
            return True
        return False


def _safe_name(text: str) -> str:
    keep = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in str(text or "incident"))
    return keep.strip("-")[:60] or "incident"


class IncidentRecorder:
    """Keeps rolling source rings + events and writes rate-limited bundle directories."""

    def __init__(self, root, log=None, ring_seconds: float = 60.0, min_interval_s: float = 180.0,
                 keep: int = 10, stereo_sr: int = 48000, mono_sr: int = 16000,
                 metadata_fn=None, sync: bool = False):
        self.root = Path(root)
        self.log = log
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.keep = max(1, int(keep))
        self.metadata_fn = metadata_fn
        self.sync = bool(sync)
        self.stereo = AudioRing(2, stereo_sr, ring_seconds)
        self.mono = AudioRing(1, mono_sr, ring_seconds)
        self._events = deque(maxlen=4000)
        self._t0 = time.time()
        self._lock = threading.Lock()
        self._last_flush = 0.0
        self._flushing = False
        self._threads = []

    def reset_clock(self):
        self._t0 = time.time()

    def record_event(self, kind: str, **fields):
        ev = {"t": round(time.time() - self._t0, 3), "wall": round(time.time(), 3),
              "kind": str(kind)}
        ev.update(fields)
        with self._lock:
            self._events.append(ev)

    def push_stereo(self, samples):
        self.stereo.append(samples)

    def push_mono16k(self, samples):
        self.mono.append(samples)

    def _next_path(self, reason: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}-{_safe_name(reason)}"
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / base
            n = 2
            while path.exists():
                path = self.root / f"{base}-{n}"
                n += 1
            try:
                path.mkdir(parents=True, exist_ok=True)   # reserve name
            except Exception:
                pass
        return path

    def flush(self, reason: str, force: bool = False, sync: bool | None = None):
        now = time.time()
        with self._lock:
            if self._flushing:
                return None
            if not force and self._last_flush > 0.0 and (now - self._last_flush) < self.min_interval_s:
                return None
            self._flushing = True
            self._last_flush = now
        try:
            stereo = self.stereo.snapshot()
            mono = self.mono.snapshot()
            with self._lock:
                events = list(self._events)
            meta = {
                "reason": str(reason),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "ring_seconds": round(self.stereo.cap / max(1, self.stereo.sample_rate), 3),
                "stereo_frames": int(stereo.shape[0]),
                "stereo_sr": int(self.stereo.sample_rate),
                "mono_frames": int(mono.shape[0]),
                "mono_sr": int(self.mono.sample_rate),
                "events": len(events),
            }
            if callable(self.metadata_fn):
                try:
                    extra = self.metadata_fn()
                    if isinstance(extra, dict):
                        meta.update(extra)
                except Exception:
                    pass
            path = self._next_path(reason)
        except Exception:
            with self._lock:
                self._flushing = False
            raise
        do_sync = self.sync if sync is None else bool(sync)
        if do_sync:
            self._write_bundle(path, reason, stereo, mono, events, meta)
            with self._lock:
                self._flushing = False
            return path
        t = threading.Thread(target=self._finish_async, args=(path, reason, stereo, mono, events, meta),
                             daemon=True, name="opendub-incident-writer")
        self._threads = [x for x in self._threads if x.is_alive()][-3:] + [t]
        t.start()
        return path

    def _finish_async(self, path, reason, stereo, mono, events, meta):
        try:
            self._write_bundle(path, reason, stereo, mono, events, meta)
        finally:
            with self._lock:
                self._flushing = False

    def _write_bundle(self, path: Path, reason: str, stereo: np.ndarray, mono: np.ndarray,
                      events: list, meta: dict):
        try:
            path.mkdir(parents=True, exist_ok=True)
            try:
                import soundfile as sf
            except Exception:
                sf = None
            if stereo.size and sf is not None:
                sf.write(str(path / "source_stereo.wav"), stereo, int(meta.get("stereo_sr") or 48000),
                         subtype="FLOAT")
            if mono.size and sf is not None:
                sf.write(str(path / "source_mono16k.wav"), mono[:, 0], int(meta.get("mono_sr") or 16000),
                         subtype="FLOAT")
            with open(path / "events.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for ev in events:
                    f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
            with open(path / "metadata.json", "w", encoding="utf-8", newline="\n") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
                f.write("\n")
            self._prune()
            if self.log:
                self.log(f"incident bundle saved ({reason}): {path}")
        except Exception as e:
            if self.log:
                self.log(f"incident bundle write failed ({reason}): {e}")

    def _prune(self):
        try:
            dirs = [p for p in self.root.iterdir() if p.is_dir()]
            dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for old in dirs[self.keep:]:
                try:
                    shutil.rmtree(old)
                except Exception:
                    pass
        except Exception:
            pass
