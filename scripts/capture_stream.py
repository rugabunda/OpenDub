#!/usr/bin/env python3
"""Offline debug capture for OpenDub: record an app's audio with a timestamped event index.

Captures the source app (per-process WASAPI loopback) to rotating 16 kHz mono WAV segments,
writes session/status metadata, and optionally tails an OpenDub session log into events.jsonl
with flags for no-speech retries, duplicates, overlap-only skips, and repetition collapses.

Example:
  python scripts/capture_stream.py --pid 43692 --out-dir D:/AI/Audio/Zen-Audio/recordings/debug-1 \
      --duration-hours 8 --log-file D:/AI/Audio/Zen-Audio/logs/OpenDub-v0.1.28-20261226-233159.log
Stop cleanly by creating a file named STOP inside the output directory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_FRAME = 2  # mono int16

FLAG_PATTERNS = {
    "no_speech_gate": "whisper no-speech gate hit",
    "repetition_collapsed": "whisper repetition collapsed",
    "duplicate_skipped": "skipped duplicate",
    "non_speech_label_skipped": "non-speech source label skipped",
    "overlap_only_skipped": "overlap-only speech",
    "overlap_removed": "overlap: removed repeated boundary text",
    "whisper_error": "whisper error",
    "tts_error": "TTS error",
    "auto_reset": "realtime clone: voices reset",
    "manual_clear": "realtime clone: voices cleared",
    "auto_reset_graceful": "auto-reset graceful",
}
_LOG_TS_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+")


def iso_local(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def classify_line(line: str) -> list[str]:
    low = line.lower()
    return [flag for flag, needle in FLAG_PATTERNS.items() if needle.lower() in low]


class WavWriter:
    """Minimal streaming 16-bit PCM WAV writer whose header stays valid while recording."""

    def __init__(self, path: Path, sr: int = SAMPLE_RATE, channels: int = 1):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sr = int(sr)
        self.channels = int(channels)
        self.frames = 0
        self._last_sync = 0.0
        self._f = open(self.path, "wb")
        self._write_header()
        self._f.flush()

    def _write_header(self) -> None:
        data_bytes = self.frames * BYTES_PER_FRAME * self.channels
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ", 16, 1, self.channels,
            self.sr, self.sr * self.channels * BYTES_PER_FRAME, self.channels * BYTES_PER_FRAME,
            16, b"data", data_bytes,
        )
        pos = self._f.tell()
        self._f.seek(0)
        self._f.write(hdr)
        self._f.seek(max(pos, 44))
        self._last_sync = time.monotonic()

    def write(self, samples) -> int:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return 0
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        self._f.write(pcm)
        self.frames += int(x.size)
        return int(x.size)

    def sync(self, force: bool = False) -> None:
        if force or (time.monotonic() - self._last_sync) >= 2.0:
            self._write_header()
            self._f.flush()

    def close(self) -> None:
        try:
            self._write_header()
            self._f.flush()
            try:
                os.fsync(self._f.fileno())
            except Exception:
                pass
        finally:
            self._f.close()


class LogFollower(threading.Thread):
    """Tail an OpenDub session log and append parsed events with capture offsets and flags."""

    def __init__(self, log_path: Path, events_path: Path, start_epoch: float,
                 stop_ev: threading.Event, counts: dict, lock: threading.Lock):
        super().__init__(daemon=True, name="opendub-capture-log")
        self.log_path = Path(log_path)
        self.events_path = Path(events_path)
        self.start_epoch = float(start_epoch)
        self.stop_ev = stop_ev
        self.counts = counts
        self.lock = lock
        self.events_seen = 0

    def run(self) -> None:
        try:
            f = open(self.log_path, "rb")
            f.seek(0, os.SEEK_END)
        except Exception:
            f = None
        out = open(self.events_path, "a", encoding="utf-8")
        buf = b""
        try:
            while not self.stop_ev.is_set():
                if f is None:
                    try:
                        f = open(self.log_path, "rb")
                        f.seek(0, os.SEEK_END)
                    except Exception:
                        f = None
                if f is not None:
                    try:
                        data = f.read()
                    except Exception:
                        data = b""
                    if data:
                        buf += data
                        while b"\n" in buf:
                            raw, buf = buf.split(b"\n", 1)
                            line = raw.decode("utf-8", "replace").rstrip("\r")
                            if not line.strip():
                                continue
                            now = time.time()
                            m = _LOG_TS_RE.match(line)
                            rec = {
                                "seen_epoch": round(now, 3),
                                "seen_iso": iso_local(now),
                                "offset_s": round(now - self.start_epoch, 2),
                                "flags": classify_line(line),
                                "line": line,
                            }
                            if m:
                                rec["log_time"] = m.group(1)
                            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            out.flush()
                            self.events_seen += 1
                            with self.lock:
                                for flag in rec["flags"]:
                                    self.counts[flag] = self.counts.get(flag, 0) + 1
                    else:
                        # handle log rotation/truncation
                        try:
                            if f.tell() > self.log_path.stat().st_size:
                                f.close()
                                f = open(self.log_path, "rb")
                                buf = b""
                        except Exception:
                            pass
                self.stop_ev.wait(0.5)
        finally:
            try:
                out.close()
            finally:
                if f is not None:
                    try:
                        f.close()
                    except Exception:
                        pass


class CaptureSession:
    """Record PCM chunks into rotating WAV segments plus metadata/status files."""

    def __init__(self, out_dir: Path, sr: int = SAMPLE_RATE, segment_seconds: float = 600.0,
                 base_name: str = "stream", start_epoch: float | None = None, meta: dict | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sr = int(sr)
        self.segment_seconds = max(5.0, float(segment_seconds))
        self.base_name = base_name
        self.start_epoch = float(start_epoch if start_epoch is not None else time.time())
        self.start_mono = time.monotonic()
        self.meta = dict(meta or {})
        self.segments_path = self.out_dir / "segments.jsonl"
        self.session_path = self.out_dir / "session.json"
        self.status_path = self.out_dir / "status.json"
        self.closed_segments: list[dict] = []
        self._seg_index = 0
        self._writer: WavWriter | None = None
        self._cur: dict | None = None
        self.total_frames = 0
        self.padded_s = 0.0
        self.peak = 0.0
        self._last_status = 0.0
        self._last_sync = 0.0
        self._write_session("recording")
        self._open_segment(self.start_epoch)

    def _next_segment_path(self, start_epoch: float) -> Path:
        stamp = datetime.fromtimestamp(start_epoch).strftime("%Y%m%d-%H%M%S")
        p = self.out_dir / f"{self.base_name}-{stamp}-{self._seg_index:03d}.wav"
        self._seg_index += 1
        return p

    def _open_segment(self, start_epoch: float) -> None:
        path = self._next_segment_path(start_epoch)
        self._writer = WavWriter(path, self.sr, 1)
        self._cur = {
            "file": path.name, "start_epoch": round(start_epoch, 3),
            "start_iso": iso_local(start_epoch), "frames": 0, "peak": 0.0,
            "padded_s": 0.0, "sr": self.sr,
        }

    def _close_segment(self, end_epoch: float) -> None:
        if self._writer is None or self._cur is None:
            return
        self._writer.close()
        cur = self._cur
        cur["end_epoch"] = round(end_epoch, 3)
        cur["end_iso"] = iso_local(end_epoch)
        cur["duration_s"] = round(cur["frames"] / float(self.sr), 3)
        cur["end_reason"] = "rotate"
        self.closed_segments.append(cur)
        with open(self.segments_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(cur, ensure_ascii=False) + "\n")
        self._cur = None
        self._writer = None

    def write_audio(self, samples, wall_epoch: float | None = None) -> int:
        if self._writer is None:
            self._open_segment(wall_epoch or time.time())
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return 0
        n = self._writer.write(x)
        self.total_frames += n
        self.peak = max(self.peak, float(np.max(np.abs(x))))
        if self._cur is not None:
            self._cur["frames"] += n
            self._cur["peak"] = max(self._cur["peak"], float(np.max(np.abs(x))))
        now_mono = time.monotonic()
        if (self._cur and self._cur["frames"] >= self.segment_seconds * self.sr):
            self._close_segment(time.time())
            self._open_segment(time.time())
        if now_mono - self._last_sync >= 2.0:
            self._writer.sync()
            self._last_sync = now_mono
        return n

    def pad_silence(self, seconds: float) -> None:
        n = int(round(float(seconds) * self.sr))
        if n <= 0:
            return
        self.write_audio(np.zeros(n, dtype=np.float32))
        self.padded_s += n / float(self.sr)
        if self._cur is not None:
            self._cur["padded_s"] = round(self._cur.get("padded_s", 0.0) + n / float(self.sr), 3)

    def audio_seconds(self) -> float:
        return self.total_frames / float(self.sr)

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_mono

    def write_status(self, extra: dict | None = None, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_status) < 2.0:
            return
        self._last_status = now
        cur = dict(self._cur or {})
        status = {
            "state": "recording",
            "started_at": iso_local(self.start_epoch),
            "started_epoch": round(self.start_epoch, 3),
            "updated_at": iso_local(time.time()),
            "elapsed_s": round(self.elapsed_seconds(), 2),
            "audio_s": round(self.audio_seconds(), 2),
            "padded_s": round(self.padded_s, 2),
            "ratio": round(self.audio_seconds() / max(0.001, self.elapsed_seconds()), 4),
            "total_peak": round(self.peak, 4),
            "segments_closed": len(self.closed_segments),
            "current_segment": cur,
            "output_bytes": int(sum(s.get("frames", 0) for s in self.closed_segments) * BYTES_PER_FRAME
                                + (self._writer.frames if self._writer else 0) * BYTES_PER_FRAME),
        }
        if extra:
            status.update(extra)
        atomic_write_json(self.status_path, status)

    def _write_session(self, state: str, ended_epoch: float | None = None) -> None:
        data = {
            "state": state,
            "started_at": iso_local(self.start_epoch),
            "started_epoch": round(self.start_epoch, 3),
            "sample_rate": self.sr,
            "channels": 1,
            "bits": 16,
            "segment_seconds": self.segment_seconds,
            "base_name": self.base_name,
            **self.meta,
        }
        if ended_epoch is not None:
            data["ended_at"] = iso_local(ended_epoch)
            data["ended_epoch"] = round(ended_epoch, 3)
            data["duration_s"] = round(self.audio_seconds(), 3)
            data["padded_s"] = round(self.padded_s, 2)
            data["segments_closed"] = len(self.closed_segments)
        atomic_write_json(self.session_path, data)

    def finish(self) -> dict:
        end_epoch = time.time()
        self._close_segment(end_epoch)
        self._write_session("finished", end_epoch)
        self.write_status({"state": "finished", "ended_at": iso_local(end_epoch)}, force=True)
        return {"ended_epoch": end_epoch, "duration_s": self.audio_seconds(),
                "padded_s": self.padded_s, "segments": len(self.closed_segments)}


def _resolve_process_name(pid: int) -> str:
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buf))
            if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return Path(buf.value).name
        finally:
            k32.CloseHandle(h)
    except Exception:
        pass
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record an app's audio + OpenDub event index for debugging.")
    ap.add_argument("--pid", type=int, required=True, help="target process id (e.g. browser playing the stream)")
    ap.add_argument("--out-dir", required=True, help="capture folder (WAV segments, session/status, events)")
    ap.add_argument("--segment-seconds", type=float, default=600.0, help="WAV rotation interval (default 600)")
    ap.add_argument("--duration-hours", type=float, default=0.0, help="stop after N hours (0 = until STOP/stopped)")
    ap.add_argument("--duration-seconds", type=float, default=0.0, help="stop after N seconds (testing override)")
    ap.add_argument("--log-file", default="", help="optional OpenDub session log to tail into events.jsonl")
    ap.add_argument("--base-name", default="stream", help="WAV filename prefix (default stream)")
    ap.add_argument("--status-interval", type=float, default=2.0, help="status.json refresh seconds")
    ap.add_argument("--stop-file", default="", help="stop when this file exists (default OUT_DIR/STOP)")
    args = ap.parse_args(argv)

    if os.name != "nt":
        print("capture_stream.py currently supports Windows process loopback only", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(args.stop_file).expanduser() if args.stop_file else (out_dir / "STOP")
    duration_s = float(args.duration_seconds) if args.duration_seconds > 0 else float(args.duration_hours) * 3600.0

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from procloop import ProcessLoopback  # noqa: E402

    stop_ev = threading.Event()
    counts: dict[str, int] = {}
    lock = threading.Lock()
    log_path = Path(args.log_file).expanduser() if args.log_file else None

    cap = ProcessLoopback(int(args.pid))
    start_epoch = time.time()
    meta = {
        "pid": int(args.pid),
        "process_name": _resolve_process_name(int(args.pid)),
        "log_file": str(log_path) if log_path else "",
        "duration_limit_s": duration_s,
        "host": os.environ.get("COMPUTERNAME", ""),
    }
    sess = CaptureSession(out_dir, SAMPLE_RATE, args.segment_seconds, args.base_name, start_epoch, meta)
    follower = None
    if log_path is not None:
        follower = LogFollower(log_path, out_dir / "events.jsonl", start_epoch, stop_ev, counts, lock)
        follower.start()

    last_print = start_epoch
    stop_reason = "stopped"
    try:
        while not stop_ev.is_set():
            if stop_file.exists():
                stop_reason = "stop-file"
                break
            elapsed = time.monotonic() - sess.start_mono
            if duration_s > 0 and elapsed >= duration_s:
                stop_reason = "duration"
                break
            a = cap.read()
            if a is not None and len(a):
                sess.write_audio(a, time.time())
            else:
                gap = sess.elapsed_seconds() - sess.audio_seconds()
                if gap > 0.75:
                    sess.pad_silence(gap)
            now = time.time()
            with lock:
                ev_counts = dict(counts)
            extra = {"events_seen": follower.events_seen if follower else 0, "event_counts": ev_counts}
            sess.write_status(extra)
            if now - last_print >= 30.0:
                last_print = now
                print(f"[capture] elapsed={sess.elapsed_seconds():.1f}s audio={sess.audio_seconds():.1f}s "
                      f"padded={sess.padded_s:.1f}s seg={len(sess.closed_segments)} peak={sess.peak:.3f} "
                      f"events={extra['events_seen']}", flush=True)
            time.sleep(0.015)
    except KeyboardInterrupt:
        stop_reason = "keyboard"
    except Exception as e:
        stop_reason = f"error: {e}"
        print(f"[capture] error: {e}", file=sys.stderr, flush=True)
    finally:
        stop_ev.set()
        try:
            cap.stop()
        except Exception:
            pass
        if follower is not None:
            follower.join(timeout=2.0)
        res = sess.finish()
        with lock:
            ev_counts = dict(counts)
        sess.write_status({"state": "finished", "stop_reason": stop_reason, "ended_at": iso_local(res["ended_epoch"]),
                           "events_seen": follower.events_seen if follower else 0, "event_counts": ev_counts}, force=True)
        print(f"[capture] finished ({stop_reason}): audio={res['duration_s']:.1f}s padded={res['padded_s']:.1f}s "
              f"segments={res['segments']} out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
