"""Record OpenDub's dubbed output with a realtime timeline, pre-roll, and subtitle sidecars."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from capture_stream import WavWriter


def iso_local(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def _fmt_ts(seconds: float, sep: str = ",") -> str:
    ms = int(round(max(0.0, float(seconds)) * 1000.0))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


class OutputRecorder:
    """Continuously tracks the dub output timeline (including silence gaps) and records on demand.

    Call `reset()` when a new dubbing session starts, then `tick()` from the playback loop and
    `feed(samples, sr)` for each played block, with `cue_begin(text)` / `cue_end()` around each
    spoken chunk. `start(meta, include_preroll=True)` opens a timestamped WAV and includes up to
    `preroll_seconds` of recent output; `stop()` finalizes it plus `.json` / `.srt` / `.vtt` sidecars.
    """

    def __init__(self, out_dir, preroll_seconds: float = 15.0, log=None):
        self.out_dir = Path(out_dir)
        self.preroll_seconds = max(0.0, float(preroll_seconds))
        self._log = log
        self._lock = threading.RLock()
        self._sr = 0
        self._ring = np.zeros(0, dtype=np.float32)
        self._ring_cap = 0
        self._ring_pos = 0
        self._ring_filled = 0
        self._total_frames = 0
        self._last_mono = time.monotonic()
        self._cues: list[dict] = []
        self._active_cue: dict | None = None
        self._rec: dict | None = None
        self._pending: dict | None = None
        self.last_finished: dict | None = None

    # ---------- logging / lifecycle ----------
    def set_log(self, log) -> None:
        self._log = log

    def _emit(self, msg: str) -> None:
        cb = self._log
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def reset(self) -> None:
        with self._lock:
            if self._rec is not None:
                self._finalize_locked("reset")
            self._pending = None
            self._sr = 0
            self._ring = np.zeros(0, dtype=np.float32)
            self._ring_cap = 0
            self._ring_pos = 0
            self._ring_filled = 0
            self._total_frames = 0
            self._last_mono = time.monotonic()
            self._cues = []
            self._active_cue = None

    def is_active(self) -> bool:
        with self._lock:
            return self._rec is not None

    def is_pending(self) -> bool:
        with self._lock:
            return self._pending is not None

    def status(self) -> dict:
        with self._lock:
            rec = self._rec
            if rec is None:
                return {"active": False, "pending": self._pending is not None,
                        "sample_rate": self._sr, "timeline_s": round(self._total_frames / self._sr, 3) if self._sr else 0.0}
            return {
                "active": True,
                "path": rec["path"],
                "sample_rate": rec["sample_rate"],
                "duration_s": round(rec["frames"] / float(rec["sample_rate"]), 3),
                "preroll_s": round(rec["included_preroll_s"], 2),
                "cues": len(self._visible_cues_locked(rec)),
            }

    # ---------- timeline / ring buffer ----------
    def _ensure_sr_locked(self, sr) -> None:
        try:
            sr = int(sr)
        except Exception:
            return
        if sr <= 0 or sr == self._sr:
            return
        old_sr = self._sr
        if self._rec is not None:
            self._finalize_locked("sample rate change")
        self._sr = sr
        self._ring_cap = max(1, int(round(self.preroll_seconds * sr)))
        self._ring = np.zeros(self._ring_cap, dtype=np.float32)
        self._ring_pos = 0
        self._ring_filled = 0
        self._total_frames = 0
        self._last_mono = time.monotonic()
        self._cues = []
        if old_sr != 0:
            self._active_cue = None

    def _ring_tail_locked(self, n: int) -> np.ndarray:
        if n <= 0 or self._ring_filled <= 0:
            return np.zeros(0, dtype=np.float32)
        n = min(int(n), self._ring_filled)
        if self._ring_filled < self._ring_cap:
            return self._ring[:self._ring_filled][-n:].copy()
        start = (self._ring_pos - n) % self._ring_cap
        if start < self._ring_pos:
            return self._ring[start:self._ring_pos].copy()
        return np.concatenate([self._ring[start:], self._ring[:self._ring_pos]]).copy()

    def _ring_write_locked(self, x: np.ndarray) -> None:
        n = x.size
        cap = self._ring_cap
        if n <= 0 or cap <= 0:
            return
        if n >= cap:
            self._ring[:] = x[-cap:]
            self._ring_pos = 0
            self._ring_filled = cap
            return
        end = self._ring_pos + n
        if end <= cap:
            self._ring[self._ring_pos:end] = x
        else:
            first = cap - self._ring_pos
            self._ring[self._ring_pos:] = x[:first]
            self._ring[:end - cap] = x[first:]
        self._ring_pos = end % cap
        self._ring_filled = min(cap, self._ring_filled + n)

    def _append_locked(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        self._ring_write_locked(x)
        self._total_frames += int(x.size)
        rec = self._rec
        if rec is not None:
            rec["writer"].write(x)
            rec["frames"] += int(x.size)
            rec["writer"].sync()

    def _sync_to_now_locked(self) -> None:
        if self._sr <= 0:
            return
        now = time.monotonic()
        dt = now - self._last_mono
        if dt >= 0.004:
            n = int(round(dt * self._sr))
            if n > 0:
                self._last_mono += n / float(self._sr)
                self._append_locked(np.zeros(n, dtype=np.float32))

    # ---------- playback taps ----------
    def tick(self) -> None:
        with self._lock:
            if self._sr <= 0:
                self._last_mono = time.monotonic()
                return
            self._sync_to_now_locked()
            if self._pending is not None and self._rec is None:
                self._begin_recording_locked()

    def feed(self, samples, sr) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            self._ensure_sr_locked(sr)
            self._sync_to_now_locked()
            if self._pending is not None and self._rec is None:
                self._begin_recording_locked()
            if x.size:
                self._append_locked(x)
                self._last_mono += x.size / float(self._sr)
            elif self._rec is not None:
                self._rec["writer"].sync()

    def cue_begin(self, text: str) -> None:
        with self._lock:
            if self._sr > 0:
                self._sync_to_now_locked()
                start = self._total_frames / float(self._sr)
            else:
                start = 0.0
            if self._active_cue is not None:
                self._finish_active_cue_locked()
            self._active_cue = {"start": start, "text": str(text or "").strip()}

    def cue_end(self) -> None:
        with self._lock:
            if self._active_cue is None:
                return
            if self._sr > 0:
                self._sync_to_now_locked()
            self._finish_active_cue_locked()
            self._trim_cues_locked()
            if self._rec is not None:
                self._write_sidecars_locked()

    def _finish_active_cue_locked(self) -> None:
        cue = self._active_cue
        self._active_cue = None
        if not cue or not cue.get("text"):
            return
        end = (self._total_frames / float(self._sr)) if self._sr > 0 else cue["start"]
        if end <= cue["start"]:
            end = cue["start"] + 0.05
        self._cues.append({"start": float(cue["start"]), "end": float(end), "text": cue["text"]})

    def _trim_cues_locked(self) -> None:
        if self._sr <= 0:
            self._cues = []
            return
        now_tl = self._total_frames / float(self._sr)
        keep_from = now_tl - max(120.0, self.preroll_seconds + 60.0)
        self._cues = [c for c in self._cues if c["end"] >= keep_from][-200:]

    # ---------- recording ----------
    def start(self, meta: dict | None = None, include_preroll: bool = True, sr=None,
              label: str = "record output") -> dict:
        with self._lock:
            if sr is not None:
                self._ensure_sr_locked(sr)
            if self._rec is not None:
                return {"ok": True, "already": True, **self.status()}
            self._pending = {"meta": dict(meta or {}), "include_preroll": bool(include_preroll),
                             "label": str(label or "record output")}
            if self._sr > 0:
                return self._begin_recording_locked()
            return {"ok": True, "pending": True, "path": ""}

    def _begin_recording_locked(self) -> dict:
        pend = self._pending or {}
        self._pending = None
        sr = self._sr
        if sr <= 0:
            return {"ok": False, "path": ""}
        include = bool(pend.get("include_preroll", True))
        included_n = 0
        pre = np.zeros(0, dtype=np.float32)
        if include and self._ring_filled > 0 and self.preroll_seconds > 0:
            wanted = int(round(self.preroll_seconds * sr))
            pre = self._ring_tail_locked(wanted)
            included_n = pre.size
        total_tl = self._total_frames / float(sr)
        included_s = included_n / float(sr)
        file_start_tl = total_tl - included_s

        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"OpenDub-output-{stamp}"
        n = 1
        while (self.out_dir / (base + ".wav")).exists():
            base = f"OpenDub-output-{stamp}-{n}"
            n += 1
        wav_path = self.out_dir / (base + ".wav")
        writer = WavWriter(wav_path, sr, 1)
        if included_n:
            writer.write(pre)
        meta = dict(pend.get("meta") or {})
        started_epoch = time.time() - included_s
        self._rec = {
            "base": base,
            "path": str(wav_path),
            "json_path": str(self.out_dir / (base + ".json")),
            "srt_path": str(self.out_dir / (base + ".srt")),
            "vtt_path": str(self.out_dir / (base + ".vtt")),
            "writer": writer,
            "sample_rate": sr,
            "channels": 1,
            "bits": 16,
            "frames": included_n,
            "included_preroll_s": included_s,
            "file_start_tl": file_start_tl,
            "started_epoch": started_epoch,
            "started_at": iso_local(started_epoch),
            "meta": meta,
            "reason": "",
            "label": str(pend.get("label") or "record output"),
        }
        self._trim_cues_locked()
        self._write_sidecars_locked()
        pre_note = f" ({included_s:.1f}s pre-roll included)" if included_s > 0.05 else ""
        self._emit(f"{self._rec['label']}: on — {wav_path}{pre_note}")
        return {"ok": True, "path": str(wav_path), "included_preroll_s": round(included_s, 2)}

    def _visible_cues_locked(self, rec: dict) -> list[dict]:
        sr = rec["sample_rate"]
        file_start = rec["file_start_tl"]
        file_end = file_start + rec["frames"] / float(sr)
        cues = list(self._cues)
        if self._active_cue is not None and self._active_cue.get("text"):
            cur = max(self._active_cue["start"], self._total_frames / float(sr))
            cues.append({"start": self._active_cue["start"], "end": max(cur, self._active_cue["start"] + 0.05),
                         "text": self._active_cue["text"]})
        out = []
        for c in cues:
            if c["end"] <= file_start or c["start"] >= file_end:
                continue
            st = max(0.0, c["start"] - file_start)
            en = min(rec["frames"] / float(sr), c["end"] - file_start)
            if en <= st:
                continue
            out.append({"start": round(st, 3), "end": round(en, 3), "text": c["text"]})
        return out

    def _write_sidecars_locked(self) -> None:
        rec = self._rec
        if rec is None:
            return
        sr = rec["sample_rate"]
        duration = rec["frames"] / float(sr)
        cues = self._visible_cues_locked(rec)
        data = {
            "file": Path(rec["path"]).name,
            "sample_rate": sr,
            "channels": 1,
            "bits": 16,
            "recorded_s": round(duration, 3),
            "preroll_s": round(rec["included_preroll_s"], 2),
            "started_at": rec["started_at"],
            "started_epoch": round(rec["started_epoch"], 3),
            "updated_at": iso_local(time.time()),
            "meta": rec["meta"],
            "cues": cues,
        }
        _atomic_write_text(Path(rec["json_path"]), json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        srt_lines, vtt_lines = [], ["WEBVTT", ""]
        for i, c in enumerate(cues, 1):
            text = c["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
            srt_lines.append(f"{i}\n{_fmt_ts(c['start'])} --> {_fmt_ts(c['end'])}\n{text}\n")
            vtt_lines.append(f"{_fmt_ts(c['start'], '.')} --> {_fmt_ts(c['end'], '.')}\n{text}\n")
        _atomic_write_text(Path(rec["srt_path"]), "\n".join(srt_lines).rstrip() + "\n")
        _atomic_write_text(Path(rec["vtt_path"]), "\n".join(vtt_lines).rstrip() + "\n")

    def _finalize_locked(self, reason: str) -> dict:
        rec = self._rec
        self._pending = None
        if rec is None:
            return {"ok": False, "stopped": False}
        self._sync_to_now_locked()
        self._finish_active_cue_locked()
        self._trim_cues_locked()
        self._write_sidecars_locked()
        try:
            rec["writer"].close()
        except Exception:
            pass
        cues = self._visible_cues_locked(rec)
        duration = rec["frames"] / float(rec["sample_rate"])
        info = {
            "ok": True, "stopped": True, "path": rec["path"], "json_path": rec["json_path"],
            "srt_path": rec["srt_path"], "vtt_path": rec["vtt_path"],
            "duration_s": round(duration, 3), "preroll_s": round(rec["included_preroll_s"], 2),
            "cues": len(cues), "started_at": rec["started_at"], "reason": reason,
        }
        self._rec = None
        self.last_finished = info
        self._emit(f"{rec.get('label', 'record output')}: off — saved {Path(rec['path']).name} "
                   f"({duration:.1f}s, {len(cues)} cues)")
        return info

    def stop(self, reason: str = "") -> dict:
        with self._lock:
            if self._rec is None:
                had_pending = self._pending is not None
                self._pending = None
                if had_pending:
                    self._emit("record output: off — nothing recorded")
                return {"ok": False, "stopped": False, "pending_cancelled": had_pending}
            return self._finalize_locked(reason)
