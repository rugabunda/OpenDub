"""Sample-indexed FireRedVAD speech/singing/music activity timeline for chunking.

The FireRedVAD AED model emits one probability triple (speech, singing, music) per 10 ms
frame.  This module stores the newest predictions in a small circular buffer keyed by
absolute 16 kHz sample index, so the capture chunker can consult speech activity for a
specific 20 ms block (or segment range) while Whisper still receives the original PCM.
"""
from __future__ import annotations

import math
import threading

import numpy as np

FRAME_SHIFT = 160            # 10 ms at 16 kHz
SPEECH_FRAME_THR = 0.40
SINGING_FRAME_THR = 0.45
MUSIC_FRAME_THR = 0.50
SPEECH_ACTIVE_FRAC = 0.25    # fraction of active speech frames for "speech recently active"
SPEECH_ACTIVE_MEAN = 0.35
GUIDE_LOOKBACK_S = 0.60      # bridge FireRed's ~0.25 s evaluation hop and small jitter


def _empty_stats() -> dict:
    return {
        "frames": 0,
        "speech_mean": None, "speech_frac": None,
        "singing_mean": None, "singing_frac": None,
        "music_mean": None, "music_frac": None,
    }


def _stats_from_arrays(sp: np.ndarray, si: np.ndarray, mu: np.ndarray) -> dict:
    n = int(sp.size)
    if n <= 0:
        return _empty_stats()
    return {
        "frames": n,
        "speech_mean": float(np.mean(sp)),
        "speech_frac": float(np.mean(sp >= SPEECH_FRAME_THR)),
        "singing_mean": float(np.mean(si)),
        "singing_frac": float(np.mean(si >= SINGING_FRAME_THR)),
        "music_mean": float(np.mean(mu)),
        "music_frac": float(np.mean(mu >= MUSIC_FRAME_THR)),
    }


def is_speech_active(stats: dict | None) -> bool:
    """True when a frame-stats dict has enough speech evidence to guide chunking."""
    if not stats or int(stats.get("frames") or 0) <= 0:
        return False
    frac = float(stats.get("speech_frac") or 0.0)
    mean = float(stats.get("speech_mean") or 0.0)
    return frac >= SPEECH_ACTIVE_FRAC or mean >= SPEECH_ACTIVE_MEAN


class SpeechGuide:
    """Thread-safe circular timeline of per-10 ms (speech, singing, music) probabilities."""

    def __init__(self, capacity_frames: int = 12000):
        self.cap = max(8, int(capacity_frames))
        self._ids = np.full(self.cap, -1, dtype=np.int64)
        self._sp = np.zeros(self.cap, dtype=np.float32)
        self._si = np.zeros(self.cap, dtype=np.float32)
        self._mu = np.zeros(self.cap, dtype=np.float32)
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self._ids.fill(-1)

    def publish(self, start_sample: int, probs):
        """Publish frame probabilities from a FireRed window starting at `start_sample`.

        `probs` may be shape (frames, 3) in FireRed column order (speech, singing, music)
        or shape (frames,) speech-only probabilities.
        """
        p = np.asarray(probs, dtype=np.float32)
        if p.ndim == 1:
            sp = p
            si = np.zeros_like(p)
            mu = np.zeros_like(p)
        elif p.ndim == 2 and p.shape[1] >= 3:
            sp = p[:, 0]
            si = p[:, 1]
            mu = p[:, 2]
        elif p.ndim == 2 and p.shape[1] == 1:
            sp = p[:, 0]
            si = np.zeros_like(sp)
            mu = np.zeros_like(sp)
        else:
            return
        n = int(sp.size)
        if n <= 0:
            return
        if n > self.cap:
            drop = n - self.cap
            sp, si, mu = sp[drop:], si[drop:], mu[drop:]
            n = self.cap
            start_sample = int(start_sample) + drop * FRAME_SHIFT
        first = int(round(float(start_sample) / float(FRAME_SHIFT)))
        with self._lock:
            for k in range(n):
                fi = first + k
                if fi < 0:
                    continue
                slot = fi % self.cap
                self._ids[slot] = fi
                self._sp[slot] = sp[k]
                self._si[slot] = si[k]
                self._mu[slot] = mu[k]

    def stats(self, start_sample: int, end_sample: int) -> dict:
        """Frame statistics for frames overlapping [start_sample, end_sample)."""
        try:
            a = int(round(float(start_sample) / float(FRAME_SHIFT)))
            b = int(round(float(end_sample) / float(FRAME_SHIFT)))
        except Exception:
            return _empty_stats()
        if b <= a:
            return _empty_stats()
        with self._lock:
            ids = self._ids
            f0, f1 = max(0, a), b
            vals = []
            # Iterate the sample range; bounded by segment length (~900 frames for 9 s).
            for fi in range(f0, f1):
                slot = fi % self.cap
                if int(ids[slot]) == fi:
                    vals.append((self._sp[slot], self._si[slot], self._mu[slot]))
        if not vals:
            return _empty_stats()
        arr = np.asarray(vals, dtype=np.float32)
        return _stats_from_arrays(arr[:, 0], arr[:, 1], arr[:, 2])

    def active(self, now_sample: int, lookback_s: float = GUIDE_LOOKBACK_S):
        """Return True/False for recent speech activity, or None when no guide data exists.

        None lets the chunker preserve legacy amplitude-only behavior while FireRed is
        absent, disabled, or still warming up.
        """
        back = max(0.0, float(lookback_s)) * 16000.0
        st = self.stats(int(now_sample - back), int(now_sample))
        if int(st.get("frames") or 0) <= 0:
            return None
        return is_speech_active(st)


def _wmean(a, b, wa, wb):
    if a is None:
        return b
    if b is None:
        return a
    tot = float(wa) + float(wb)
    if tot <= 0:
        return a
    return (float(a) * float(wa) + float(b) * float(wb)) / tot


def _wdb(a, b, wa, wb):
    if a is None:
        return b
    if b is None:
        return a
    pa = float(wa) * (10.0 ** (float(a) / 10.0))
    pb = float(wb) * (10.0 ** (float(b) / 10.0))
    tot = float(wa) + float(wb)
    if tot <= 0 or (pa + pb) <= 0:
        return a
    return 10.0 * math.log10((pa + pb) / tot)


def merge_segment_meta(a: dict | None, b: dict | None) -> dict | None:
    """Merge chunk metadata for consecutive fragments held by the worker."""
    if not a:
        return dict(b) if b else None
    if not b:
        return dict(a)
    da = float(a.get("dur_s") or 0.0)
    db = float(b.get("dur_s") or 0.0)
    out = {}
    for key in set(a) | set(b):
        if key in ("start_sample", "end_sample", "dur_s", "guided"):
            continue
        va, vb = a.get(key), b.get(key)
        if key == "guide_frames":
            out[key] = int(va or 0) + int(vb or 0)
        elif key.endswith("_mean") or key.endswith("_frac"):
            out[key] = _wmean(va, vb, da, db)
        elif key.endswith("_dbfs") or key.endswith("_db"):
            out[key] = _wdb(va, vb, da, db)
        elif va is None:
            out[key] = vb
        elif vb is None:
            out[key] = va
        else:
            out[key] = vb
    starts = [x for x in (a.get("start_sample"), b.get("start_sample")) if x is not None]
    ends = [x for x in (a.get("end_sample"), b.get("end_sample")) if x is not None]
    out["start_sample"] = min(starts) if starts else None
    out["end_sample"] = max(ends) if ends else None
    out["dur_s"] = round(da + db, 4)
    out["guided"] = bool(a.get("guided") or b.get("guided"))
    return out
