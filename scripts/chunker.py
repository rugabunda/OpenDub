"""Voice-activity chunking, boundary overlap settings, and adaptive Ramp up limits."""
from __future__ import annotations

import numpy as np

CHUNK_OVERLAP_S = 0.3   # default overlap: prepend this much of a max-cut chunk to the next chunk
CHUNK_OVERLAP_MIN = 0.1
CHUNK_OVERLAP_MAX = 0.85
CHUNK_RAMP_IDLE_RESET_S = 5.0   # no-speech gap before speech resume restarts the chunk-size ramp


def _as_float(v, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def chunk_overlap_seconds(cfg) -> float:
    """Boundary overlap in seconds, clamped to 0.1-0.85 (default 0.3)."""
    v = _as_float((cfg or {}).get("chunk_overlap"), CHUNK_OVERLAP_S)
    return max(CHUNK_OVERLAP_MIN, min(CHUNK_OVERLAP_MAX, v))


def effective_overlap_seconds(cfg) -> float:
    """Overlap actually applied by the worker: 0 when the Overlap checkbox is off."""
    if not bool((cfg or {}).get("use_overlap", True)):
        return 0.0
    return chunk_overlap_seconds(cfg)


class OverlapState:
    """Atomic boundary-overlap pair: tail audio + transcript of the chunk that produced it.

    `take()` consumes and clears; `commit(audio, text)` stores the tail only for accepted speech.
    Skipped/rejected chunks therefore never leak unanchored tail audio into the next chunk.
    """

    def __init__(self, max_samples):
        self.max_samples = max(0, int(max_samples))
        self._tail = None
        self._text = ""

    @property
    def active(self):
        return self._tail is not None and bool(self._text)

    def clear(self):
        self._tail = None
        self._text = ""

    def take(self):
        tail, text = self._tail, self._text
        self.clear()
        if tail is None or not text or self.max_samples <= 0:
            return None, ""
        return tail, text

    def commit(self, audio, text):
        t = (text or "").strip()
        if self.max_samples <= 0 or not t or audio is None or len(audio) == 0:
            self.clear()
            return
        self._tail = np.array(audio[-self.max_samples:], dtype=np.float32, copy=True)
        self._text = t

    def resize(self, max_samples):
        """Change overlap length live; drops the pending tail so old/new lengths never mix."""
        new = max(0, int(max_samples))
        if new != self.max_samples:
            self.max_samples = new
            self.clear()


def chunk_ramp_limits(maxseg, silence=2.0, overlap=CHUNK_OVERLAP_S):
    """Fresh-start max-cut limits adapted to Max chunk + Silence gap (then the configured max).
    Starts near 30% of Max chunk (respecting silence + merge thresholds), grows x1.5 per short
    chunk, with at most 3 ramp steps. Max chunk 12 s and 15 s get one extra ~80% step for a
    smoother approach to full length. E.g. 9 s / 2 s -> (2.7, 4.1, 6.1) then 9 s;
    12 s / 2 s -> (3.6, 5.4, 8.1, 9.6) then 12 s; 15 s / 2 s -> (4.0, 6.0, 9.0, 12.0) then 15 s."""
    try:
        m = float(maxseg)
        sil = float(silence)
    except Exception:
        m, sil = 9.0, 2.0
    if m <= 3.2:
        return ()
    gate = min(max(sil + 0.5, 2.5), m * 0.5)
    first = min(max(2.5, min(m * 0.30, 4.0), gate), max(2.5, m * 0.6))
    if first >= m - 0.5:
        return ()
    limits, v = [], first
    while v < m * 0.88 and len(limits) < 3:
        r = int(v * 10.0 + 0.5) / 10.0
        if not limits or r - limits[-1] >= 0.4:
            limits.append(r)
        v *= 1.5
    limits = [x for x in limits if x < m - 0.2]
    if m >= 12.0 and len(limits) < 4:
        extra = round(m * 0.80, 1)
        if (not limits or extra - limits[-1] >= 0.5) and extra < m - 0.2:
            limits.append(extra)
    return tuple(limits)


class _VadChunker:
    """20 ms-block voice-activity chunker with an adaptive threshold.

    The effective threshold is max(floor, 0.22 * recent speech level); the level envelope
    attacks fast (0.25) and decays slowly (0.995/block), so quiet/gentle voices still
    register while loud sources don't trigger on their background."""

    def __init__(self, threshold, silence, maxseg, minseg, on_rms, emit, log=None, ramp=(),
                 ramp_reset_ev=None, idle_ramp_reset_s=CHUNK_RAMP_IDLE_RESET_S):
        self.threshold = float(threshold)
        self.silence = float(silence)
        self.maxseg = float(maxseg)
        self.minseg = float(minseg)
        self.on_rms = on_rms
        self.emit = emit
        self.log = log
        self.ramp = tuple(float(v) for v in ramp if 0.0 < float(v) < self.maxseg)
        self.ramp_limits = (self.ramp + (self.maxseg,)) if self.ramp else ()
        self.ramp_reset_ev = ramp_reset_ev
        self.idle_ramp_reset_s = max(0.0, float(idle_ramp_reset_s))
        self.reset()

    def reset(self):
        self.speech = []
        self.pre = []
        self.silent_blocks = 0
        self.run = 0
        self.in_speech = False
        self.lvl = 0.0
        self.ramp_idx = 0
        self.ramp_restart_pending = False
        self.quiet_s = 0.0
        self.run_quiet_s = 0.0

    def update_config(self, maxseg=None, ramp=None, silence=None, threshold=None,
                      idle_ramp_reset_s=None):
        """Apply new Max chunk / ramp / Silence gap / VAD floor / idle reset live on the next block."""
        if maxseg is not None:
            self.maxseg = max(0.5, float(maxseg))
        if silence is not None:
            self.silence = max(0.02, float(silence))
        if threshold is not None:
            self.threshold = max(0.0005, float(threshold))
        if idle_ramp_reset_s is not None:
            self.idle_ramp_reset_s = max(0.0, float(idle_ramp_reset_s))
        if ramp is not None:
            self.ramp = tuple(float(v) for v in ramp if 0.0 < float(v) < self.maxseg)
            self.ramp_limits = (self.ramp + (self.maxseg,)) if self.ramp else ()
            if self.ramp_limits:
                self.ramp_idx = min(self.ramp_idx, len(self.ramp_limits) - 1)
            else:
                self.ramp_idx = 0

    def push(self, x16):
        ev = getattr(self, "ramp_reset_ev", None)
        if ev is not None and ev.is_set():
            ev.clear()
            if self.in_speech:
                self.ramp_restart_pending = True
            else:
                self.ramp_idx = 0
        rms = float(np.sqrt(np.mean(x16 ** 2)))
        lvl = self.lvl
        lvl = rms if lvl <= 0.0 else (lvl + (rms - lvl) * 0.25 if rms > lvl else lvl * 0.995)
        self.lvl = lvl
        thr = max(self.threshold, lvl * 0.22)
        block_s = len(x16) / 16000.0
        if rms > thr:
            if self.run == 0:
                self.run_quiet_s = self.quiet_s
            self.quiet_s = 0.0
        else:
            self.quiet_s += block_s
        if self.on_rms:
            self.on_rms(min(1.0, rms / 0.25))
        if not self.in_speech:
            self.pre.append(x16)
            if len(self.pre) > 10:
                self.pre.pop(0)
            if rms > thr:
                self.run += 1
                if self.run >= 3:
                    self.in_speech = True
                    self.speech = list(self.pre)
                    self.silent_blocks = 0
                    quiet_before = self.run_quiet_s
                    self.run_quiet_s = 0.0
                    if (self.ramp_limits and self.ramp_idx > 0
                            and quiet_before >= self.idle_ramp_reset_s > 0.0):
                        self.ramp_idx = 0
                        if self.log:
                            self.log(f"chunk ramp reset after {quiet_before:.1f}s without speech")
            else:
                self.run = 0
        else:
            self.speech.append(x16)
            self.silent_blocks = self.silent_blocks + 1 if rms < thr else 0
            dur = sum(len(s) for s in self.speech) / 16000.0
            limit = (self.ramp_limits[min(self.ramp_idx, len(self.ramp_limits) - 1)]
                     if self.ramp_limits else self.maxseg)
            cut_silence = self.silent_blocks * 0.02 >= self.silence
            cut_max = (not cut_silence) and dur >= limit
            if cut_silence or cut_max:
                seg = np.concatenate(self.speech).astype(np.float32)
                self.speech, self.in_speech, self.silent_blocks, self.run, self.pre = [], False, 0, 0, []
                if dur >= 0.12:      # emit short interjections too; the worker merges fragments < MERGE_MIN
                    note = ""
                    if self.ramp_limits and self.ramp_idx < len(self.ramp_limits) - 1:
                        note = f" (ramp {self.ramp_idx + 1}/{len(self.ramp_limits)})"
                    self.emit(seg, cut_max)
                    if self.log:
                        self.log(f"chunk {dur:.1f}s{note}")
                    if self.ramp_limits and self.ramp_idx < len(self.ramp_limits) - 1:
                        self.ramp_idx += 1
                    if self.ramp_restart_pending:
                        self.ramp_restart_pending = False
                        self.ramp_idx = 0
