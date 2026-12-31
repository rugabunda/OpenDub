"""Stage 2 continuous sample-aligned HarmoChrono Stem Bus.

One source clock (48 kHz stereo sample index) feeds three aligned rings: original,
vocals, and accompaniment.  Capture writes the original ring immediately; a dedicated stem
worker continuously runs the 10 ms HarmoChrono splitter (never reset on scene transitions)
and writes stems at the calibrated lag-adjusted source index.  A mixer thread only reads
precomputed ring samples at one play cursor -- no ONNX/separator calls on the output thread.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

HOP = 480                  # 10 ms at 48 kHz
SAMPLE_RATE = 48000
CHANNELS = 2
DEFAULT_CAPACITY_FRAMES = SAMPLE_RATE * 3   # 3 s of stereo per ring
DEFAULT_MAX_LAG_FRAMES = SAMPLE_RATE // 5   # 200 ms search window for lag calibration


def _stereo(x, expected_frames: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = np.repeat(a[:, None], 2, axis=1)
    elif a.ndim == 2 and a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    elif a.ndim == 2 and a.shape[1] > 2:
        a = a[:, :2]
    elif a.ndim != 2:
        a = np.zeros((0, 2), dtype=np.float32)
    if a.shape[1] != 2:
        a = np.zeros((a.shape[0], 2), dtype=np.float32)
    if expected_frames is not None and len(a) != expected_frames:
        out = np.zeros((expected_frames, 2), dtype=np.float32)
        n = min(expected_frames, len(a))
        out[:n] = a[:n]
        a = out
    return np.ascontiguousarray(a, dtype=np.float32)


class StereoRing:
    """Fixed-capacity stereo ring indexed by absolute source sample; stale slots are invalid."""

    def __init__(self, capacity_frames: int = DEFAULT_CAPACITY_FRAMES):
        self.cap = max(16, int(capacity_frames))
        self._data = np.zeros((self.cap, 2), dtype=np.float32)
        self._ids = np.full(self.cap, -1, dtype=np.int64)
        self._newest_end = 0
        self._lock = threading.Lock()

    def clear(self):
        with self._lock:
            self._ids.fill(-1)
            self._newest_end = 0

    def write(self, start_frame: int, samples):
        x = _stereo(samples)
        n = len(x)
        if n <= 0:
            return
        start = int(start_frame)
        if n > self.cap:
            drop = n - self.cap
            x = x[drop:]
            start += drop
            n = self.cap
        if start < 0:
            cut = -start
            if cut >= n:
                return
            x = x[cut:]
            start = 0
            n = len(x)
        idxs = np.arange(start, start + n, dtype=np.int64)
        slots = idxs % self.cap
        with self._lock:
            self._data[slots] = x
            self._ids[slots] = idxs
            if start + n > self._newest_end:
                self._newest_end = start + n

    def read(self, start_frame: int, n_frames: int):
        """Return (data [n,2] copy, valid bool [n]); invalid frames are marked True/False."""
        n = int(n_frames)
        if n <= 0:
            return (np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=bool))
        if n > self.cap:
            raise ValueError("read length exceeds ring capacity")
        start = int(start_frame)
        idxs = np.arange(start, start + n, dtype=np.int64)
        slots = idxs % self.cap
        with self._lock:
            data = self._data[slots].copy()
            stored = self._ids[slots].copy()
        return data, (stored == idxs)

    @property
    def newest_end(self) -> int:
        with self._lock:
            return int(self._newest_end)


def estimate_delay_samples(original, stems, max_lag_frames: int = DEFAULT_MAX_LAG_FRAMES):
    """Estimate lag D such that stems[n + D] ~= original[n] via FFT cross-correlation.

    Returns dict {lag_samples, lag_ms, score}; positive lag means the stem stream is delayed.
    """
    x = np.asarray(original, dtype=np.float32)
    y = np.asarray(stems, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if y.ndim == 2:
        y = y.mean(axis=1)
    x = x.reshape(-1)
    y = y.reshape(-1)
    n = min(len(x), len(y))
    max_lag = max(1, int(max_lag_frames))
    if n < 64:
        return {"lag_samples": 0, "lag_ms": 0.0, "score": 0.0}
    x = x[:n].astype(np.float64)
    y = y[:n].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    ex = float(np.sum(x * x))
    ey = float(np.sum(y * y))
    if ex <= 1e-12 or ey <= 1e-12:
        return {"lag_samples": 0, "lag_ms": 0.0, "score": 0.0}
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    X = np.fft.rfft(x, nfft)
    Y = np.fft.rfft(y, nfft)
    c = np.fft.irfft(Y * np.conj(X), nfft)
    max_lag = min(max_lag, n - 1)
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    vals = c[lags % nfft]
    k = int(np.argmax(np.abs(vals)))
    lag = int(lags[k])
    score = float(abs(vals[k]) / np.sqrt(ex * ey))
    return {"lag_samples": lag, "lag_ms": round(lag * 1000.0 / SAMPLE_RATE, 3),
            "score": round(score, 4)}


def calibrate_delay(original, vocals, accompaniment, max_lag_frames: int = DEFAULT_MAX_LAG_FRAMES):
    """Measure separator delay on the sum of the returned vocals + accompaniment stems."""
    v = np.asarray(vocals, dtype=np.float32)
    a = np.asarray(accompaniment, dtype=np.float32)
    n = min(len(v), len(a))
    return estimate_delay_samples(original, v[:n] + a[:n], max_lag_frames=max_lag_frames)


class StemBus:
    """Continuous capture -> separator worker -> aligned rings.

    `feed_capture(start_frame, block)` writes the original ring immediately and queues the
    block to the stem worker.  Start `threaded=True` via `start()` for live use, or call
    `pump()` manually in offline tests.  The separator is reset only on startup or a capture
    discontinuity -- never on mixer/scene gain changes.
    """

    def __init__(self, separator=None, delay_frames: int = 0,
                 capacity_frames: int = DEFAULT_CAPACITY_FRAMES, threaded: bool = False,
                 max_queue_blocks: int = 64, log=None):
        self.separator = separator
        self.delay_frames = int(delay_frames)
        cap = max(HOP * 4, int(capacity_frames))
        self.original = StereoRing(cap)
        self.vocals = StereoRing(cap)
        self.accompaniment = StereoRing(cap)
        self.cap = cap
        self.threaded = bool(threaded)
        self.log = log
        self._queue: queue.Queue = queue.Queue(maxsize=max(4, int(max_queue_blocks)))
        self._stop_ev = threading.Event()
        self._thread = None
        self._buf = np.zeros((0, 2), dtype=np.float32)
        self._buf_start = 0
        self._sep_lock = threading.Lock()
        self._separator_resets = 0
        self._discontinuities = 0
        self._dropped_blocks = 0
        self._hops = 0
        self._hop_times_ms = deque(maxlen=8192)
        if separator is not None:
            self._reset_separator()

    def _reset_separator(self):
        self._separator_resets += 1
        try:
            if self.separator is not None and hasattr(self.separator, "reset"):
                self.separator.reset()
        except Exception:
            pass

    @property
    def stats(self) -> dict:
        with self._sep_lock:
            times = list(self._hop_times_ms)
        out = {
            "hops": int(self._hops),
            "dropped_blocks": int(self._dropped_blocks),
            "discontinuities": int(self._discontinuities),
            "separator_resets": int(self._separator_resets),
            "original_newest_end": self.original.newest_end,
            "vocals_newest_end": self.vocals.newest_end,
            "accompaniment_newest_end": self.accompaniment.newest_end,
        }
        if times:
            arr = np.asarray(times, dtype=np.float64)
            out.update({
                "hop_ms_p50": round(float(np.percentile(arr, 50)), 3),
                "hop_ms_p95": round(float(np.percentile(arr, 95)), 3),
                "hop_ms_p99": round(float(np.percentile(arr, 99)), 3),
                "hop_ms_max": round(float(arr.max()), 3),
            })
        return out

    def feed_capture(self, start_frame: int, block):
        """Capture-thread entry: write original immediately, enqueue stems for the worker."""
        x = _stereo(block)
        if len(x) == 0:
            return
        start = int(start_frame)
        self.original.write(start, x)
        if self.separator is None:
            return
        item = (start, x.copy())
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            dropped = 0
            try:
                self._queue.get_nowait()
                dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                dropped += 1
            with self._sep_lock:
                self._dropped_blocks += dropped

    def _process_item(self, start: int, block: np.ndarray):
        if len(self._buf) == 0:
            self._buf_start = int(start)
            self._buf = block
        else:
            expected = self._buf_start + len(self._buf)
            if expected != int(start):
                # Capture discontinuity: reset separator state only here, not on scene changes.
                self._reset_separator()
                self._discontinuities += 1
                self._buf_start = int(start)
                self._buf = block
            else:
                self._buf = np.concatenate([self._buf, block], axis=0)
        while len(self._buf) >= HOP:
            hop = self._buf[:HOP]
            hop_start = self._buf_start
            t0 = time.perf_counter()
            try:
                voc, acc = self.separator.step_10ms(hop)
            except Exception:
                self._reset_separator()
                self._buf = self._buf[HOP:]
                self._buf_start += HOP
                continue
            dt_ms = (time.perf_counter() - t0) * 1000.0
            v = _stereo(voc, expected_frames=HOP)
            a = _stereo(acc, expected_frames=HOP)
            out_start = hop_start - self.delay_frames
            self.vocals.write(out_start, v)
            self.accompaniment.write(out_start, a)
            with self._sep_lock:
                self._hops += 1
                self._hop_times_ms.append(dt_ms)
            self._buf = self._buf[HOP:]
            self._buf_start += HOP

    def pump(self) -> int:
        """Process queued stem blocks synchronously; return number of blocks processed."""
        count = 0
        while True:
            try:
                start, block = self._queue.get_nowait()
            except queue.Empty:
                break
            self._process_item(start, block)
            count += 1
        return count

    def _worker_loop(self):
        while not self._stop_ev.is_set():
            try:
                start, block = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self._process_item(start, block)

    def start(self):
        if not self.threaded or self.separator is None:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True,
                                        name="opendub-stem-worker")
        self._thread.start()

    def stop(self, timeout: float = 2.0):
        self._stop_ev.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=timeout)
        self._thread = None

    def ready_end(self, streams=("accompaniment",)) -> int:
        rings = {"original": self.original, "vocals": self.vocals,
                 "accompaniment": self.accompaniment}
        vals = [rings[s].newest_end for s in streams if s in rings]
        return min(vals) if vals else 0


class StemMixer:
    """Mixer-side ring reader: one cursor, aligned streams, fade + underrun accounting.

    No separator/ONNX calls here.  On a missing/stale ring block it never replays old audio:
    it writes a short fade from the previous output boundary to silence, counts an underrun,
    and advances/jumps the cursor to a timestamp-safe position.
    """

    def __init__(self, bus: StemBus, start_frame: int = 0):
        self.bus = bus
        self.cursor = int(start_frame)
        self.underruns = 0
        self.underrun_frames = 0
        self.blocks = 0
        self._last = np.zeros(2, dtype=np.float32)
        self._lock = threading.Lock()

    def reset(self, start_frame: int | None = None):
        with self._lock:
            if start_frame is not None:
                self.cursor = int(start_frame)
            self._last = np.zeros(2, dtype=np.float32)
            self.blocks = 0
            self.underruns = 0
            self.underrun_frames = 0

    def render(self, n_frames: int, original_gain: float = 0.0,
               accompaniment_gain: float = 0.0, vocal_gain: float = 0.0) -> np.ndarray:
        n = int(n_frames)
        if n <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        with self._lock:
            gains = [
                ("original", float(original_gain), self.bus.original),
                ("accompaniment", float(accompaniment_gain), self.bus.accompaniment),
                ("vocals", float(vocal_gain), self.bus.vocals),
            ]
            needed = [(g, r) for (_name, g, r) in gains if abs(g) > 1e-9]
            if not needed:
                out = np.zeros((n, 2), dtype=np.float32)
                self.cursor += n
                self._last = np.zeros(2, dtype=np.float32)
                self.blocks += 1
                return out
            reads = []
            complete = True
            newest = min(r.newest_end for _g, r in needed)
            for gain, ring in needed:
                data, valid = ring.read(self.cursor, n)
                if not bool(valid.all()):
                    complete = False
                    break
                reads.append((gain, data))
            if not complete:
                self.underruns += 1
                self.underrun_frames += n
                g = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
                out = (self._last[None, :] * g).astype(np.float32)
                self._last = out[-1].copy()
                # Never emit stale samples: move past the missing range; if the ring has newer
                # data, land at its newest timestamp-safe block.
                self.cursor = max(self.cursor + n, newest - n)
                return out
            out = np.zeros((n, 2), dtype=np.float32)
            for gain, data in reads:
                out += data * np.float32(gain)
            self._last = out[-1].copy()
            self.cursor += n
            self.blocks += 1
            return out
