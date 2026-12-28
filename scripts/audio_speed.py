"""Pitch-preserving playback speed (WSOLA time-stretch) for mono float audio."""
from __future__ import annotations

import math

import numpy as np

DEFAULT_SPEED = 1.0
SPEED_MIN = 1.0
SPEED_MAX = 2.0
SPEED_STEP = 0.025


def clamp_playback_speed(value, default: float = DEFAULT_SPEED) -> float:
    """Clamp to 1.0-2.0 and quantize to 0.025 steps (returns rounded 3-decimal float)."""
    try:
        v = float(value)
    except Exception:
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    v = max(SPEED_MIN, min(SPEED_MAX, v))
    return round(round(v / SPEED_STEP) * SPEED_STEP, 3)


def pitch_preserve_speed(x, speed, sr: int = 48000) -> np.ndarray:
    """Change tempo by `speed` (>1 = faster) without changing pitch/timbre (WSOLA).

    Mono float waveform in/out at the same sample rate. Speed 1.0 returns the input unchanged.
    Works overlap-add with Hann-style half frames and waveform-similarity search around each
    analysis hop, so pitch and tone are preserved while duration scales by 1/speed.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return arr.copy()
    sp = clamp_playback_speed(speed)
    if abs(sp - 1.0) < 1e-9:
        return arr.copy()
    n = int(arr.size)
    out_len = max(1, int(round(n / sp)))
    if n < 128:
        return np.resize(arr, out_len).astype(np.float32)

    frame = max(64, int(round(0.040 * sr)))
    if frame % 2:
        frame += 1
    if frame > n // 2:
        frame = max(32, (n // 4) & ~1)
    hop = frame // 2
    tol = max(8, int(round(0.008 * sr)))
    step = max(1, int(round(0.00008 * sr)))
    max_start = max(0, n - frame)
    rise = (0.5 - 0.5 * np.cos(np.pi * (np.arange(hop, dtype=np.float32) + 0.5) / hop))
    fall = 1.0 - rise
    win_first = np.concatenate([np.ones(hop, dtype=np.float32), fall])
    win_rest = np.concatenate([rise, fall])

    out = np.zeros(out_len + frame, dtype=np.float32)
    # Frame 0: preserve the start without a fade-in.
    seg0 = arr[:frame]
    out[:frame] += seg0 * win_first[:len(seg0)]
    prev_pos = 0
    m = 1
    need_frames = max(1, int(math.ceil(out_len / float(hop))))
    while m * hop < out_len and m < need_frames + 2:
        target = int(round(m * hop * sp))
        target = max(0, min(max_start, target))
        lo = max(0, target - tol)
        hi = min(max_start, target + tol)
        if hi < lo:
            lo = hi = target
        prev_end = prev_pos + frame
        if prev_end > n:
            break
        template = arr[prev_pos + hop:prev_pos + frame]
        if template.size < hop:
            break
        # Candidate overlap chunks at starts lo..hi (subsample search in small steps).
        region = arr[lo:hi + hop]
        if region.size < hop:
            break
        starts = np.arange(lo, hi + 1, step, dtype=np.int32)
        if starts.size == 0 or starts[-1] != hi:
            starts = np.append(starts, hi)
        # Vectorized candidate matrix: rows = candidate start offsets, cols = hop samples.
        base = np.lib.stride_tricks.as_strided(
            region, shape=(starts.size, hop),
            strides=(step * region.strides[0], region.strides[0]), writeable=False)
        # Last appended `hi` candidate may not align to `step`; compute it separately if needed.
        aligned_count = int((hi - lo) // step) + 1
        cand_segs = base[:aligned_count]
        corr = cand_segs @ template
        energy = np.einsum("ij,ij->i", cand_segs, cand_segs, dtype=np.float64)
        best_idx = int(np.argmax(2.0 * corr - energy))
        best_pos = int(starts[best_idx])
        if starts[-1] == hi and aligned_count != starts.size:
            last_seg = arr[hi:hi + hop]
            last_score = float(2.0 * np.dot(last_seg, template) - np.dot(last_seg, last_seg))
            if last_score > float(2.0 * corr[best_idx] - energy[best_idx]):
                best_pos = hi
        out_pos = m * hop
        seg = arr[best_pos:best_pos + frame]
        out[out_pos:out_pos + len(seg)] += seg * win_rest[:len(seg)]
        prev_pos = best_pos
        m += 1

    out = out[:out_len]
    # Short click-safe fade-out at the very end; start is untouched.
    fade = min(hop, max(1, int(round(0.004 * sr))), out_len)
    if fade > 1:
        out[-fade:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(1, fade + 1, dtype=np.float32) / fade))
    return out.astype(np.float32, copy=False)
