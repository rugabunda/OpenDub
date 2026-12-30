"""Small loudness helpers for matching generated TTS speech to the captured source speech."""
from __future__ import annotations

import numpy as np


def active_rms(x, sr: int, frame_ms: float = 20.0, floor_ratio: float = 0.25) -> float:
    """RMS of active (non-silent) frames, approximating speech/dialogue level.

    Uses 20 ms frames above `floor_ratio * loudest_frame`; falls back to whole-signal RMS.
    """
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    frame = max(1, int(round(float(sr) * float(frame_ms) / 1000.0)))
    n = (len(a) // frame) * frame
    if n <= 0:
        return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    frames = a[:n].reshape(-1, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 1e-8:
        return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    active = rms[rms >= max(peak * float(floor_ratio), 1e-9)]
    if active.size == 0:
        active = rms
    return float(np.sqrt(np.mean(active * active)))


def tts_level_gain(tts, source_16k, sr_tts: int, sr_source: int = 16000,
                   min_gain: float = 0.005, max_gain: float = 4.0):
    """Return (linear_gain, source_active_rms, tts_active_rms).

    Matches generated TTS active RMS to the captured source chunk's active RMS so the dub
    tracks quiet/loud streams instead of sitting ~20-30 dB above a quiet default stream.
    """
    src = active_rms(source_16k, sr_source)
    tr = active_rms(tts, sr_tts)
    if not np.isfinite(src) or not np.isfinite(tr) or tr <= 1e-7 or src <= 1e-7:
        return 1.0, float(src), float(tr)
    gain = float(np.clip(src / tr, float(min_gain), float(max_gain)))
    return gain, float(src), float(tr)
