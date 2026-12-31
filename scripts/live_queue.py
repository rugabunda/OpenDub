"""Live catch-up policy for synthesized TTS cues (``audio_q``).

Pure Python queue helper (no PortAudio / model imports), unit-testable:
  - returns the next cue immediately when nothing is waiting behind it;
  - when ``enabled``, drops expired cues (age > ``max_age_s`` since enqueue) and, if several
    fresh cues are waiting at once, plays only the newest one so live dubbing catches up
    instead of speaking 30–60 s of old lines after skips or long utterances;
  - never consumes or drops the ``None`` shutdown sentinel (it is left in the queue).
"""
from __future__ import annotations

import queue


def _cue_age(item, now: float) -> float:
    meta = item[2] if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], dict) else {}
    try:
        enq = float(meta.get("enqueued_mono", now))
    except Exception:
        enq = float(now)
    if enq <= 0.0:
        return 0.0
    return max(0.0, float(now) - enq)


def take_live_cue(q, *, max_age_s: float = 20.0, enabled: bool = True, timeout: float = 0.04,
                  now: float | None = None):
    """Pop the next item to play from ``q``.

    Returns ``(found, item, dropped_count, max_dropped_age_s)``:
      - ``found=False``: timeout, or every candidate was expired/dropped; caller should loop
        (recorder ticks continue in the player loop);
      - ``found=True, item=None``: shutdown sentinel consumed; caller breaks its loop.
    """
    import time
    t_now = float(time.monotonic() if now is None else now)
    try:
        first = q.get(timeout=float(timeout))
    except queue.Empty:
        return False, None, 0, 0.0
    if first is None or not enabled:
        return True, first, 0, 0.0

    rest = []
    sentinels = 0
    while True:
        try:
            x = q.get_nowait()
        except queue.Empty:
            break
        if x is None:
            sentinels += 1
        else:
            rest.append(x)

    candidates = [first] + rest
    fresh = []
    dropped_ages = []
    max_age = max(0.0, float(max_age_s))
    for c in candidates:
        age = _cue_age(c, t_now)
        if max_age > 0.0 and age > max_age:
            dropped_ages.append(age)
        else:
            fresh.append(c)

    chosen = None
    if fresh:
        # FIFO order: last fresh item is the newest cue. Keep only that one.
        chosen = fresh[-1]
        for old in fresh[:-1]:
            dropped_ages.append(_cue_age(old, t_now))

    # Preserve any shutdown sentinels drained while inspecting the queue.
    for _ in range(sentinels):
        q.put(None)

    if chosen is None:
        return False, None, len(dropped_ages), (max(dropped_ages) if dropped_ages else 0.0)
    return True, chosen, len(dropped_ages), (max(dropped_ages) if dropped_ages else 0.0)
