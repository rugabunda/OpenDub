"""Live voice cloning helpers: speech trimming, reference assembly, WAV encoding, and LiveVoiceBook."""
from __future__ import annotations

import base64
import io
import wave

import numpy as np

LIVE_VOICE_MAX_S = 8.0        # freeze the live reference once this much speech is gathered
LIVE_VOICE_HARD_MAX_S = 10.0  # never grow a reference beyond this (whole utterances only)
LIVE_VOICE_MIN_S = 0.6        # shorter -> reuse the previous live reference (or configured fallback)
LIVE_VOICE_GAP_MS = 60        # silence inserted between joined reference pieces
LIVE_VOICE_FADE_MS = 8        # edge fade to avoid clicks at piece boundaries


def split_active_speech(audio, sr=16000, frame_ms=20, floor=0.0003, rel=0.22,
                        pad_ms=60, merge_gap_ms=120):
    """Split mono float audio into speech-active regions (drops leading/trailing VAD and chunker
    silence and long pauses; short pauses are merged). Silent input returns [].

    The threshold is relative to the chunk's own level (floor only rejects near-silence), so
    quiet streams (-52..-58 dBFS) still produce a usable live voice reference instead of
    falling back to the previous/default voice.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return []
    n = max(1, int(round(sr * frame_ms / 1000.0)))
    k = x.size // n
    if k == 0:
        return [x] if float(np.sqrt(np.mean(x * x))) > floor else []
    frames = x[: k * n].reshape(k, n)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    level = float(np.percentile(rms, 90)) if k >= 4 else float(rms.max())
    if level <= floor:
        return []
    thr = max(float(floor), level * float(rel))
    active = np.flatnonzero(rms > thr)
    if active.size == 0:
        return []
    pad = max(0, int(round(pad_ms / float(frame_ms))))
    gap = max(0, int(round(merge_gap_ms / float(frame_ms))))
    groups = []
    s = max(0, int(active[0]) - pad)
    e = min(k, int(active[0]) + 1 + pad)
    for i in active[1:]:
        ii = int(i)
        ns = max(0, ii - pad)
        ne = min(k, ii + 1 + pad)
        if ns <= e + gap:
            e = max(e, ne)
        else:
            groups.append((s, e))
            s, e = ns, ne
    groups.append((s, e))
    return [x[a * n: min(x.size, b * n)].astype(np.float32, copy=True) for a, b in groups]


def normalize_voice_ref(audio, target_rms=0.10, peak=0.89):
    """Level-normalize a float mono reference clip (comparable to the bundled normalized clips)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-5:
        return x
    gain = min(target_rms / rms, peak / max(float(np.max(np.abs(x))), 1e-9))
    return (x * gain).astype(np.float32)


def _fade_piece(piece, sr=16000, fade_ms=LIVE_VOICE_FADE_MS):
    x = np.asarray(piece, dtype=np.float32).reshape(-1).copy()
    f = min(int(sr * fade_ms / 1000.0), x.size // 2)
    if f > 0:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        x[:f] *= ramp
        x[-f:] *= ramp[::-1]
    return x


def join_voice_pieces(pieces, sr=16000, gap_ms=LIVE_VOICE_GAP_MS):
    """Join reference pieces with edge fades and short silence gaps (no hard waveform cuts)."""
    gap = np.zeros(max(0, int(round(sr * gap_ms / 1000.0))), dtype=np.float32)
    parts = []
    for p in pieces:
        pp = _fade_piece(p, sr)
        if pp.size == 0:
            continue
        if parts and gap.size:
            parts.append(gap)
        parts.append(pp)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def wav16_b64(audio, sr=16000):
    """Encode float mono audio as 16-bit PCM WAV bytes, base64 ASCII (Qwen3-TTS speaker_ref_b64)."""
    x = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes((x * 32767.0).astype("<i2").tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


class LiveVoiceBook:
    """Per-session 'Realtime clone (1 live speaker)' / per-chunk voice references.

    `key` is caller-chosen (e.g. ('spk', sid) with diarization, ('one', 0) without) so profiles from
    different voice modes never collide. Each profile keeps whole speech-active pieces (silence
    trimmed via split_active_speech) up to max_s, never exceeding hard_max_s; once max_s is reached
    it freezes (pieces are not cut mid-word). Pieces are joined with fades + short silence gaps and
    level-normalized into the WAV/base64 reference for Qwen3-TTS. Callers reuse the previous live
    reference (or their configured fallback) when add() returns None."""

    def __init__(self, max_s=LIVE_VOICE_MAX_S, min_s=LIVE_VOICE_MIN_S,
                 hard_max_s=LIVE_VOICE_HARD_MAX_S, sr=16000, on_lock=None):
        self.max_n = int(max_s * sr)
        self.min_n = int(min_s * sr)
        self.hard_n = int(max(hard_max_s, max_s) * sr)
        self.sr = int(sr)
        self.on_lock = on_lock
        self.profiles = {}          # key -> {"pieces": [np.ndarray], "n": int, "b64": str|None}

    def _encode(self, prof):
        joined = join_voice_pieces(prof["pieces"], self.sr)
        return wav16_b64(normalize_voice_ref(joined), self.sr)

    def _lock(self, key, prof):
        prof["b64"] = self._encode(prof)
        if self.on_lock is not None:
            try:
                self.on_lock(key, prof["n"] / float(self.sr))
            except Exception:
                pass

    def add(self, key, audio):
        """Add speech for `key`; returns base64 WAV once >= min_s speech is available, else None."""
        prof = self.profiles.get(key)
        if prof is None:
            prof = {"pieces": [], "n": 0, "b64": None}
            self.profiles[key] = prof
        if prof["b64"] is not None:
            return prof["b64"]
        for piece in split_active_speech(audio, self.sr):
            if prof["n"] + piece.size <= self.hard_n:
                prof["pieces"].append(piece)
                prof["n"] += piece.size
            elif prof["n"] == 0:
                prof["pieces"].append(piece[: self.hard_n])
                prof["n"] += prof["pieces"][-1].size
            elif prof["n"] >= self.min_n:
                self._lock(key, prof)       # next whole piece would exceed the hard cap: freeze now
                return prof["b64"]
            else:
                continue                    # too little speech and an oversized piece: wait for next chunk
            if prof["n"] >= self.max_n:
                self._lock(key, prof)
                return prof["b64"]
        if prof["n"] >= self.min_n:
            return self._encode(prof)
        return None

    def seconds(self, key):
        prof = self.profiles.get(key)
        return 0.0 if prof is None else prof["n"] / float(self.sr)

    def one_shot(self, audio):
        """Build a throwaway live reference from this chunk's speech-active audio.
        Returns (b64_wav, seconds) or (None, seconds) when the chunk has too little speech."""
        pieces = []
        n = 0
        for piece in split_active_speech(audio, self.sr):
            if n + piece.size <= self.hard_n:
                pieces.append(piece)
                n += piece.size
            elif n == 0:
                pieces.append(piece[: self.hard_n])
                n += pieces[-1].size
        if n < self.min_n or not pieces:
            return None, n / float(self.sr)
        joined = join_voice_pieces(pieces, self.sr)
        return wav16_b64(normalize_voice_ref(joined), self.sr), n / float(self.sr)
