"""Shared source-language routing / locked & unlocked Auto switching for live worker and replay.

Exact extraction of DubEngine._worker language logic:
- Fixed language (`lang != 'auto'`): `lang_arg = lang`, never switches.
- Locked Auto (`lang == 'auto'` and `lang_lock_cfg=True`): first pass language=None; `on_first_info`
  locks `lang_arg` when `prob >= 0.80` and `dur_s >= 1.5` (and supplies it to retry via callback).
- Unlocked Auto (`lang == 'auto'` and `lang_lock_cfg=False`): calls `wm.detect_language(audio=...)`
  per chunk; sets initial `lang_arg` on first detection; switches on strong (`p>=0.95, dur>=2.5`) or
  two agreeing chunks (`p>=0.90, dur>=2.0`).
"""
from __future__ import annotations


class LanguageState:
    def __init__(self, lang: str = "ar", verbose: bool = False):
        self.lang = str(lang or "ar").strip().lower()
        self.lang_arg = None if self.lang == "auto" else self.lang
        self.switch_candidate = None
        self._dur_chunk = 0.0
        self._lock_now = self.lang != "auto"
        self._candidate_logged = None
        self.verbose = bool(verbose)   # opt-in low/pending language-candidate logs

    def is_auto(self) -> bool:
        return self.lang == "auto"

    def prepare_chunk(self, wm, audio, dur_s: float, *, lang_lock_cfg: bool = True,
                      log=None, bypass: bool = False) -> tuple[str | None, bool]:
        """Return `(use_language, lock_now)` for the Whisper first pass on one chunk.

        `bypass=True` (same-language passthrough currently active) uses a faster two-chunk
        switch gate (>=0.80 confidence over >=2s, agreeing twice) so audio in a newly selected
        app/language is not left bypassed for many chunks. Normal operation keeps the frozen
        thresholds.
        """
        emit = log if callable(log) else (lambda _s: None)
        dur_s = float(dur_s or 0.0)
        lock_now = (self.lang != "auto") or bool(lang_lock_cfg)
        self._dur_chunk = dur_s
        self._lock_now = lock_now
        use_language = self.lang_arg
        if self.lang == "auto" and not lock_now:
            # Unlocked Auto: detect on every chunk (one extra Whisper encoder pass). Switch only on
            # strong evidence or two agreeing chunks, so short/noisy/music chunks do not flap.
            try:
                det, det_p, _ = wm.detect_language(audio=audio)
                det = str(det or "").strip().lower()
                det_p = float(det_p or 0.0)
            except Exception:
                det, det_p = "", 0.0
            if det:
                if self.lang_arg is None:
                    self.lang_arg = det
                    self._candidate_logged = None
                    emit(f"auto language detected: {det} (confidence {det_p:.2f}, unlocked - follows audio)")
                elif det != self.lang_arg:
                    strong_floor = 0.90 if bypass else 0.95
                    pair_floor = 0.80 if bypass else 0.90
                    strong = det_p >= strong_floor and dur_s >= 2.5
                    pair = det_p >= pair_floor and dur_s >= 2.0 and self.switch_candidate == det
                    if strong or pair:
                        old = self.lang_arg
                        self.lang_arg = det
                        self.switch_candidate = None
                        self._candidate_logged = None
                        emit(f"source language switched: {old} → {self.lang_arg} (confidence {det_p:.2f})")
                    elif det_p >= pair_floor and dur_s >= 2.0:
                        self.switch_candidate = det
                        if self.verbose and self._candidate_logged != ("pending", det):
                            self._candidate_logged = ("pending", det)
                            emit(f"auto language candidate: {det} (confidence {det_p:.2f}, {dur_s:.1f}s) - "
                                 f"keeping {self.lang_arg}; one more agreeing chunk may switch")
                        elif not self.verbose:
                            self._candidate_logged = None
                    else:
                        self.switch_candidate = None
                        if self.verbose and det_p >= 0.60 and self._candidate_logged != ("low", det):
                            self._candidate_logged = ("low", det)
                            emit(f"auto language candidate: {det} (confidence {det_p:.2f}, {dur_s:.1f}s) - "
                                 f"keeping {self.lang_arg}; switch needs "
                                 f">={strong_floor:.2f} over >=2.5s or two agreeing chunks "
                                 f">={pair_floor:.2f} over >=2.0s")
                        elif not self.verbose:
                            self._candidate_logged = None
                else:
                    self.switch_candidate = None
                    self._candidate_logged = None
            use_language = self.lang_arg
        return use_language, lock_now

    def on_first_info(self, info, dur_s: float | None = None, lock_now: bool | None = None,
                      log=None):
        """Update locked-Auto language from first-pass `info`; returns language for retry."""
        emit = log if callable(log) else (lambda _s: None)
        if self.lang != "auto" or info is None:
            return self.lang_arg
        if dur_s is None:
            dur_s = self._dur_chunk
        if lock_now is None:
            lock_now = self._lock_now
        det = getattr(info, "language", None)
        try:
            prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        except Exception:
            prob = 0.0
        if self.lang_arg is None:
            if det and prob >= 0.80 and dur_s >= 1.5:
                self.lang_arg = det
                if lock_now:
                    emit(f"auto language detected: {self.lang_arg} (confidence {prob:.2f}, locked for this session)")
                else:
                    emit(f"auto language detected: {self.lang_arg} (confidence {prob:.2f}, unlocked — follows audio)")
            elif det:
                emit(f"auto language uncertain: {det} ({prob:.2f}) — keeping Auto")
        return self.lang_arg

    def callback(self, log=None):
        """`on_first_info` callback for `transcribe_with_policy` (None when language is fixed)."""
        if self.lang != "auto":
            return None
        return lambda info: self.on_first_info(info, self._dur_chunk, self._lock_now, log=log)
