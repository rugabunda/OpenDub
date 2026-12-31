"""Pure two-axis music/speech scene state machine for Stage 3 HarmoChrono routing.

Foreground vocal type and music-bed presence are separate questions:
  - stem accompaniment energy + FireRed music/singing -> music bed / performance evidence
  - FireRed speech with vocal activity -> spoken speech, including speech over music
  - accompaniment energy near silence -> no music bed (phone/speech-only)

Scenes:
  * speech_only       dub + HarmoChrono accompaniment stem only (never raw original background)
  * speech_over_music dub + aligned original stereo mix underneath, deeply hold-ducked
  * music_performance original stereo music alone; spoken TTS suppressed

The state machine is time-based, deterministic and dependency-free (no I/O, no model imports),
so it can be unit-tested and replayed offline over labeled captures.
"""
from __future__ import annotations

from dataclasses import dataclass, field


SCENES = ("speech_only", "speech_over_music", "music_performance")


@dataclass
class SceneDecision:
    scene: str
    prev: str
    changed: bool
    reason: str
    music_bed: bool
    performance_evidence: bool
    speech_evidence: bool
    confidence: float = 0.0
    dwell_s: float = 0.0
    perf_streak_s: float = 0.0
    speech_exit_streak_s: float = 0.0
    music_absent_streak_s: float = 0.0
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "scene": self.scene, "prev": self.prev, "changed": self.changed,
            "reason": self.reason, "music_bed": self.music_bed,
            "performance_evidence": self.performance_evidence,
            "speech_evidence": self.speech_evidence,
            "confidence": round(self.confidence, 3),
            "dwell_s": round(self.dwell_s, 3),
            "perf_streak_s": round(self.perf_streak_s, 3),
            "speech_exit_streak_s": round(self.speech_exit_streak_s, 3),
            "music_absent_streak_s": round(self.music_absent_streak_s, 3),
            "metrics": dict(self.metrics),
        }


class MusicSceneRouter:
    """Two-axis scene router with time hysteresis and minimum performance dwell."""

    def __init__(
        self,
        *,
        acc_floor_db: float = -68.0,
        vocal_floor_db: float = -75.0,
        bed_relative_db: float = 18.0,
        music_frac_min: float = 0.40,
        singing_min: float = 0.50,
        perf_music_min: float = 0.70,
        perf_max_speech: float = 0.35,
        speech_min: float = 0.25,
        enter_perf_s: float = 1.25,
        exit_perf_s: float = 1.0,
        perf_min_dwell_s: float = 2.0,
        exit_speech_frac: float = 0.55,
        exit_low_singing: float = 0.30,
        music_absent_exit_s: float = 1.5,
        bed_release_s: float = 0.75,
        max_dt_s: float = 0.5,
    ):
        self.acc_floor_db = float(acc_floor_db)
        self.vocal_floor_db = float(vocal_floor_db)
        self.bed_relative_db = max(0.0, float(bed_relative_db))
        self.music_frac_min = float(music_frac_min)
        self.singing_min = float(singing_min)
        self.perf_music_min = float(perf_music_min)
        self.perf_max_speech = float(perf_max_speech)
        self.speech_min = float(speech_min)
        self.enter_perf_s = max(0.0, float(enter_perf_s))
        self.exit_perf_s = max(0.0, float(exit_perf_s))
        self.perf_min_dwell_s = max(0.0, float(perf_min_dwell_s))
        self.exit_speech_frac = float(exit_speech_frac)
        self.exit_low_singing = float(exit_low_singing)
        self.music_absent_exit_s = max(0.0, float(music_absent_exit_s))
        self.bed_release_s = max(0.0, float(bed_release_s))
        self.max_dt_s = max(0.01, float(max_dt_s))
        self.reset()

    def reset(self):
        self.scene = "speech_only"
        self._last_t: float | None = None
        self._dwell_s = 0.0
        self._perf_streak_s = 0.0
        self._speech_exit_streak_s = 0.0
        self._music_absent_streak_s = 0.0
        self._last_reason = "reset"

    @staticmethod
    def _clamp01(v) -> float:
        try:
            x = float(v)
        except Exception:
            x = 0.0
        if x != x:
            return 0.0
        return max(0.0, min(1.0, x))

    def update(self, now: float, vocal_db: float, accompaniment_db: float,
               speech_frac: float, singing_frac: float, music_frac: float,
               dt: float | None = None) -> SceneDecision:
        now = float(now)
        if dt is None:
            if self._last_t is None:
                dt = 0.0
            else:
                dt = max(0.0, min(self.max_dt_s, now - self._last_t))
        else:
            dt = max(0.0, min(self.max_dt_s, float(dt)))
        self._last_t = now
        dt = max(0.0, float(dt))

        sp = self._clamp01(speech_frac)
        si = self._clamp01(singing_frac)
        mu = self._clamp01(music_frac)
        try:
            voc = float(vocal_db)
            acc = float(accompaniment_db)
        except Exception:
            voc, acc = -120.0, -120.0

        acc_real = bool(acc >= self.acc_floor_db and acc >= voc - self.bed_relative_db)
        vocal_present = bool(voc >= self.vocal_floor_db)
        # Axis B: real accompaniment energy confirmed by FireRed music/singing evidence.
        music_bed = bool(acc_real and (mu >= self.music_frac_min or si >= self.singing_min))
        # Positive performance evidence: real music bed with singing or music-dominant low-speech.
        perf_evidence = bool(acc_real and (
            si >= self.singing_min
            or (mu >= self.perf_music_min and sp <= self.perf_max_speech)
        ))
        speech_evidence = bool(sp >= self.speech_min and vocal_present)
        # Sustained speech can leave a performance only when FireRed no longer says singing and
        # the vocal stem is actually present (not a false speech spike on instrumental music).
        speech_exit_window = bool(
            sp >= self.exit_speech_frac
            and si < self.exit_low_singing
            and vocal_present
        )

        prev = self.scene
        reason = "hold"
        new_scene = prev
        if prev != "music_performance":
            self._perf_streak_s = (self._perf_streak_s + dt) if perf_evidence else 0.0
            if music_bed:
                self._music_absent_streak_s = 0.0
            else:
                self._music_absent_streak_s += dt
            if self._perf_streak_s >= self.enter_perf_s:
                new_scene = "music_performance"
                reason = "performance_entered"
            elif music_bed:
                new_scene = "speech_over_music"
                reason = "music_bed_present" if prev != new_scene else "music_bed_hold"
            else:
                new_scene = "speech_only"
                reason = "no_music_bed" if prev != new_scene else "speech_only_hold"
        else:
            self._dwell_s += dt
            if not music_bed:
                self._music_absent_streak_s += dt
            else:
                self._music_absent_streak_s = 0.0
            if speech_exit_window:
                self._speech_exit_streak_s += dt
            else:
                self._speech_exit_streak_s = 0.0

            if (self._dwell_s >= self.perf_min_dwell_s
                    and self._speech_exit_streak_s >= self.exit_perf_s):
                new_scene = "speech_over_music" if music_bed else "speech_only"
                reason = "speech_exit" if music_bed else "speech_exit_no_music"
            elif self._music_absent_streak_s >= self.music_absent_exit_s:
                new_scene = "speech_only"
                reason = "music_absent_exit"
            else:
                new_scene = "music_performance"
                reason = "performance_hold"

        if new_scene != "music_performance":
            self._dwell_s = 0.0
            self._speech_exit_streak_s = 0.0
        else:
            if prev != "music_performance":
                self._dwell_s = 0.0
                self._speech_exit_streak_s = 0.0
                self._music_absent_streak_s = 0.0

        # Avoid speech_only <-> speech_over_music flapping during brief FireRed music dropouts.
        if prev == "speech_over_music" and new_scene == "speech_only" and self._music_absent_streak_s < self.bed_release_s:
            new_scene = "speech_over_music"
            reason = "music_bed_brief_gap"

        self.scene = new_scene
        self._last_reason = reason
        if new_scene == "music_performance":
            conf = min(1.0, self._perf_streak_s / max(1e-6, self.enter_perf_s))
        elif new_scene == "speech_over_music":
            conf = max(sp, mu, si)
        else:
            conf = max(1.0 - mu, sp, 0.5 if not music_bed else 0.0)
        return SceneDecision(
            scene=self.scene, prev=prev, changed=(self.scene != prev), reason=reason,
            music_bed=bool(music_bed), performance_evidence=bool(perf_evidence),
            speech_evidence=bool(speech_evidence), confidence=conf,
            dwell_s=self._dwell_s, perf_streak_s=self._perf_streak_s,
            speech_exit_streak_s=self._speech_exit_streak_s,
            music_absent_streak_s=self._music_absent_streak_s,
            metrics={
                "vocal_db": round(voc, 1), "accompaniment_db": round(acc, 1),
                "speech_frac": round(sp, 3), "singing_frac": round(si, 3),
                "music_frac": round(mu, 3), "speech_exit_window": bool(speech_exit_window),
            },
        )
