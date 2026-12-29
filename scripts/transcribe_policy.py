"""Versioned Whisper transcription policies (single source of truth for app + benchmarks).

Each baseline policy defines every transcription/retry/guard behavior so offline replay and the live
worker run identical code. Keep old policies immutable; add a new policy ID for tuning candidates and
record it in the baseline registry in docs/REFINEMENT-NOTES-*.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from text_guard import accepted_transcript, retry_transcript_ok, whisper_confidence_limits


@dataclass(frozen=True)
class WhisperPolicy:
    policy_id: str
    vad_filter: bool | None = True            # None = omit kwarg (B0 legacy calls)
    vad_parameters: Mapping[str, Any] | None = None
    retry_vad_filter: bool | None = True
    retry_vad_parameters: Mapping[str, Any] | None = None
    condition_on_previous_text: bool = False
    confidence_gate: bool = True
    # None -> built-in per-model WHISPER_CONFIDENCE_PROFILES via whisper_confidence_limits.
    confidence_profiles: Mapping[str, Mapping[str, float]] | None = None
    retry_enabled: bool = True
    retry_mode: str = "duration_scaled"       # "legacy" | "duration_scaled" | "none"
    retry_no_speech_threshold: float = 1.0
    retry_temperature: float = 0.0
    # Study-only: when set, passes a fixed temperature on the first pass (e.g. 0.0 disables
    # Whisper temperature fallback for deterministic A/B comparisons). None keeps library default.
    decode_temperature: float | None = None
    # B5 duplicate guard: modest new-text extensions (coverage >= cut) require fuzzy ratio >=0.80.
    duplicate_substring_coverage_cut: float = 0.0
    # B6 repetition guard: short-block loops, protected 2x natural phrases, degenerate discard.
    repetition_refinement: bool = False
    # B7: remember skipped duplicate texts so orphan repeats after long gaps (e.g. outro music) are caught.
    duplicate_memory_size: int = 0
    duplicate_memory_age_s: float = 0.0
    emit_guard_logs: bool = True
    # B3 root-cause gate: require at least this much Silero VAD speech in the base chunk audio
    # (before boundary-overlap prepend). 0 disables the precheck.
    min_speech_s: float = 0.0
    # B8 narrow source-label guard: drop whole-string normalized non-speech/credit/CTA labels
    # after collapse/overlap strip (anchored match in text_guard.source_label_kind).
    source_label_guard: bool = False


@dataclass
class TranscribeResult:
    policy_id: str
    text: str = ""
    info: Any = None
    first_raw: str = ""
    retry_raw: str = ""
    retry_used: bool = False
    retry_accepted: bool = False
    retry_rejected_reason: str = ""
    retry_language: str | None = None
    dropped_segments: int = 0
    retry_dropped_segments: int = 0
    first_segments: tuple[Any, ...] = ()
    retry_segments: tuple[Any, ...] = ()
    vad_speech_s: float | None = None
    skipped_low_speech: bool = False


# Frozen per-model profile snapshots for reproducibility (do not edit existing baselines).
_B1_PROFILES = {
    "small": {"no_speech_cut": 0.85, "logprob_cut": -0.9, "logprob_floor": -1.35},
    "medium": {"no_speech_cut": 0.85, "logprob_cut": -0.9, "logprob_floor": -1.07},
    "large-v3": {"no_speech_cut": 0.85, "logprob_cut": -0.9, "logprob_floor": -1.07},
}
_B2_PROFILES = {
    "small": {"no_speech_cut": 0.90, "logprob_cut": -0.9, "logprob_floor": -1.52},
    "medium": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.26},
    "large-v3": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.25},
}
_B4_PROFILES = {
    "small": {"no_speech_cut": 0.90, "logprob_cut": -0.9, "logprob_floor": -1.65},
    "medium": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.40},
    "large-v3": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.35},
}


def vad_speech_seconds(audio) -> float:
    """Total Silero VAD speech duration (seconds); lazy import for pure-policy tests."""
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    arr = np.asarray(audio, dtype=np.float32)
    spans = get_speech_timestamps(arr, VadOptions())
    return sum(max(0, int(s.get("end", 0)) - int(s.get("start", 0))) for s in spans) / 16000.0

# B0 = exact pre-refinement behavior (kept for comparisons; do not edit).
BASELINE_POLICIES: dict[str, WhisperPolicy] = {
    "B0": WhisperPolicy(
        policy_id="B0",
        vad_filter=None,
        retry_vad_filter=None,
        confidence_gate=False,
        retry_mode="legacy",
        emit_guard_logs=False,
    ),
    # B1 = first VAD + per-model confidence baseline (superseded by B2; kept frozen).
    "B1": WhisperPolicy(
        policy_id="B1",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B1_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
    ),
    # B2 = current default baseline: looser per-model confidence thresholds keep quiet speech.
    "B2": WhisperPolicy(
        policy_id="B2",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B2_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
    ),
    # B3 = B2 profiles + base-audio VAD speech precheck before overlap/transcription.
    "B3": WhisperPolicy(
        policy_id="B3",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B2_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
    ),
    # B4 = B3 + looser per-model confidence floors (more headroom for quiet/noisy genuine speech).
    "B4": WhisperPolicy(
        policy_id="B4",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B4_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
    ),
    # B5 = B4 + modest-extension substring duplicate guard (fixes genuine 'with my hair'
    # continuation being dropped after an earlier shorter stem; keeps long hallucination variants).
    "B5": WhisperPolicy(
        policy_id="B5",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B4_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
        duplicate_substring_coverage_cut=0.5,
    ),
    # B6 = B5 + refined repetition collapse (short-block loops; natural 2x 4-5-word phrases
    # protected; degenerate loops with >=8 repeats and <=3 remaining words discarded).
    "B6": WhisperPolicy(
        policy_id="B6",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B4_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
        duplicate_substring_coverage_cut=0.5,
        repetition_refinement=True,
    ),
    # B7 = B6 + time-bounded duplicate-skip memory (last 8, 15 min) for orphan hallucination repeats.
    "B7": WhisperPolicy(
        policy_id="B7",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B4_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
        duplicate_substring_coverage_cut=0.5,
        repetition_refinement=True,
        duplicate_memory_size=8,
        duplicate_memory_age_s=900.0,
    ),
    # B8 = B7 + narrow whole-string source-label guard for observed emitted labels
    # (موسيقى / ترجمة نانسي قنقر / اشتركوا في القناة). Full-string anchored; sentences preserved.
    "B8": WhisperPolicy(
        policy_id="B8",
        vad_filter=True,
        retry_vad_filter=True,
        confidence_gate=True,
        confidence_profiles=_B4_PROFILES,
        retry_mode="duration_scaled",
        emit_guard_logs=True,
        min_speech_s=1.0,
        duplicate_substring_coverage_cut=0.5,
        repetition_refinement=True,
        duplicate_memory_size=8,
        duplicate_memory_age_s=900.0,
        source_label_guard=True,
    ),
}
ACTIVE_BASELINE = "B8"


def get_whisper_policy(policy_id: str | None = None) -> WhisperPolicy:
    key = policy_id or ACTIVE_BASELINE
    try:
        return BASELINE_POLICIES[key]
    except KeyError as exc:
        raise KeyError(f"unknown Whisper policy: {key}") from exc


def resolve_confidence_limits(model_name: str, policy: WhisperPolicy) -> dict[str, float] | None:
    """Return confidence limits for this model under the policy, or None when gate is off."""
    if not policy.confidence_gate:
        return None
    profiles = policy.confidence_profiles
    if profiles:
        name = str(model_name or "").strip().lower()
        if name in profiles:
            return dict(profiles[name])
        for key in ("small", "medium", "large-v3"):
            if name.startswith(key) and key in profiles:
                return dict(profiles[key])
        if "medium" in profiles:
            return dict(profiles["medium"])
        return dict(next(iter(profiles.values())))
    return whisper_confidence_limits(model_name)


def _join_segments(segments) -> str:
    return " ".join(str(getattr(s, "text", "") or "").strip() for s in segments).strip()


def policy_call_kwargs(policy: WhisperPolicy, *, task: str, language: str | None,
                       retry: bool = False) -> dict[str, Any]:
    """Public helper for caching raw decode calls exactly as the policy would make them."""
    return _call_kwargs(policy, task=task, language=language, retry=retry)


def _call_kwargs(policy: WhisperPolicy, *, task: str, language: str | None,
                 retry: bool) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "task": task,
        "language": language,
        "condition_on_previous_text": policy.condition_on_previous_text,
    }
    vad = policy.retry_vad_filter if retry else policy.vad_filter
    if vad is not None:
        kw["vad_filter"] = bool(vad)
    vad_params = policy.retry_vad_parameters if retry else policy.vad_parameters
    if vad_params is not None:
        kw["vad_parameters"] = dict(vad_params)
    if retry:
        kw["no_speech_threshold"] = float(policy.retry_no_speech_threshold)
        kw["temperature"] = float(policy.retry_temperature)
    elif policy.decode_temperature is not None:
        kw["temperature"] = float(policy.decode_temperature)
    return kw


def transcribe_with_policy(wm, audio, *, task: str, language: str | None, model_name: str,
                           policy: WhisperPolicy | None = None,
                           log: Callable[[str], None] | None = None,
                           on_first_info: Callable[[Any], str | None] | None = None,
                           base_audio=None, speech_s: float | None = None,
                           speech_duration_fn: Callable[[Any], float] | None = None
                           ) -> TranscribeResult:
    """Run one chunk through the policy (first pass, optional retry, guards) and return details.

    `on_first_info(info)` is called after the first pass and before deciding the retry language,
    preserving the worker's auto-language update timing; its non-None return replaces the retry
    language. `base_audio` is the chunk audio before overlap prepend (used by B3's VAD precheck);
    `speech_s` or `speech_duration_fn` can inject/override speech-duration measurement.
    """
    policy = policy or get_whisper_policy()
    result = TranscribeResult(policy_id=policy.policy_id)
    if policy.min_speech_s > 0:
        try:
            if speech_s is None:
                fn = speech_duration_fn or vad_speech_seconds
                speech_s = float(fn(base_audio if base_audio is not None else audio))
            result.vad_speech_s = float(speech_s)
            if result.vad_speech_s < float(policy.min_speech_s):
                result.skipped_low_speech = True
                return result
        except Exception:
            pass            # fail open if VAD precheck is unavailable

    limits = resolve_confidence_limits(model_name, policy)
    dur_s = len(audio) / 16000.0

    first_kw = _call_kwargs(policy, task=task, language=language, retry=False)
    segs_iter, info = wm.transcribe(audio, **first_kw)
    first_segs = list(segs_iter)
    first_raw = _join_segments(first_segs)
    if limits is not None:
        text, dropped = accepted_transcript(first_segs, **limits)
        if dropped and policy.emit_guard_logs and log is not None:
            log(f"whisper low-confidence segment(s) dropped ({dropped})")
    else:
        text, dropped = first_raw, 0

    result.info = info
    result.first_raw = first_raw
    result.dropped_segments = dropped
    result.first_segments = tuple(first_segs)

    retry_language = language
    if on_first_info is not None:
        maybe_lang = on_first_info(info)
        if maybe_lang is not None:
            retry_language = maybe_lang

    if not text and policy.retry_enabled and policy.retry_mode != "none":
        result.retry_used = True
        result.retry_language = retry_language
        retry_kw = _call_kwargs(policy, task=task, language=retry_language, retry=True)
        segs2_iter, _info2 = wm.transcribe(audio, **retry_kw)
        retry_segs = list(segs2_iter)
        retry_raw = _join_segments(retry_segs)
        if limits is not None:
            retry_text, dropped2 = accepted_transcript(retry_segs, **limits)
            if dropped2 and policy.emit_guard_logs and log is not None:
                log(f"whisper retry low-confidence segment(s) dropped ({dropped2})")
        else:
            retry_text, dropped2 = retry_raw, 0

        if policy.retry_mode == "legacy":
            ok = sum(ch.isalnum() for ch in retry_text) >= 2
            why = "" if ok else ("too_short" if retry_text else "empty")
        else:
            ok, why = retry_transcript_ok(retry_text, dur_s)

        if ok:
            text = retry_text
            result.retry_accepted = True
            if policy.emit_guard_logs and log is not None:
                log(f"whisper no-speech gate hit on a {dur_s:.1f}s chunk — recovered on retry")
        else:
            text = ""
            result.retry_rejected_reason = why
            if policy.emit_guard_logs and log is not None and retry_raw:
                reason = why if retry_text else ("low_confidence" if dropped2 else why)
                log(f"whisper no-speech gate hit on a {dur_s:.1f}s chunk — retry rejected "
                    f"({reason}) | {retry_raw[:80]}")
        result.retry_raw = retry_raw
        result.retry_dropped_segments = dropped2
        result.retry_segments = tuple(retry_segs)

    result.text = text
    return result
