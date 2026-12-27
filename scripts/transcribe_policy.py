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
    emit_guard_logs: bool = True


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
}
ACTIVE_BASELINE = "B2"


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
    return kw


def transcribe_with_policy(wm, audio, *, task: str, language: str | None, model_name: str,
                           policy: WhisperPolicy | None = None,
                           log: Callable[[str], None] | None = None,
                           on_first_info: Callable[[Any], str | None] | None = None
                           ) -> TranscribeResult:
    """Run one chunk through the policy (first pass, optional retry, guards) and return details.

    `on_first_info(info)` is called after the first pass and before deciding the retry language,
    preserving the worker's auto-language update timing; its non-None return replaces the retry
    language.
    """
    policy = policy or get_whisper_policy()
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

    result = TranscribeResult(
        policy_id=policy.policy_id,
        info=info,
        first_raw=first_raw,
        dropped_segments=dropped,
        first_segments=tuple(first_segs),
    )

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
