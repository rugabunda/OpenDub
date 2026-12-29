"""Whisper transcript cleanup helpers: repetition-loop collapse and overlap dedupe."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…؟۔。！？])\s+")
_SENT_END = ".!?…؟۔。！？"


def _alnum_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


# Narrow source-label guard (B8): only whole-string normalized labels observed as emitted
# non-speech/credit/CTA chunks in live-mode exact sequences. Full-string anchored match, with
# repeated occurrences of the same label allowed for matching only (e.g. "موسيقى موسيقى").
_SOURCE_LABEL_RULES = {
    _alnum_key("موسيقى"): "music",
    _alnum_key("ترجمة نانسي قنقر"): "credit",
    _alnum_key("اشتركوا في القناة"): "cta",
}


def source_label_kind(text: str) -> str:
    """Return 'music'/'credit'/'cta' only when the entire normalized text is one such label
    (optionally the same label repeated); ordinary sentences containing these words return ''."""
    key = _alnum_key(text or "")
    if not key:
        return ""
    for base, kind in _SOURCE_LABEL_RULES.items():
        if base and len(key) % len(base) == 0 and key == base * (len(key) // len(base)):
            return kind
    return ""


# Baseline B4 (2026-12-27; see docs/REFINEMENT-NOTES-*.md): each Whisper model gets its own
# profile, tuned independently from exact-chunk + live-session results (do not assume thresholds
# generalize between model sizes). B1/B2/B3 snapshots are frozen in transcribe_policy.py.
# Keys: no_speech_cut, logprob_cut, logprob_floor (see accepted_transcript).
WHISPER_CONFIDENCE_PROFILES = {
    "small": {"no_speech_cut": 0.90, "logprob_cut": -0.9, "logprob_floor": -1.65},
    "medium": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.40},
    "large-v3": {"no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.35},
}
_WHISPER_CONFIDENCE_DEFAULT = "medium"


def whisper_confidence_limits(model_name: str) -> dict:
    """Confidence thresholds for a Whisper model (per-model profile, independent tuning)."""
    name = str(model_name or "").strip().lower()
    if name in WHISPER_CONFIDENCE_PROFILES:
        return dict(WHISPER_CONFIDENCE_PROFILES[name])
    for key in ("small", "medium", "large-v3"):
        if name.startswith(key):
            return dict(WHISPER_CONFIDENCE_PROFILES[key])
    return dict(WHISPER_CONFIDENCE_PROFILES[_WHISPER_CONFIDENCE_DEFAULT])


def accepted_transcript(segments, no_speech_cut: float = 0.85, logprob_cut: float = -0.9,
                        logprob_floor: float = -1.07) -> tuple[str, int]:
    """Join Whisper segments, dropping clear non-speech/low-confidence ones.

    Rejects a segment when either its average log-probability is very low (`<= logprob_floor`)
    or Whisper says it is probably non-speech with low confidence (`no_speech_prob >= no_speech_cut`
    and `avg_logprob <= logprob_cut`). Genuine quiet speech around no_speech 0.6-0.75 and
    logprob -0.9 to -1.05 is preserved. Language/stream independent (no phrase lists).
    Returns (text, dropped_segment_count).
    """
    kept, dropped = [], 0
    for seg in segments or ():
        text = str(getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        try:
            ns = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        except Exception:
            ns = 0.0
        try:
            lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        except Exception:
            lp = 0.0
        if lp <= logprob_floor or (ns >= no_speech_cut and lp <= logprob_cut):
            dropped += 1
            continue
        kept.append(text)
    return " ".join(kept).strip(), dropped


def retry_transcript_ok(text: str, dur_s: float) -> tuple[bool, str]:
    """Duration-scaled minimum evidence for a no-speech-gate retry transcript."""
    t = (text or "").strip()
    if not t:
        return False, "empty"
    alnum = sum(1 for ch in t if ch.isalnum())
    need = max(3, min(16, int(round(float(dur_s or 0.0) * 1.2))))
    if alnum < need:
        return False, "too_short"
    return True, ""


def is_near_duplicate(norm_a: str, norm_b: str, threshold: float = 0.86,
                      substring_coverage_cut: float = 0.0,
                      modest_extension_threshold: float = 0.80) -> bool:
    """Compare current normalized transcript `norm_a` against recent `norm_b` for duplicates.

    Exact matches and contained-shorter matches are duplicates. When `norm_a` is a modest
    extension of `norm_b` (len(prev)/len(new) >= substring_coverage_cut) and the cut is > 0,
    require fuzzy similarity >= min(threshold, modest_extension_threshold) instead of accepting
    every extension by substring; longer extensions (low coverage) still count immediately.
    Default substring_coverage_cut=0.0 preserves legacy behavior.
    """
    a = norm_a or ""
    b = norm_b or ""
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < 12 or len(b) < 12:
        return False
    if a in b:
        return True
    if b in a:
        if substring_coverage_cut <= 0.0:
            return True
        coverage = len(b) / float(len(a))
        if coverage < substring_coverage_cut:
            return True
        return SequenceMatcher(None, a, b).ratio() >= min(threshold, modest_extension_threshold)
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.7:
        return False
    return SequenceMatcher(None, a, b).ratio() >= threshold


def duplicate_source(norm: str, recent_norms, *, memory=(), now: float | None = None,
                     memory_age_s: float = 0.0, substring_coverage_cut: float = 0.0) -> str | None:
    """Return 'recent' if norm matches last emitted texts, 'memory' if it matches a recent
    duplicate-skipped text within memory_age_s, else None. `memory` is [(norm, timestamp)]."""
    if not norm:
        return None
    for p in recent_norms:
        if is_near_duplicate(norm, p, substring_coverage_cut=substring_coverage_cut):
            return "recent"
    if memory_age_s > 0.0 and memory and now is not None:
        for p, ts in reversed(memory):
            if now - ts <= memory_age_s and is_near_duplicate(
                    norm, p, substring_coverage_cut=substring_coverage_cut):
                return "memory"
    return None


def collapse_repeats(text: str, refined: bool = False):
    """Collapse Whisper repetition loops inside one transcript (e.g. a music/silence chunk where the
    model loops the same sentence 13x). Returns (cleaned_text, removed_count).
      - periodic sentence loop: 'A. B. A. B.' / 'A. B. A. B. A. B.' -> 'A. B.' (unit repeated >= 2x)
      - consecutive identical sentences: 'A. A.' / 'A. A. A.' -> 'A.'
      - word-level loop without punctuation: 'thank you thank you' -> 'thank you'
        (repeated >= 2x; a single word needs >= 4x so emphasis like 'no no' survives)
      - refined=True (B6): also catches short 2-3-word phrase loops with >=4 units, protects
        modest 4-5-word 2x natural repetitions (poems/songs), and discards degenerate loops
        that collapse to <=3 words after >=8 repeats.
    """
    t = (text or "").strip()
    if not t:
        return t, 0
    removed = 0
    # word-level loop: the whole text is a short unit repeated >= 2x (single word >= 4x)
    words = t.split()
    n = len(words)
    if n >= 2:
        for u in range(1, min(9, n // 2 + 1)):
            if n % u:
                continue
            k = n // u
            if k < (4 if u == 1 else 2):
                continue
            unit = [_alnum_key(w) for w in words[:u]]
            if any(unit) and all(_alnum_key(words[i]) == unit[i % u] for i in range(n)):
                kept = list(words[:u])
                m = re.search(r"[.!?…؟۔。！？]+$", words[-1])
                if m and not re.search(r"[.!?…؟۔。！？]$", kept[-1]):
                    kept[-1] = kept[-1].rstrip(",;:،؛") + m.group(0)
                t = " ".join(kept)
                removed += k - 1
                break
    # sentence-level loops
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(t) if p.strip()]
    if not parts:
        return t, removed
    keys = [_alnum_key(p) for p in parts]
    if len(parts) >= 2:
        for u in range(1, len(parts) // 2 + 1):
            if (len(parts) % u == 0 and len(parts) // u >= 2
                    and keys == keys[:u] * (len(parts) // u) and any(keys[:u])):
                removed += len(parts) - u
                parts = parts[:u]
                keys = keys[:u]
                break
    # repeated consecutive block after an intro (e.g. Whisper loops one sentence containing an
    # abbreviation/decimal like "Super Mario Bros. 3D." that the sentence splitter breaks into
    # several parts, so neither the whole-text periodic check nor single-sentence dedupe matches)
    i = 0
    while i < len(parts) - 1:
        found = False
        max_u = min(12, (len(parts) - i) // 2)
        for u in range(1, max_u + 1):
            block = keys[i:i + u]
            if not any(block):
                continue
            end = i + u
            reps = 1
            while end + u <= len(parts) and keys[end:end + u] == block:
                end += u
                reps += 1
            if reps >= 2:
                removed += (reps - 1) * u
                parts = parts[:i + u] + parts[i + u * reps:]
                keys = keys[:i + u] + keys[i + u * reps:]
                found = True
                break
        if not found:
            i += 1
    out = []
    prev = None
    for p in parts:
        key = _alnum_key(p)
        if key and key == prev:
            removed += 1
            if p[-1] in _SENT_END and out and out[-1][-1] not in _SENT_END:
                out[-1] = p
            continue
        out.append(p)
        prev = key
    out_text = " ".join(out).strip()
    out_text, n_word = _collapse_single_word_loops(out_text)
    out_text, n_phrase = _collapse_phrase_loops(out_text, refined=refined)
    total_removed = removed + n_word + n_phrase
    if refined and total_removed >= 8 and len(out_text.split()) <= 3:
        return "", total_removed
    return out_text, total_removed


def _collapse_single_word_loops(text: str, min_reps: int = 4):
    """Collapse a run of the same word repeated >= min_reps anywhere (including sentence endings).

    Preserves short emphasis ("no no", "very very") and carries trailing sentence punctuation."""
    words = (text or "").split()
    out: list[str] = []
    removed = 0
    i = 0
    while i < len(words):
        key = _alnum_key(words[i])
        j = i + 1
        while key and j < len(words) and _alnum_key(words[j]) == key:
            j += 1
        run = j - i
        if key and run >= min_reps:
            keep = words[i]
            m = re.search(r"[.!?…؟۔。！？]+$", words[j - 1])
            if m and not re.search(r"[.!?…؟۔。！？]$", keep):
                keep = keep.rstrip(",;:،؛") + m.group(0)
            out.append(keep)
            removed += run - 1
            i = j
        else:
            out.extend(words[i:j])
            i = j
    return " ".join(out).strip(), removed


def _collapse_phrase_loops(text: str, min_words: int = 4, max_block: int = 24,
                           refined: bool = False, short_min_units: int = 4,
                           two_rep_min_words: int = 6):
    """Collapse consecutive repeated multi-word blocks anywhere (including comma-separated
    phrases with no sentence punctuation), and a trailing partial repeat of the block.
    Returns (cleaned_text, removed_repeat_count).

    refined=True (B6) also handles 2-3-word blocks, but only with >=4 repeated units; it also
    protects 4-5-word blocks repeated exactly twice (natural poems/songs/emphasis)."""
    words = (text or "").split()
    removed = 0
    changed = True
    start_u = 2 if refined else min_words
    while changed and len(words) >= (4 if refined else 2 * min_words):
        changed = False
        keys = [_alnum_key(w) for w in words]
        n = len(keys)
        for u in range(start_u, min(max_block, n // 2) + 1):
            for i in range(0, n - 2 * u + 1):
                block = keys[i:i + u]
                if not all(block) or keys[i + u:i + 2 * u] != block:
                    continue
                reps, end = 2, i + 2 * u
                while end + u <= n and keys[end:end + u] == block:
                    end += u
                    reps += 1
                tail = keys[end:]
                prefix = 0
                while prefix < min(len(tail), u) and tail[prefix] == block[prefix]:
                    prefix += 1
                if refined:
                    if u < min_words:
                        # Short block (2-3 words): require strong evidence, counting a trailing
                        # partial repeat as one unit (e.g. "cars and cars and cars and cars" = 4).
                        if reps + (1 if prefix >= 1 else 0) < short_min_units:
                            continue
                    elif reps == 2 and u < two_rep_min_words:
                        # Protect natural one-off repeats of 4-5 word phrases (poem/song phrasing).
                        continue
                drop_prefix = prefix if prefix >= max(2, u // 2) else 0
                words = words[:i + u] + words[end + drop_prefix:]
                removed += (reps - 1) + (1 if drop_prefix else 0)
                changed = True
                break
            if changed:
                break
    return " ".join(words).strip(), removed


def strip_overlap_prefix(prev_text: str, cur_text: str, max_words: int = 6):
    """Drop words at the start of cur_text already spoken at the end of prev_text (repeated because
    overlapping audio was prepended to the chunk). Returns (remaining_text, removed_text)."""
    prev = (prev_text or "").strip()
    cur = (cur_text or "").strip()
    if not prev or not cur:
        return cur, ""
    pw, cw = prev.split(), cur.split()
    if pw and cw:
        pn = [_alnum_key(w) for w in pw]
        cn = [_alnum_key(w) for w in cw]
        for m in range(min(max_words, len(pn), len(cn)), 0, -1):
            if any(cn[:m]) and pn[-m:] == cn[:m]:
                return " ".join(cw[m:]).strip(), " ".join(cw[:m])
    # scripts without word spaces (e.g. Chinese/Japanese): character-level overlap
    if not any(ch.isspace() for ch in prev) and not any(ch.isspace() for ch in cur):
        pn, cn = _alnum_key(prev), _alnum_key(cur)
        for k in range(min(len(pn), len(cn), 24), 1, -1):
            if pn.endswith(cn[:k]):
                count = cut = 0
                for i, ch in enumerate(cur):
                    if ch.isalnum():
                        count += 1
                        if count >= k:
                            cut = i + 1
                            break
                if cut:
                    return cur[cut:].lstrip(" \t\r\n,.;:!?，。、；：！？"), cur[:cut]
    return cur, ""


class GuardDecision:
    """Structured result of post-ASR worker guards (`TextGuardState.evaluate`)."""

    def __init__(self, status: str, text: str, *, norm: str = "", policy_text: str = "",
                 n_rep: int = 0, removed_overlap: str = "", dup_source: str = "",
                 label_kind: str = "", logs=None):
        self.status = status
        self.text = text
        self.norm = norm
        self.policy_text = policy_text
        self.n_rep = n_rep
        self.removed_overlap = removed_overlap
        self.dup_source = dup_source
        self.label_kind = label_kind
        self.logs = list(logs or [])


class TextGuardState:
    """Shared post-ASR state for live `DubEngine._worker` and offline sequence replay.

    Keeps overlap pairing, repetition collapse (with live toggle), overlap-prefix strip,
    B8 narrow source-label guard, and B5/B7 duplicate + time-bounded memory behavior
    identical in both callers. The
    caller supplies `now` (epoch wall time in live, media seconds in offline replay) so
    15-minute duplicate memory windows follow media time offline.
    """

    def __init__(self, policy, *, overlap_samples: int = 0, collapse_enabled: bool = True):
        from chunker import OverlapState
        self.policy = policy
        self.collapse_enabled = bool(collapse_enabled)
        self.overlap_state = OverlapState(overlap_samples)
        self.recent: list[str] = []
        self.recent_dups: list[tuple[str, float]] = []
        self._taken_prev_text = ""
        self._taken_overlap_len = 0.0

    def clear_gap(self) -> None:
        """Live `_GAP` semantics: clear overlap and recent emitted; keep B7 duplicate memory."""
        self.overlap_state.clear()
        self.recent.clear()
        self._taken_prev_text = ""
        self._taken_overlap_len = 0.0

    def resize_overlap(self, max_samples: int) -> None:
        self.overlap_state.resize(max_samples)
        if self.overlap_state.max_samples <= 0:
            self._taken_prev_text = ""
            self._taken_overlap_len = 0.0

    def take_overlap(self):
        tail, prev = self.overlap_state.take()
        self._taken_prev_text = prev or ""
        self._taken_overlap_len = (len(tail) / 16000.0) if (tail is not None and len(tail)) else 0.0
        return tail, prev

    def evaluate(self, policy_text: str, *, combined_audio, seg_is_max_cut: bool,
                 now: float, overlap_prev_text: str | None = None,
                 overlap_len: float | None = None, dur_s: float | None = None) -> GuardDecision:
        if overlap_prev_text is None:
            overlap_prev_text = self._taken_prev_text
        if overlap_len is None:
            overlap_len = self._taken_overlap_len
        self._taken_prev_text = ""
        self._taken_overlap_len = 0.0
        if dur_s is None:
            try:
                dur_s = len(combined_audio) / 16000.0 if combined_audio is not None else 0.0
            except Exception:
                dur_s = 0.0

        policy = self.policy
        text = str(policy_text or "").strip()
        logs: list[str] = []
        if not text:
            logs.append(f"in {dur_s:.1f}s → no speech detected (skipped)")
            return GuardDecision("empty", "", policy_text=policy_text or "", logs=logs)

        n_rep = 0
        if self.collapse_enabled:
            refined = bool(getattr(policy, "repetition_refinement", False))
            text, n_rep = collapse_repeats(text, refined=refined)
            if n_rep:
                if text:
                    logs.append(f"whisper repetition collapsed ({n_rep} repeated) | {text[:80]}")
                else:
                    logs.append(f"whisper repetition loop discarded ({n_rep} repeated) — skipped")
            if not text:
                return GuardDecision("loop_discarded", "", policy_text=policy_text,
                                     n_rep=n_rep, logs=logs)

        removed = ""
        if overlap_len > 0.0 and overlap_prev_text:
            text, removed = strip_overlap_prefix(overlap_prev_text, text)
            if removed:
                logs.append(f"overlap: removed repeated boundary text | {removed[:80]}")
            if not text:
                logs.append(f"in {dur_s:.1f}s → overlap-only speech (skipped)")
                return GuardDecision("overlap_only", "", policy_text=policy_text, n_rep=n_rep,
                                     removed_overlap=removed, logs=logs)

        if bool(getattr(policy, "source_label_guard", False)):
            label_kind = source_label_kind(text)
            if label_kind:
                logs.append(f"non-speech source label skipped ({label_kind}) | {text}")
                return GuardDecision("non_speech_label", text, policy_text=policy_text,
                                     n_rep=n_rep, removed_overlap=removed,
                                     label_kind=label_kind, logs=logs)

        norm = "".join(ch for ch in text.lower() if ch.isalnum())
        dup_cov_cut = float(getattr(policy, "duplicate_substring_coverage_cut", 0.0) or 0.0)
        dup_mem_size = int(getattr(policy, "duplicate_memory_size", 0) or 0)
        dup_mem_age = float(getattr(policy, "duplicate_memory_age_s", 0.0) or 0.0)
        now_dup = float(now)
        if dup_mem_age > 0 and self.recent_dups:
            self.recent_dups[:] = [(p, ts) for p, ts in self.recent_dups if now_dup - ts <= dup_mem_age]
        dup_src = duplicate_source(norm, self.recent, memory=self.recent_dups, now=now_dup,
                                   memory_age_s=dup_mem_age, substring_coverage_cut=dup_cov_cut)
        if dup_src:
            logs.append(f"skipped duplicate | {text}")
            if dup_src == "recent" and dup_mem_size > 0:
                self.recent_dups.append((norm, now_dup))
                self.recent_dups[:] = self.recent_dups[-dup_mem_size:]
            return GuardDecision("duplicate", text, norm=norm, policy_text=policy_text,
                                 n_rep=n_rep, removed_overlap=removed, dup_source=dup_src, logs=logs)

        if seg_is_max_cut:
            self.overlap_state.commit(combined_audio, text)
        return GuardDecision("accepted", text, norm=norm, policy_text=policy_text,
                             n_rep=n_rep, removed_overlap=removed, logs=logs)

    def note_emitted(self, norm: str) -> None:
        """Record a chunk only after TTS output succeeded/was queued (live semantics)."""
        if norm:
            self.recent.append(norm)
            del self.recent[:-3]
