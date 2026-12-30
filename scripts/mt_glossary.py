"""Optional user terminology hints for Hy-MT3 translation.

File format (`models/mt_glossary.txt`, one per line):
    source term = target term
    # comments and blank lines are ignored
Separators accepted: =, =>, ->, →. Matching ignores Arabic diacritics/tatweel/whitespace
and case, and permits Arabic proclitic prefixes (و/ف/ب/ل/ك plus optional ال, e.g.
بمسيرات، والمُسيرات) while rejecting matches inside other stems/suffixes.
Only matching entries are injected into the translation prompt; if none match, the
baseline prompt is unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

_ARABIC_MARKS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_SEPARATORS = ("=>", "->", "→", "=")
# Allow up to two attached proclitics (e.g. وبـ/للـ) plus the definite article, but no
# arbitrary stem prefix/suffix: بمسيرات and والمُسيرات match; خمسيرات/مسيراته do not.
_CLITIC_PREFIX = r"(?:[وفبلك]{1,2})?(?:ال)?"
_WORD_CHAR = r"\w"


def normalize_term(text: str) -> str:
    s = _ARABIC_MARKS_RE.sub("", text or "")
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s


def parse_glossary(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    seen = set()
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        src = dst = ""
        for sep in _SEPARATORS:
            if sep in line:
                src, dst = line.split(sep, 1)
                break
        src, dst = src.strip(), dst.strip()
        if not src or not dst:
            continue
        key = (src, dst)
        if key in seen:
            continue
        seen.add(key)
        entries.append(key)
    return entries


def load_glossary(path: Path) -> list[tuple[str, str]]:
    try:
        return parse_glossary(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return []


def _term_pattern(needle: str) -> re.Pattern:
    # Start boundary: not preceded by a word character; optional clitics then the term.
    # End boundary: term must not continue into a longer word (blocks suffix/stem hits).
    return re.compile(
        rf"(?<!{_WORD_CHAR}){_CLITIC_PREFIX}{re.escape(needle)}(?!{_WORD_CHAR})")


def matching_glossary(source_text: str, entries, max_entries: int = 12,
                      max_chars: int = 400) -> list[tuple[str, str]]:
    haystack = normalize_term(source_text)
    if not haystack:
        return []
    # Longest-source-first matching with span de-duplication: a specific longer entry
    # (e.g. "مسيرات هجومية") suppresses shorter overlapping entry ("مسيرات") hints.
    prepared = []
    for idx, (src, dst) in enumerate(entries or ()):
        needle = normalize_term(src)
        if needle:
            prepared.append((len(needle), idx, src, dst, needle))
    prepared.sort(key=lambda item: (-item[0], item[1]))

    out: list[tuple[str, str]] = []
    used = 0
    taken_spans: list[tuple[int, int]] = []
    for _nlen, _idx, src, dst, needle in prepared:
        pattern = _term_pattern(needle)
        match_span = None
        for m in pattern.finditer(haystack):
            span = m.span()
            if not any(span[0] < e and s < span[1] for s, e in taken_spans):
                match_span = span
                break
        if match_span is None:
            continue
        add = len(src) + len(dst) + 6
        if out and (len(out) >= max_entries or used + add > max_chars):
            break
        out.append((src, dst))
        taken_spans.append(match_span)
        used += add
    return out


def glossary_prompt_prefix(source_text: str, entries) -> str:
    hints = matching_glossary(source_text, entries)
    if not hints:
        return ""
    pairs = "; ".join(f"{src} → {dst}" for src, dst in hints)
    return f"Terminology preferences (use these translations when applicable): {pairs}\n\n"
