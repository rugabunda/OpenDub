"""Optional user terminology hints for Hy-MT3 translation.

File format (`models/mt_glossary.txt`, one per line):
    source term = target term
    # comments and blank lines are ignored
Separators accepted: =, =>, ->, →. Matching ignores Arabic diacritics/tatweel/whitespace
and case so prefixes/suffixes (e.g. بمسيرات) can still match the source term.
Only matching entries are injected into the translation prompt; if none match, the
baseline prompt is unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

_ARABIC_MARKS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_SEPARATORS = ("=>", "->", "→", "=")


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


def matching_glossary(source_text: str, entries, max_entries: int = 12,
                      max_chars: int = 400) -> list[tuple[str, str]]:
    haystack = normalize_term(source_text)
    out: list[tuple[str, str]] = []
    used = 0
    for src, dst in entries or ():
        needle = normalize_term(src)
        if not needle or needle not in haystack:
            continue
        add = len(src) + len(dst) + 6
        if out and (len(out) >= max_entries or used + add > max_chars):
            break
        out.append((src, dst))
        used += add
    return out


def glossary_prompt_prefix(source_text: str, entries) -> str:
    hints = matching_glossary(source_text, entries)
    if not hints:
        return ""
    pairs = "; ".join(f"{src} → {dst}" for src, dst in hints)
    return f"Terminology preferences (use these translations when applicable): {pairs}\n\n"
