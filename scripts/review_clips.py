#!/usr/bin/env python3
"""Save padded review clips for flagged/suspicious events in a capture_stream session.

Runs from events.jsonl + closed WAV segments. Events whose review window extends into an
open/unclosed segment are reported as pending and picked up on a later run.

Examples:
  python scripts/review_clips.py SESSION_DIR --out-dir REVIEW_DIR
  python scripts/review_clips.py SESSION_DIR --before 10 --after 15
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from replay_capture import extract_clip, load_segments

DEFAULT_BEFORE_S = 10.0
DEFAULT_AFTER_S = 15.0
DEFAULT_FLAGS = {
    "no_speech_gate", "repetition_collapsed", "duplicate_skipped",
    "overlap_removed", "overlap_only_skipped", "whisper_error", "overload",
}
_SUSPICIOUS_RE = re.compile(
    r"retry rejected|low[_-]?confidence|skipped duplicate|repetition collapsed|"
    r"no-speech gate hit|overlap-only speech|whisper error|overload|"
    r"thank you for watching|see you next time|to be continued", re.I)


def is_inquiry_event(ev: dict, flags: set[str] | None = None) -> bool:
    ev_flags = set(ev.get("flags") or [])
    wanted = DEFAULT_FLAGS if flags is None else flags
    if ev_flags & wanted:
        return True
    return bool(_SUSPICIOUS_RE.search(str(ev.get("line", ""))))


def load_events(session_dir: Path) -> list[dict]:
    ep = Path(session_dir) / "events.jsonl"
    out = []
    if ep.exists():
        for raw in ep.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            if isinstance(ev, dict):
                out.append(ev)
    return out


def inquiry_groups(events: list[dict], flags: set[str] | None = None,
                   merge_within_s: float = 4.0) -> list[dict]:
    """Group nearby flagged events so one clip covers multi-flag lines at the same moment."""
    rows = []
    for ev in events:
        if not is_inquiry_event(ev, flags):
            continue
        try:
            off = float(ev.get("offset_s"))
        except Exception:
            continue
        rows.append({"offset_s": off, "events": [ev]})
    rows.sort(key=lambda r: r["offset_s"])
    groups: list[dict] = []
    for row in rows:
        if groups and abs(row["offset_s"] - groups[-1]["offset_s"]) <= merge_within_s:
            groups[-1]["events"].append(row["events"][0])
            groups[-1]["offset_s"] = min(groups[-1]["offset_s"], row["offset_s"])
        else:
            groups.append(row)
    for g in groups:
        evs = g["events"]
        g["clock"] = next((str(e.get("log_time") or "") for e in evs if e.get("log_time")), "")
        fl = sorted({f for e in evs for f in (e.get("flags") or [])})
        g["flags"] = fl
        g["lines"] = [str(e.get("line", "")).strip() for e in evs if e.get("line")]
    return groups


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:48] or "event"


def review_session_clips(session_dir: Path, out_dir: Path, *,
                         before_s: float = DEFAULT_BEFORE_S,
                         after_s: float = DEFAULT_AFTER_S,
                         flags: set[str] | None = None) -> dict:
    sd = Path(session_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    session, segments = load_segments(sd)
    start_epoch = float(session.get("started_epoch", 0.0))
    sr = int(session.get("sample_rate", 16000))
    closed_end = 0.0
    if segments:
        last = segments[-1]
        closed_end = (float(last.get("start_epoch", 0.0)) - start_epoch
                      + float(last.get("frames", 0)) / float(last.get("sr", sr)))
    events = load_events(sd)
    groups = inquiry_groups(events, flags=flags)
    saved, pending = [], []
    for g in groups:
        anchor = g["offset_s"]
        if not segments or anchor + float(after_s) > closed_end + 0.25:
            pending.append({
                "anchor_s": round(anchor, 2), "clock": g["clock"], "flags": g["flags"],
                "lines": g["lines"], "reason": "window extends beyond closed segments",
                "available_closed_s": round(closed_end, 2),
            })
            continue
        clip_start = max(0.0, anchor - float(before_s))
        clip_dur = max(0.5, anchor + float(after_s) - clip_start)
        tag = "-".join(g["flags"]) or "suspicious"
        clock_slug = (g["clock"] or f"{anchor:.1f}s").replace(":", "-")
        name = f"review-{clock_slug}-{_slug(tag)}.wav"
        dest = od / name
        res = extract_clip(sd, clip_start, clip_dur, dest)
        saved.append({
            "file": name, "anchor_s": round(anchor, 2), "start_s": round(clip_start, 2),
            "duration_s": res.get("duration_s"), "clock": g["clock"],
            "flags": g["flags"], "lines": g["lines"],
        })
    manifest = {
        "schema": 1, "session_dir": str(sd), "session_state": session.get("state", ""),
        "closed_audio_s": round(closed_end, 2), "before_s": before_s, "after_s": after_s,
        "saved": saved, "pending": pending,
    }
    (od / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    lines = [
        f"Review clips for {sd}",
        f"State: {manifest['session_state']} | closed audio: {closed_end:.1f}s | "
        f"pre/post padding: {before_s:g}s/{after_s:g}s",
        f"Saved: {len(saved)} | Pending: {len(pending)}",
        "",
    ]
    for r in saved:
        lines.append(f"{r['file']}\t{r['duration_s']:.1f}s\tstart {r['start_s']:.1f}s\t"
                     f"anchor {r['anchor_s']:.1f}s\tclock {r['clock']}\tflags {','.join(r['flags']) or '-'}")
        for ln in r["lines"]:
            lines.append(f"  {ln}")
    if pending:
        lines.append("")
        lines.append("PENDING (wait for segment close / capture finish):")
        for p in pending:
            lines.append(f"anchor {p['anchor_s']:.1f}s\tclock {p['clock']}\tflags {','.join(p['flags']) or '-'}")
            for ln in p["lines"]:
                lines.append(f"  {ln}")
    (od / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session_dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--before", type=float, default=DEFAULT_BEFORE_S)
    ap.add_argument("--after", type=float, default=DEFAULT_AFTER_S)
    ap.add_argument("--flags", default="", help="comma-separated flag names to select (default: all inquiry flags)")
    args = ap.parse_args(argv)
    flags = ({f.strip() for f in args.flags.split(",") if f.strip()} or None)
    res = review_session_clips(Path(args.session_dir).expanduser().resolve(),
                               Path(args.out_dir).expanduser().resolve(),
                               before_s=args.before, after_s=args.after, flags=flags)
    print(json.dumps({"saved": len(res["saved"]), "pending": len(res["pending"]),
                      "out_dir": str(Path(args.out_dir)), "closed_audio_s": res["closed_audio_s"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
