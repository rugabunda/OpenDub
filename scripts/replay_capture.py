#!/usr/bin/env python3
"""List or slice clips from a capture_stream.py session for offline replay/debugging.

Examples:
  python scripts/replay_capture.py SESSION_DIR --list
  python scripts/replay_capture.py SESSION_DIR --clock 23:25:10 --duration 30 --before 15 --after 15 --out clip.wav
  python scripts/replay_capture.py SESSION_DIR --offset 1850 --duration 25
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from datetime import datetime, timedelta
from pathlib import Path

SAMPLE_RATE = 16000


def load_segments(session_dir: Path) -> tuple[dict, list[dict]]:
    sd = Path(session_dir)
    session = json.loads((sd / "session.json").read_text(encoding="utf-8"))
    segments = []
    sp = sd / "segments.jsonl"
    if sp.exists():
        for line in sp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                segments.append(json.loads(line))
    segments.sort(key=lambda s: float(s.get("start_epoch", 0.0)))
    return session, segments


def clock_to_epoch(clock: str, start_epoch: float, span_s: float = 24 * 3600) -> float:
    """Resolve an HH:MM:SS local clock time to an epoch near the session start."""
    hh, mm, ss = (int(x) for x in clock.strip().split(":"))
    base_day = datetime.fromtimestamp(start_epoch).date()
    candidates = []
    for delta in (-1, 0, 1):
        d = base_day + timedelta(days=delta)
        dt = datetime(d.year, d.month, d.day, hh, mm, ss)
        candidates.append(dt.timestamp())
    in_range = [c for c in candidates if start_epoch - 60 <= c <= start_epoch + span_s + 60]
    if in_range:
        return in_range[0]
    return min(candidates, key=lambda c: abs(c - (start_epoch + span_s / 2.0)))


def extract_clip(session_dir: Path, offset_s: float, duration_s: float, out_path: Path | None = None) -> dict:
    """Cut [offset_s, offset_s + duration_s) from a finalized capture session into a WAV."""
    sd = Path(session_dir)
    session, segments = load_segments(sd)
    if not segments:
        raise RuntimeError("no closed segments in session (wait until capture finishes)")
    start_epoch = float(session["started_epoch"])
    sr = int(session.get("sample_rate", SAMPLE_RATE))
    clip_start = max(0.0, float(offset_s))
    clip_end = clip_start + max(0.05, float(duration_s))
    out = Path(out_path) if out_path else (sd / "clips" / f"clip-{clip_start:07.1f}s-{clip_end - clip_start:.1f}s.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_written = 0
    with wave.open(str(out), "wb") as z:
        z.setnchannels(1)
        z.setsampwidth(2)
        z.setframerate(sr)
        for seg in segments:
            seg_start = float(seg["start_epoch"]) - start_epoch
            seg_dur = float(seg.get("frames", 0)) / float(seg.get("sr", sr))
            seg_end = seg_start + seg_dur
            if seg_end <= clip_start or seg_start >= clip_end:
                continue
            a = max(clip_start, seg_start)
            b = min(clip_end, seg_end)
            rel_a = a - seg_start
            rel_b = b - seg_start
            f0 = int(round(rel_a * sr))
            f1 = int(round(rel_b * sr))
            wav_path = sd / seg["file"]
            with wave.open(str(wav_path), "rb") as src:
                src_sr = src.getframerate()
                if src_sr != sr:
                    raise RuntimeError(f"sample rate mismatch in {wav_path.name}: {src_sr} != {sr}")
                src.setpos(min(f0, src.getnframes()))
                pcm = src.readframes(max(0, min(f1 - f0, src.getnframes() - f0)))
            z.writeframes(pcm)
            frames_written += len(pcm) // 2
    return {"ok": True, "path": str(out), "start_s": clip_start, "duration_s": round(frames_written / float(sr), 3),
            "sample_rate": sr, "session_dir": str(sd)}


def summarize_session(session_dir: Path) -> dict:
    sd = Path(session_dir)
    session, segments = load_segments(sd)
    events_counts: dict[str, int] = {}
    events_total = 0
    ep = sd / "events.jsonl"
    if ep.exists():
        for line in ep.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except Exception:
                continue
            events_total += 1
            for f in ev.get("flags") or []:
                events_counts[f] = events_counts.get(f, 0) + 1
    total_audio = sum(float(s.get("frames", 0)) / float(s.get("sr", SAMPLE_RATE)) for s in segments)
    return {
        "session_dir": str(sd),
        "state": session.get("state", ""),
        "started_at": session.get("started_at", ""),
        "pid": session.get("pid"),
        "process_name": session.get("process_name", ""),
        "segments": len(segments),
        "audio_s": round(total_audio, 2),
        "events_seen": events_total,
        "event_counts": events_counts,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="List or slice a capture_stream.py session.")
    ap.add_argument("session_dir")
    ap.add_argument("--list", action="store_true", help="print session summary and exit")
    ap.add_argument("--offset", type=float, default=None, help="clip anchor offset from session start (seconds)")
    ap.add_argument("--clock", default="", help="clip anchor local clock time HH:MM:SS (matches OpenDub log timestamps)")
    ap.add_argument("--duration", type=float, default=20.0, help="clip duration starting at anchor (seconds)")
    ap.add_argument("--before", type=float, default=0.0, help="extra seconds before anchor")
    ap.add_argument("--after", type=float, default=0.0, help="extra seconds after anchor+duration")
    ap.add_argument("--out", default="", help="output WAV path")
    args = ap.parse_args(argv)
    sd = Path(args.session_dir).expanduser().resolve()
    if args.list:
        print(json.dumps(summarize_session(sd), indent=2, ensure_ascii=False))
        return 0
    session, segments = load_segments(sd)
    if args.offset is None and not args.clock:
        print("error: give --offset SECONDS or --clock HH:MM:SS (or --list)", file=sys.stderr)
        return 2
    if args.offset is not None:
        anchor = float(args.offset)
    else:
        start_epoch = float(session["started_epoch"])
        total = sum(float(s.get("frames", 0)) / float(s.get("sr", SAMPLE_RATE)) for s in segments)
        anchor = max(0.0, clock_to_epoch(args.clock, start_epoch, total) - start_epoch)
    start = anchor - max(0.0, args.before)
    dur = max(0.05, args.duration) + max(0.0, args.before) + max(0.0, args.after)
    res = extract_clip(sd, start, dur, Path(args.out) if args.out else None)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
