#!/usr/bin/env python3
"""Replay TextGuardState over saved sequence JSON transcripts (CPU-only, no ASR/model load).

Verifies a guard-only policy change (e.g. B7 -> B8 source-label guard) against recorded
`replay_pipeline.py sequence` outputs without rerunning Whisper. Input JSON must have the
worker-parity `chunks` list produced by `replay_pipeline.run_sequence` (`policy_text`,
`max_cut`, `dur_s`, start/end, original status/text). Overlap decisions use placeholder audio
of the recorded duration, which preserves the overlap-text state without loading audio.

Example:
  python scripts/replay_saved_guards.py --policy B8 \\
      D:/AI/Audio/Zen-Audio/recordings/window-a-20261229/sequences/B7_*_live_transcribe_*.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_guard import TextGuardState  # noqa: E402
from transcribe_policy import get_whisper_policy  # noqa: E402

SAMPLE_RATE = 16000


def replay_saved_chunks(payload: dict, *, policy_id: str, overlap_s: float | None = None,
                        collapse_enabled: bool | None = None) -> dict:
    """Reapply guards to saved transcript chunks; returns counts, rows, and changed rows."""
    policy = get_whisper_policy(policy_id)
    saved_summary = payload.get("summary") or {}
    chunks = payload.get("chunks") or []
    if overlap_s is None:
        overlap_s = float(saved_summary.get("overlap_s", 0.3))
    if collapse_enabled is None:
        collapse_enabled = bool(saved_summary.get("collapse_enabled", True))
    overlap_n = int(round(max(0.0, float(overlap_s)) * SAMPLE_RATE))
    guards = TextGuardState(policy, overlap_samples=overlap_n,
                            collapse_enabled=collapse_enabled)
    counts = Counter()
    rows = []
    changes = []
    for idx, chunk in enumerate(chunks):
        guards.take_overlap()
        dur = float(chunk.get("dur_s") or max(0.0, float(chunk.get("end_s", 0.0))
                                              - float(chunk.get("start_s", 0.0))))
        n_samples = max(int(round(dur * SAMPLE_RATE)), overlap_n + SAMPLE_RATE)
        audio = np.zeros(n_samples, dtype=np.float32)
        gd = guards.evaluate(
            str(chunk.get("policy_text") or ""), combined_audio=audio,
            seg_is_max_cut=bool(chunk.get("max_cut")),
            now=float(chunk.get("end_s", 0.0)), dur_s=dur)
        counts["chunks"] += 1
        if gd.n_rep:
            counts["repetition_collapsed"] += 1
        if gd.removed_overlap:
            counts["overlap_removed"] += 1
        rec = {
            "index": idx, "start_s": chunk.get("start_s"), "end_s": chunk.get("end_s"),
            "dur_s": dur, "max_cut": bool(chunk.get("max_cut")),
            "policy_text": chunk.get("policy_text"), "status": "",
            "text": "", "removed_overlap": gd.removed_overlap,
            "collapsed": gd.n_rep, "guard_logs": gd.logs,
        }
        if gd.status in ("empty", "loop_discarded"):
            rec["status"] = "empty"
            counts["empty"] += 1
        elif gd.status == "overlap_only":
            rec["status"] = "overlap_only"
            counts["overlap_only"] += 1
        elif gd.status == "duplicate":
            rec["status"] = "duplicate"
            rec["text"] = gd.text
            rec["duplicate_source"] = gd.dup_source
            counts["duplicate_skipped"] += 1
        elif gd.status == "non_speech_label":
            rec["status"] = "non_speech_label"
            rec["text"] = gd.text
            rec["label_kind"] = gd.label_kind
            counts["non_speech_label_skipped"] += 1
        else:
            rec["status"] = "emitted"
            rec["text"] = gd.text
            guards.note_emitted(gd.norm)
            counts["emitted"] += 1
        rows.append(rec)

        old_status = str(chunk.get("status") or "")
        old_text = str(chunk.get("text") or "")
        if rec["status"] != old_status or rec["text"] != old_text:
            changes.append({
                "index": idx, "start_s": chunk.get("start_s"), "end_s": chunk.get("end_s"),
                "policy_text": chunk.get("policy_text"),
                "from_status": old_status, "from_text": old_text,
                "to_status": rec["status"], "to_text": rec["text"],
                "label_kind": rec.get("label_kind", ""), "guard_logs": rec["guard_logs"],
            })
    return {
        "policy": policy_id,
        "counts": dict(counts),
        "emitted": counts["emitted"],
        "loaded": bool(getattr(policy, "source_label_guard", False)),
        "source_summary": {
            "policy": saved_summary.get("policy"), "model": saved_summary.get("model"),
            "task": saved_summary.get("task"), "language": saved_summary.get("language"),
            "overlap_s": float(overlap_s), "collapse_enabled": bool(collapse_enabled),
            "chunks": len(chunks),
        },
        "changes": changes,
        "chunks": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="saved sequence JSON files")
    ap.add_argument("--policy", default="B8", help="policy ID to replay (default B8)")
    ap.add_argument("--out", default="", help="write full results JSON here")
    args = ap.parse_args(argv)
    results = {}
    for raw in args.files:
        path = Path(raw)
        payload = json.loads(path.read_text(encoding="utf-8"))
        res = replay_saved_chunks(payload, policy_id=args.policy)
        results[str(path)] = res
        print(f"{path.name}: {res['source_summary']['model']} "
              f"{res['source_summary']['task']} {res['source_summary']['language']} "
              f"-> {res['policy']} {res['counts']} changes={len(res['changes'])}")
        for ch in res["changes"]:
            print(f"  [{ch['start_s']:.2f}s] {ch['from_status']} -> {ch['to_status']} "
                  f"({ch.get('label_kind') or 'changed'}) | {ch['policy_text']!r}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
