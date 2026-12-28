#!/usr/bin/env python3
"""Batch runner for the deterministic overlap study (default: 30-minute slices).

Runs `overlap_study.run_study` over one or more capture sessions, writes per-capture JSON,
clips for mismatching boundaries, a combined `summary.json`, and a readable `report.md`.
All paths and model/device choices are CLI arguments; no workstation defaults are embedded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from overlap_study import run_study  # noqa: E402

_MEAN_KEYS = ("mean_f1", "mean_recall", "mean_precision", "mean_leading_recall", "mean_elapsed_s")


def combine_summaries(payloads: list[dict], overlaps: list[float]) -> dict:
    """Weighted aggregate of per-capture summaries by analyzed boundary count."""
    combined = {}
    for ov in overlaps:
        key = str(ov)
        parts = []
        for p in payloads:
            s = (p.get("summary") or {}).get(key)
            if not s:
                continue
            parts.append(s)
        total_n = sum(int(s.get("boundaries", 0)) for s in parts)
        row = {"boundaries": total_n,
               "empty": sum(int(s.get("empty", 0)) for s in parts),
               "retry_used": sum(int(s.get("retry_used", 0)) for s in parts),
               "skipped_low_speech": sum(int(s.get("skipped_low_speech", 0)) for s in parts),
               "exact_matches": sum(int(s.get("exact_matches", 0)) for s in parts),
               "vs_baseline_f1_improved": sum(int(s.get("vs_baseline_f1_improved", 0)) for s in parts),
               "vs_baseline_f1_worse": sum(int(s.get("vs_baseline_f1_worse", 0)) for s in parts),
               "vs_baseline_f1_tied": sum(int(s.get("vs_baseline_f1_tied", 0)) for s in parts)}
        for k in _MEAN_KEYS:
            if total_n and any(s.get(k) is not None for s in parts):
                vals = [(float(s[k]), int(s.get("boundaries", 0))) for s in parts if s.get(k) is not None]
                row[k] = round(sum(v * n for v, n in vals) / sum(n for _, n in vals), 4)
            else:
                row[k] = None
        combined[key] = row
    return combined


def format_report(payloads: list[dict], combined: dict, meta: dict) -> str:
    lines = [
        "# Overlap study batch report",
        "",
        f"- Created: {meta['created_utc']}",
        f"- Model: `{meta['model']}` ({meta['device']}, `{meta['compute_type']}`), deterministic decode: {meta['deterministic']}",
        f"- Policy: `{meta['policy']}`, wide-context overlap: {meta['wide_overlap_s']} s, per-capture slice: {meta['minutes']} min, "
        f"boundaries/capture: {meta['boundaries']}",
        f"- Captures: {len(payloads)}; analyzed boundaries: {meta['analyzed_boundaries']}",
        "",
        "## Combined metrics",
        "",
        "| Overlap (s) | Boundaries | Mean F1 | Recall | Precision | Leading recall | Exact | Empty | Retries | s/clip | vs 0 s better/worse/tied |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for key, r in combined.items():
        fmt = lambda k: "—" if r.get(k) is None else f"{r[k]:.4f}"
        lines.append(
            f"| {key} | {r['boundaries']} | {fmt('mean_f1')} | {fmt('mean_recall')} | "
            f"{fmt('mean_precision')} | {fmt('mean_leading_recall')} | {r['exact_matches']}/{r['boundaries']} | "
            f"{r['empty']} | {r['retry_used']} | {fmt('mean_elapsed_s')} | "
            f"{r['vs_baseline_f1_improved']}/{r['vs_baseline_f1_worse']}/{r['vs_baseline_f1_tied']} |"
        )
    lines += ["", "## Per-capture summaries", ""]
    for p in payloads:
        names = ", ".join(Path(c["capture_dir"]).name for c in p.get("captures", []))
        lines.append(f"### `{names}`")
        lines.append("")
        lines.append(f"- Candidate max-cut boundaries: {p.get('candidate_boundaries')}; analyzed: {p.get('analyzed_boundaries')}; "
                     f"skipped: {len(p.get('skipped', []))}; result JSON: `{p.get('_out_name', '')}`")
        for key, r in (p.get("summary") or {}).items():
            lines.append(f"  - {key} s: F1 {r.get('mean_f1')}, recall {r.get('mean_recall')}, "
                         f"leading {r.get('mean_leading_recall')}, s/clip {r.get('mean_elapsed_s')}, "
                         f"better/worse/tied {r.get('vs_baseline_f1_improved')}/{r.get('vs_baseline_f1_worse')}/{r.get('vs_baseline_f1_tied')}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture-dir", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--policy", default="B4")
    ap.add_argument("--reference-model", default="")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--boundaries", type=int, default=30)
    ap.add_argument("--overlaps", default="0,0.2,0.3,0.5")
    ap.add_argument("--wide-overlap", type=float, default=1.5)
    ap.add_argument("--task", default="translate")
    ap.add_argument("--language", default="ar")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--no-save-clips", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse existing per-capture JSON when present")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    overlaps = [float(x) for x in args.overlaps.split(",") if x.strip()]
    max_seconds = float(args.minutes) * 60.0 if args.minutes and args.minutes > 0 else None
    payloads = []
    started = time.time()
    for cd in args.capture_dir:
        cap = Path(cd).resolve()
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in cap.name)
        out_json = out_dir / f"study_{safe}_{args.model}_{args.device}_{args.compute_type}.json"
        if args.resume and out_json.is_file():
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            print(f"[resume] {cap.name}: {out_json.name}", flush=True)
        else:
            t0 = time.time()
            print(f"[run] {cap.name}: up to {args.minutes:g} min, {args.boundaries} boundaries, "
                  f"overlaps={overlaps}", flush=True)
            payload = run_study(
                [str(cap)], model=args.model, device=args.device, compute_type=args.compute_type,
                out_path=str(out_json), review_dir=str(out_dir / f"clips_{safe}"),
                max_seconds=max_seconds, boundaries=args.boundaries, overlaps=tuple(overlaps),
                wide_overlap=args.wide_overlap, policy_id=args.policy,
                reference_model=args.reference_model, task=args.task, language=args.language,
                cpu_threads=args.cpu_threads, save_clips=not args.no_save_clips,
            )
            print(f"[done] {cap.name}: {payload.get('analyzed_boundaries')}/{payload.get('candidate_boundaries')} "
                  f"candidate boundaries analyzed in {time.time() - t0:.1f}s", flush=True)
        payload["_out_name"] = out_json.name
        payloads.append(payload)

    combined = combine_summaries(payloads, overlaps)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    analyzed = sum(int(p.get("analyzed_boundaries", 0)) for p in payloads)
    meta = {
        "created_utc": created, "model": args.model, "device": args.device,
        "compute_type": args.compute_type, "deterministic": True, "policy": args.policy,
        "wide_overlap_s": args.wide_overlap, "minutes": args.minutes,
        "boundaries": args.boundaries, "analyzed_boundaries": analyzed,
        "overlaps_s": overlaps, "captures": [str(Path(c).resolve()) for c in args.capture_dir],
        "elapsed_s": round(time.time() - started, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "summary": combined, "runs": [p["_out_name"] for p in payloads]},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(format_report(payloads, combined, meta), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "summary": combined, "elapsed_s": meta["elapsed_s"]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
