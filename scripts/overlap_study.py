#!/usr/bin/env python3
"""Offline deterministic overlap-benefit study on saved capture_stream sessions.

For every max-cut boundary between consecutive merged chunks:
  * decode the previous chunk deterministically (policy decode_temperature=0.0)
  * decode the next chunk with preceding-overlap lengths 0 / 0.3 / 0.5 s (configurable)
  * build a wide-context reference decode using a generous preceding overlap
  * strip expected repeated overlap prefixes, score boundary text against the reference,
    and save one context WAV for every boundary whose variants differ from the reference.

No workstation-specific paths or defaults are stored here; all paths are CLI arguments.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from replay_capture import load_segments  # noqa: E402
from replay_pipeline import (  # noqa: E402
    SAMPLE_RATE, _tokens, collect_raw_chunks, merge_raw_chunks,
    read_absolute_ranges, token_scores, write_wav16,
)
from text_guard import collapse_repeats, strip_overlap_prefix  # noqa: E402
from transcribe_policy import (  # noqa: E402
    WhisperPolicy, get_whisper_policy, transcribe_with_policy,
)


def boundaries_from_chunks(capture_dir: str, chunks: list[dict], *,
                           min_chunk_s: float = 2.0, min_rms: float = 0.003,
                           max_gap_s: float = 0.05) -> list[dict]:
    """Candidate max-cut boundaries between consecutive merged chunks."""
    out = []
    for i in range(len(chunks) - 1):
        prev, nxt = chunks[i], chunks[i + 1]
        if not prev.get("max_cut"):
            continue
        if float(prev.get("dur_s", 0.0)) < min_chunk_s or float(nxt.get("dur_s", 0.0)) < min_chunk_s:
            continue
        if float(prev.get("rms", 0.0)) < min_rms or float(nxt.get("rms", 0.0)) < min_rms:
            continue
        gap = float(nxt["start_s"]) - float(prev["end_s"])
        if abs(gap) > max_gap_s:
            continue
        out.append({
            "capture_dir": capture_dir,
            "boundary_index": i,
            "prev_start_s": prev["start_s"], "prev_end_s": prev["end_s"],
            "next_start_s": nxt["start_s"], "next_end_s": nxt["end_s"],
            "cut_s": prev["end_s"], "gap_s": round(gap, 4),
            "prev_dur_s": prev["dur_s"], "next_dur_s": nxt["dur_s"],
            "prev_ranges": [list(r) for r in prev["ranges"]],
            "next_ranges": [list(r) for r in nxt["ranges"]],
            "prev_rms": prev.get("rms"), "next_rms": nxt.get("rms"),
        })
    return out


def select_boundaries(items: list[dict], n: int) -> list[dict]:
    ordered = sorted(items, key=lambda b: (b["capture_dir"], float(b["cut_s"])))
    if n <= 0 or len(ordered) <= n:
        return ordered
    return [ordered[min(len(ordered) - 1, int((i + 0.5) * len(ordered) / n))] for i in range(n)]


def _norm(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def trim_overlap_text(prev_text: str, raw_text: str, overlap_s: float,
                      refined: bool = False) -> tuple[str, int, str]:
    """Apply collapse + overlap-prefix stripping like the live sequence path."""
    txt = (raw_text or "").strip()
    nrep = 0
    if txt:
        txt, nrep = collapse_repeats(txt, refined=refined)
    removed = ""
    if overlap_s > 0 and prev_text and txt:
        txt, removed = strip_overlap_prefix(prev_text, txt)
    return txt.strip(), nrep, removed


def leading_recall(ref: str, hyp: str, n: int = 3) -> float:
    r = _tokens(ref)
    h = set(_tokens(hyp))
    if not r:
        return 0.0
    head = r[:n]
    return sum(1 for t in head if t in h) / float(len(head))


def score_boundary_text(ref: str, hyp: str) -> dict:
    sc = token_scores(ref, hyp)
    sc["leading_recall"] = round(leading_recall(ref, hyp), 4)
    sc["exact"] = bool(_norm(ref) and _norm(ref) == _norm(hyp))
    return sc


def _load_model(model: str, device: str, compute_type: str, cpu_threads: int = 4):
    from faster_whisper import WhisperModel
    kw = {}
    if device == "cpu" and cpu_threads:
        kw["cpu_threads"] = int(cpu_threads)
    from bench_guard import enforce_benchmark_allowed
    enforce_benchmark_allowed(needs_gpu=(str(device).lower() == "cuda"),
                              cpu_threads=1 if str(device).lower() == "cuda" else 4)
    return WhisperModel(model, device=device, compute_type=compute_type, **kw)


def _clock_for(capture_dir: str, cut_s: float) -> str:
    try:
        session, _ = load_segments(Path(capture_dir))
        ep = float(session.get("started_epoch", 0.0)) + float(cut_s)
        return datetime.fromtimestamp(ep).strftime("%H:%M:%S")
    except Exception:
        return ""


def run_study(capture_dirs: list[str], *, model: str, device: str, compute_type: str,
              out_path: str, review_dir: str = "", max_seconds: float | None = None,
              boundaries: int = 8, overlaps: tuple[float, ...] = (0.0, 0.3, 0.5),
              wide_overlap: float = 1.5, policy_id: str = "B4",
              reference_model: str = "", task: str = "translate", language: str = "ar",
              cpu_threads: int = 4, save_clips: bool = True) -> dict:
    all_candidates: list[dict] = []
    capture_meta = []
    for cd in capture_dirs:
        sd = Path(cd).resolve()
        session, raw, meta = collect_raw_chunks(sd, max_seconds=max_seconds)
        merged = merge_raw_chunks(raw)
        cand = boundaries_from_chunks(str(sd), merged)
        all_candidates.extend(cand)
        capture_meta.append({
            "capture_dir": str(sd), "captured_s": meta["total_s"],
            "chunks": len(merged), "candidates": len(cand),
            "started_at": session.get("started_at"),
        })
    selected = select_boundaries(all_candidates, int(boundaries))
    base_policy = get_whisper_policy(policy_id)
    refined_rep = bool(getattr(base_policy, "repetition_refinement", False))
    det_policy = replace(base_policy, decode_temperature=0.0)
    ref_policy = replace(base_policy, decode_temperature=0.0, confidence_gate=False,
                         min_speech_s=0.0, emit_guard_logs=False)
    ref_model = reference_model or model
    wm = _load_model(model, device, compute_type, cpu_threads)
    ref_wm = wm if ref_model == model else _load_model(ref_model, device, compute_type, cpu_threads)
    reviewed_dir = Path(review_dir).resolve() if review_dir else None
    if save_clips and reviewed_dir is not None:
        reviewed_dir.mkdir(parents=True, exist_ok=True)
    overlap_list = [float(x) for x in overlaps]
    records, skipped = [], []
    try:
        for idx, b in enumerate(selected, 1):
            sd = Path(b["capture_dir"])
            prev_audio = read_absolute_ranges(sd, [tuple(r) for r in b["prev_ranges"]])
            next_audio = read_absolute_ranges(sd, [tuple(r) for r in b["next_ranges"]])
            if len(prev_audio) == 0 or len(next_audio) == 0:
                skipped.append({"boundary": idx, "reason": "empty_audio", **b})
                continue
            prev_res = transcribe_with_policy(
                wm, prev_audio, task=task, language=language, model_name=model,
                policy=det_policy, base_audio=prev_audio)
            prev_text = (collapse_repeats(prev_res.text, refined=refined_rep)[0]
                         if prev_res.text else "")
            if not prev_text:
                skipped.append({"boundary": idx, "reason": "prev_empty", **b})
                continue
            # Wide-context reference (same deterministic decode, generous preceding audio, no gate).
            win_n = int(round(max(0.0, wide_overlap) * SAMPLE_RATE))
            wide_tail = prev_audio[-win_n:] if win_n > 0 else np.zeros(0, dtype=np.float32)
            wide_audio = np.concatenate([wide_tail, next_audio]) if len(wide_tail) else next_audio
            t_ref = time.time()
            ref_res = transcribe_with_policy(
                ref_wm, wide_audio, task=task, language=language, model_name=ref_model,
                policy=ref_policy, base_audio=next_audio)
            ref_elapsed = time.time() - t_ref
            ref_text, ref_nrep, ref_removed = trim_overlap_text(
                prev_text, ref_res.text, wide_overlap, refined=refined_rep)
            if not ref_text and ref_res.text:
                ref_text = ref_res.text.strip()
            if not ref_text:
                skipped.append({"boundary": idx, "reason": "ref_empty", **b})
                continue

            variants = []
            for ov in overlap_list:
                pn = int(round(max(0.0, ov) * SAMPLE_RATE))
                tail = prev_audio[-pn:] if pn > 0 else np.zeros(0, dtype=np.float32)
                audio = np.concatenate([tail, next_audio]) if len(tail) else next_audio
                t0 = time.time()
                res = transcribe_with_policy(
                    wm, audio, task=task, language=language, model_name=model,
                    policy=det_policy, base_audio=next_audio)
                elapsed = time.time() - t0
                text, nrep, removed = trim_overlap_text(prev_text, res.text, ov, refined=refined_rep)
                sc = score_boundary_text(ref_text, text)
                variants.append({
                    "overlap_s": ov, "text": text, "raw_text": res.text,
                    "score": sc, "removed_overlap": removed, "collapsed": nrep,
                    "retry_used": res.retry_used, "retry_rejected_reason": res.retry_rejected_reason,
                    "skipped_low_speech": res.skipped_low_speech,
                    "dropped_segments": res.dropped_segments,
                    "elapsed_s": round(elapsed, 4),
                })
            texts_norm = {_norm(v["text"]) for v in variants} | {_norm(ref_text)}
            mismatch = len(texts_norm) > 1
            clip_name = ""
            if mismatch and save_clips and reviewed_dir is not None:
                clock = _clock_for(b["capture_dir"], float(b["cut_s"]))
                stamp = clock or f"{float(b['cut_s']):.1f}s"
                stem = f"boundary-{idx:02d}-{Path(b['capture_dir']).name}-{stamp}"
                stem = stem.replace(":", "-")
                clip_path = reviewed_dir / f"{stem}.wav"
                write_wav16(clip_path, wide_audio)
                clip_name = clip_path.name
            records.append({
                "boundary": idx, "capture_dir": b["capture_dir"],
                "clock": _clock_for(b["capture_dir"], float(b["cut_s"])),
                "cut_s": b["cut_s"], "prev_start_s": b["prev_start_s"], "next_end_s": b["next_end_s"],
                "prev_text": prev_text, "reference_text": ref_text,
                "reference_elapsed_s": round(ref_elapsed, 4),
                "reference_collapsed": ref_nrep, "reference_removed_overlap": ref_removed,
                "variants": variants, "mismatch": mismatch, "review_clip": clip_name,
            })
    finally:
        if ref_wm is not wm:
            del ref_wm
        del wm

    summary_by_overlap = {}
    for ov in overlap_list:
        rows = []
        for r in records:
            v = next((x for x in r["variants"] if x["overlap_s"] == ov), None)
            if v is not None:
                rows.append(v)
        n = len(rows)
        base_by_boundary = {}
        if ov > 0:
            for r, base_v in ((r, next((x for x in r["variants"] if x["overlap_s"] == overlap_list[0]), None))
                              for r in records):
                if base_v is None:
                    continue
                cur = next((x for x in r["variants"] if x["overlap_s"] == ov), None)
                if cur is None:
                    continue
                base_by_boundary[r["boundary"]] = cur["score"]["f1"] - base_v["score"]["f1"]
        improved = sum(1 for d in base_by_boundary.values() if d > 0.01)
        worse = sum(1 for d in base_by_boundary.values() if d < -0.01)
        tied = sum(1 for d in base_by_boundary.values() if abs(d) <= 0.01)
        summary_by_overlap[str(ov)] = {
            "boundaries": n,
            "mean_f1": round(sum(v["score"]["f1"] for v in rows) / n, 4) if n else None,
            "mean_recall": round(sum(v["score"]["recall"] for v in rows) / n, 4) if n else None,
            "mean_precision": round(sum(v["score"]["precision"] for v in rows) / n, 4) if n else None,
            "mean_leading_recall": round(sum(v["score"]["leading_recall"] for v in rows) / n, 4) if n else None,
            "exact_matches": sum(1 for v in rows if v["score"]["exact"]),
            "empty": sum(1 for v in rows if not v["text"].strip()),
            "retry_used": sum(1 for v in rows if v["retry_used"]),
            "skipped_low_speech": sum(1 for v in rows if v["skipped_low_speech"]),
            "mean_elapsed_s": round(sum(v["elapsed_s"] for v in rows) / n, 4) if n else None,
            "vs_baseline_f1_improved": improved,
            "vs_baseline_f1_worse": worse,
            "vs_baseline_f1_tied": tied,
        }
    payload = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": policy_id, "deterministic_decode": True,
        "model": model, "reference_model": ref_model,
        "device": device, "compute_type": compute_type,
        "task": task, "language": language,
        "captures": capture_meta, "candidate_boundaries": len(all_candidates),
        "requested_boundaries": boundaries, "analyzed_boundaries": len(records),
        "wide_overlap_s": wide_overlap, "overlaps_s": overlap_list,
        "summary": summary_by_overlap,
        "skipped": skipped,
        "boundaries": records,
    }
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture-dir", action="append", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference-model", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--policy", default="B4")
    ap.add_argument("--task", default="translate")
    ap.add_argument("--language", default="ar")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--boundaries", type=int, default=8)
    ap.add_argument("--overlaps", default="0,0.2,0.3,0.5")
    ap.add_argument("--wide-overlap", type=float, default=1.5)
    ap.add_argument("--review-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--no-save-clips", action="store_true")
    args = ap.parse_args(argv)
    overlaps = tuple(float(x) for x in args.overlaps.split(",") if x.strip())
    payload = run_study(
        args.capture_dir, model=args.model, device=args.device,
        compute_type=args.compute_type, out_path=args.out,
        review_dir=args.review_dir, max_seconds=args.max_seconds,
        boundaries=args.boundaries, overlaps=overlaps, wide_overlap=args.wide_overlap,
        policy_id=args.policy, reference_model=args.reference_model,
        task=args.task, language=args.language, cpu_threads=args.cpu_threads,
        save_clips=not args.no_save_clips,
    )
    print(json.dumps({"out": str(Path(args.out).resolve()),
                      "analyzed_boundaries": payload["analyzed_boundaries"],
                      "candidate_boundaries": payload["candidate_boundaries"],
                      "summary": payload["summary"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
