#!/usr/bin/env python3
"""Map wide/padded 150-item audit entries to exact original chunk ranges (CPU/JSON only).

Produces an `exact_index.json` compatible with `bench_audit_150_mt.py --index <file>` (each row's
`relative_audio` points to an extracted exact chunk WAV), plus provenance sidecar `exact_map_details.json`,
`unmapped.json` (never guessed), and `summary.json` (independent-window counts).

Mapping rules (conservative, explicit provenance):
- disputed_manifest: copies the exact 9 s manifest WAV by manifest ID.
- review_clip (in `saved` of review manifest): matches `anchor_s` (log-line offset) to the merged chunk
  near it, cross-checked against `in N.Ns` logged duration when present (`end_delta <= 3 s`, duration
  delta <= 1 s when available).
- review_clip (in `targeted`): uses only explicit `X.Y-Z.W` chunk bounds written in its note/reason;
  wide targeted windows without explicit single-chunk bounds go to `unmapped.json`.
- live-review-20261227 manual windows (`<start>-<end>s.wav` in filename): expanded into the exact merged
  chunks whose centers fall inside that window (one row per exact chunk, unique `id` suffix).
- overlap_boundary: resolves `next` chunk (`cut_s` to `next_end_s`) from its overlap study JSON and
  deduplicates identical physical chunks across model folders into one row (`merged_from_ids` in details).

Uses 1 CPU thread and never loads Whisper/ONNX/llama-server.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import wave
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import replay_pipeline as rp  # noqa: E402
from bench_guard import check_benchmark_allowed  # noqa: E402

FNAME_RANGE_RE = re.compile(r"_(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s\.wav$", re.I)
TEXT_RANGE_RE = re.compile(r"\b(\d{2,5}\.\d{1,3})\s*-\s*(\d{2,5}\.\d{1,3})\b")
LOG_DUR_RE = re.compile(r"\bin (\d+(?:\.\d+)?)s\b")


def parse_logged_duration(lines) -> float | None:
    for line in lines or ():
        m = LOG_DUR_RE.search(str(line or ""))
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def match_chunk_for_anchor(chunks: list[dict], anchor_s: float,
                           logged_dur_s: float | None = None):
    """Return `(chunk, meta)` or `(None, meta)` for a log-line anchor offset."""
    cands = [c for c in chunks if -0.5 <= (float(anchor_s) - float(c["end_s"])) <= 5.0]
    if not cands:
        return None, {"reason": "no_merged_chunk_near_anchor", "anchor_s": anchor_s}
    def score(c):
        end_d = abs(float(anchor_s) - float(c["end_s"]))
        dur_d = abs(float(c["dur_s"]) - logged_dur_s) if logged_dur_s is not None else 0.0
        return end_d + 2.0 * dur_d, end_d
    best = min(cands, key=score)
    end_d = float(anchor_s) - float(best["end_s"])
    dur_d = (float(best["dur_s"]) - logged_dur_s) if logged_dur_s is not None else None
    meta = {
        "anchor_s": round(float(anchor_s), 3), "chunk_start_s": best["start_s"],
        "chunk_end_s": best["end_s"], "chunk_dur_s": best["dur_s"],
        "end_delta_s": round(end_d, 3),
        "dur_delta_s": None if dur_d is None else round(dur_d, 3),
    }
    if abs(end_d) > 3.0 or (dur_d is not None and abs(dur_d) > 1.0):
        meta["reason"] = "anchor_match_out_of_tolerance"
        return None, meta
    return best, meta


def chunks_in_window(chunks: list[dict], start_s: float, end_s: float) -> list[dict]:
    """Merged chunks whose temporal center lies inside `[start_s, end_s]`."""
    out = []
    for c in chunks:
        mid = 0.5 * (float(c["start_s"]) + float(c["end_s"]))
        if start_s <= mid <= end_s:
            out.append(c)
    return sorted(out, key=lambda c: c["start_s"])


def match_exact_range(chunks: list[dict], start_s: float, end_s: float, tol_s: float = 0.35):
    cands = [c for c in chunks
             if abs(float(c["start_s"]) - start_s) <= tol_s and abs(float(c["end_s"]) - end_s) <= tol_s]
    if not cands:
        return None
    return min(cands, key=lambda c: (abs(c["start_s"] - start_s) + abs(c["end_s"] - end_s)))


def _resolve_capture_dir(recordings_root: Path, path_like: str) -> Path | None:
    name = Path(str(path_like or "")).name
    cand = Path(recordings_root) / name
    if cand.is_dir():
        return cand.resolve()
    p = Path(str(path_like or ""))
    return p.resolve() if p.is_dir() else None


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate() or 16000)


def build_exact_index(recordings_root: Path, index_path: Path, manifest_path: Path, out_dir: Path,
                      *, extract_wavs: bool = True, collect_fn=None, merge_fn=None) -> dict:
    recordings_root = Path(recordings_root).resolve()
    out_dir = Path(out_dir).resolve()
    wav_dir = out_dir / "wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if extract_wavs:
        wav_dir.mkdir(parents=True, exist_ok=True)

    guard = check_benchmark_allowed(needs_gpu=False, cpu_threads=1)
    collect_fn = collect_fn or (lambda sd: rp.collect_raw_chunks(sd)[1])
    merge_fn = merge_fn or (lambda raw: rp.merge_raw_chunks(raw))

    _chunks_cache: dict[str, list[dict]] = {}

    def get_chunks(capture_dir: Path) -> list[dict]:
        key = str(capture_dir.resolve())
        if key not in _chunks_cache:
            raw = collect_fn(capture_dir.resolve())
            _chunks_cache[key] = list(merge_fn(raw))
        return _chunks_cache[key]

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    mclips = {c["id"]: c for c in manifest.get("clips", [])}
    items = json.loads(Path(index_path).read_text(encoding="utf-8"))

    # Load review manifests keyed by their group folder name (live3-review-..., etc.).
    review_manifests = {}
    for it in items:
        rel = str(it.get("relative_audio") or "")
        group_dir = Path(rel.replace("\\", "/")).parent.name
        if not group_dir or group_dir == "..":
            continue
        if group_dir in review_manifests:
            continue
        mp = recordings_root / group_dir / "manifest.json"
        if mp.is_file():
            try:
                review_manifests[group_dir] = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                pass

    study_cache = {}

    def get_study(study_root_name: str, model_dir: str):
        key = (study_root_name, model_dir)
        if key not in study_cache:
            sdir = recordings_root / study_root_name / model_dir
            files = sorted(sdir.glob("study_*.json"))
            data = json.loads(files[0].read_text(encoding="utf-8")) if files else {}
            by_num = {int(b["boundary"]): b for b in data.get("boundaries", []) if "boundary" in b}
            by_clip = {b["review_clip"]: b for b in data.get("boundaries", []) if b.get("review_clip")}
            study_cache[key] = (sdir, by_num, by_clip)
        return study_cache[key]

    rows = []
    details = {}
    unmapped = []
    method_counts = Counter()
    seen_ranges: dict[tuple, str] = {}
    range_rows_merged = 0

    def add_row(it, *, uid_id: str, wav_path: Path | None, rel_audio: str, duration_s: float,
                match_method: str, detail: dict, evidence_extra: str):
        nonlocal range_rows_merged
        ranges_key = detail.get("ranges")
        if ranges_key is not None and detail.get("capture"):
            rkey = (detail["capture"], tuple(tuple(int(x) for x in r) for r in ranges_key))
            if rkey in seen_ranges:
                range_rows_merged += 1
                details[seen_ranges[rkey]].setdefault("merged_from_ids", []).append(it.get("id"))
                return False
            seen_ranges[rkey] = f"{it.get('section', '')}::{uid_id}"
        row_id = uid_id
        sec = it.get("section", "")
        uid = f"{sec}::{row_id}"
        ev = (it.get("evidence") or "")
        if evidence_extra:
            ev = (ev + "\n" if ev else "") + evidence_extra
        row = {
            "section": sec,
            "group": it.get("group", ""),
            "id": row_id,
            "relative_audio": rel_audio,
            "clock": it.get("clock", ""),
            "duration_s": round(float(duration_s), 3),
            "flags": it.get("flags", ""),
            "existing_note_or_verdict": it.get("existing_note_or_verdict", ""),
            "question": it.get("question", ""),
            "evidence": ev,
            "status": it.get("status", ""),
        }
        rows.append(row)
        details[uid] = detail
        method_counts[match_method] += 1
        return True

    def extract_to_wav(capture_dir: Path, ranges, wav_name: str):
        audio = rp.read_absolute_ranges(capture_dir, ranges)
        # Deterministic filename from (capture, ranges): deduped re-extractions overwrite the same file.
        wav_path = wav_dir / _ranges_wav_name(capture_dir.name, ranges)
        if extract_wavs:
            rp.write_wav16(wav_path, audio)
        return wav_path, (len(audio) / 16000.0 if len(audio) else 0.0)

    for it in items:
        sec = it.get("section", "")
        uid_in = f"{sec}::{it.get('id')}"
        basename = Path(str(it.get("relative_audio") or "")).name

        if sec == "disputed_manifest":
            mc = mclips.get(it.get("id"))
            if not mc:
                unmapped.append({"uid": uid_in, "reason": "id_not_in_manifest"})
                continue
            src_wav = Path(manifest_path).resolve().parent / mc["wav"]
            if not src_wav.is_file():
                unmapped.append({"uid": uid_in, "reason": "manifest_wav_missing"})
                continue
            out_wav = wav_dir / f"manifest_{mc['id']}.wav"
            if extract_wavs:
                shutil.copyfile(src_wav, out_wav)
            dur = _wav_duration(src_wav) if extract_wavs else float(mc.get("dur_s") or 0)
            rel = f"wavs/{out_wav.name}" if extract_wavs else mc["wav"]
            extra = f"[exact_map] method=manifest_exact_wav; manifest={manifest_path.name}; ranges={mc.get('source_ranges')}"
            add_row(it, uid_id=it["id"], wav_path=out_wav, rel_audio=rel, duration_s=dur,
                    match_method="manifest_exact_wav",
                    detail={"match_method": "manifest_exact_wav", "source_ranges": mc.get("source_ranges"),
                            "manifest_clip": mc["id"]}, evidence_extra=extra)
            continue

        if sec == "review_clip":
            rel_norm = str(it.get("relative_audio") or "").replace("\\", "/")
            group_dir = Path(rel_norm).parent.name
            rm = review_manifests.get(group_dir)
            if rm is not None:
                cap_dir = _resolve_capture_dir(recordings_root, rm.get("session_dir", ""))
                saved = {e.get("file"): e for e in (rm.get("saved") or [])}
                targeted = {e.get("file"): e for e in (rm.get("targeted") or [])}
                if cap_dir is None:
                    unmapped.append({"uid": uid_in, "reason": "review_session_dir_missing"})
                    continue
                if basename in saved:
                    entry = saved[basename]
                    anchor = entry.get("anchor_s")
                    if anchor is None:
                        unmapped.append({"uid": uid_in, "reason": "saved_entry_missing_anchor"})
                        continue
                    chunks = get_chunks(cap_dir)
                    logged_dur = parse_logged_duration(entry.get("lines"))
                    c, meta = match_chunk_for_anchor(chunks, float(anchor), logged_dur)
                    if c is None:
                        unmapped.append({"uid": uid_in, "reason": meta.get("reason", "anchor_unmatched"),
                                         "detail": meta})
                        continue
                    wav_name = _safe_wav_name(uid_in, c)
                    wp, dur = extract_to_wav(cap_dir, c["ranges"], wav_name)
                    rel = f"wavs/{wp.name}"
                    extra = (f"[exact_map] method=log_anchor_chunk; capture={cap_dir.name}; "
                             f"exact_chunk={c['start_s']:.2f}-{c['end_s']:.2f}s (dur {c['dur_s']:.2f}s, "
                             f"logged {logged_dur}s, end_delta {meta['end_delta_s']}s); wide review WAV is context only")
                    meta.update({"match_method": "log_anchor_chunk", "capture": cap_dir.name,
                                 "ranges": [list(r) for r in c["ranges"]], "logged_dur_s": logged_dur})
                    add_row(it, uid_id=it["id"], wav_path=wp, rel_audio=rel, duration_s=dur,
                            match_method="log_anchor_chunk", detail=meta, evidence_extra=extra)
                    continue
                if basename in targeted:
                    entry = targeted[basename]
                    text = f"{entry.get('note', '')} {entry.get('reason', '')} {entry.get('lines', '')}"
                    m = TEXT_RANGE_RE.search(text)
                    if not m:
                        unmapped.append({"uid": uid_in, "reason": "wide_targeted_window_no_explicit_chunk_range"})
                        continue
                    s0, s1 = float(m.group(1)), float(m.group(2))
                    chunks = get_chunks(cap_dir)
                    c = match_exact_range(chunks, s0, s1)
                    if c is None:
                        unmapped.append({"uid": uid_in, "reason": "explicit_range_not_one_merged_chunk",
                                         "range": [s0, s1]})
                        continue
                    wav_name = _safe_wav_name(uid_in, c)
                    wp, dur = extract_to_wav(cap_dir, c["ranges"], wav_name)
                    rel = f"wavs/{wp.name}"
                    extra = (f"[exact_map] method=explicit_chunk_range; capture={cap_dir.name}; "
                             f"exact_chunk={c['start_s']:.2f}-{c['end_s']:.2f}s from target note bounds {s0}-{s1}")
                    add_row(it, uid_id=it["id"], wav_path=wp, rel_audio=rel, duration_s=dur,
                            match_method="explicit_chunk_range",
                            detail={"match_method": "explicit_chunk_range", "capture": cap_dir.name,
                                    "note_range": [s0, s1], "ranges": [list(r) for r in c["ranges"]]},
                            evidence_extra=extra)
                    continue
                unmapped.append({"uid": uid_in, "reason": "review_file_not_in_manifest_entries"})
                continue

            # Manual live-review windows (filename `<start>-<end>s.wav`): expand to exact subchunks.
            if group_dir == "live-review-20261227":
                m = FNAME_RANGE_RE.search(basename)
                cap_dir = recordings_root / "debug-live-20261227-1536"
                if not m or not cap_dir.is_dir():
                    unmapped.append({"uid": uid_in, "reason": "manual_window_offsets_or_session_missing"})
                    continue
                s0, s1 = float(m.group(1)), float(m.group(2))
                chunks = chunks_in_window(get_chunks(cap_dir), s0, s1)
                if not chunks:
                    unmapped.append({"uid": uid_in, "reason": "no_merged_chunks_in_manual_window"})
                    continue
                for sub_i, c in enumerate(chunks):
                    row_id = f"{it['id']}@{c['start_s']:.2f}-{c['end_s']:.2f}"
                    wav_name = _safe_wav_name(uid_in + f"#{sub_i}", c)
                    wp, dur = extract_to_wav(cap_dir, c["ranges"], wav_name)
                    rel = f"wavs/{wp.name}"
                    extra = (f"[exact_map] method=window_exact_subchunks[{sub_i + 1}/{len(chunks)}]; "
                             f"capture={cap_dir.name}; parent_window={s0}-{s1}s; "
                             f"exact_chunk={c['start_s']:.2f}-{c['end_s']:.2f}s; wide WAV was context only")
                    add_row(it, uid_id=row_id, wav_path=wp, rel_audio=rel, duration_s=dur,
                            match_method="window_exact_subchunks",
                            detail={"match_method": "window_exact_subchunks", "parent_id": it["id"],
                                    "parent_uid": uid_in, "capture": cap_dir.name,
                                    "window_range": [s0, s1], "sub_index": sub_i,
                                    "ranges": [list(r) for r in c["ranges"]]},
                            evidence_extra=extra)
                continue
            unmapped.append({"uid": uid_in, "reason": "unrecognized_review_group"})
            continue

        if sec == "overlap_boundary":
            parts = str(it.get("relative_audio") or "").replace("\\", "/").split("/")
            m = re.search(r"boundary-(\d+)-", basename)
            if len(parts) < 4 or not m:
                unmapped.append({"uid": uid_in, "reason": "overlap_path_parse_failed"})
                continue
            study_root_name, model_dir = parts[1], parts[2]
            bnum = int(m.group(1))
            _sdir, by_num, by_clip = get_study(study_root_name, model_dir)
            b = by_clip.get(basename) or by_num.get(bnum)
            if not b:
                unmapped.append({"uid": uid_in, "reason": "boundary_number_not_in_study_json"})
                continue
            cap_dir = _resolve_capture_dir(recordings_root, b.get("capture_dir", ""))
            if cap_dir is None:
                unmapped.append({"uid": uid_in, "reason": "overlap_capture_dir_missing"})
                continue
            s0, s1 = float(b["cut_s"]), float(b["next_end_s"])
            chunks = get_chunks(cap_dir)
            c = match_exact_range(chunks, s0, s1, tol_s=0.05)
            if c is not None:
                ranges = c["ranges"]
            else:
                ranges = [(int(round(s0 * 16000)), int(round(s1 * 16000)))]
            wp, dur = extract_to_wav(cap_dir, ranges, f"overlap_{bnum}_{int(round(s0))}.wav")
            rel = f"wavs/{wp.name}"
            extra = (f"[exact_map] method=overlap_next_exact_chunk; capture={cap_dir.name}; "
                     f"exact_next_chunk={s0:.2f}-{s1:.2f}s; deduplicated across model folders")
            add_row(it, uid_id=it["id"], wav_path=wp, rel_audio=rel, duration_s=dur,
                    match_method="overlap_next_exact_chunk",
                    detail={"match_method": "overlap_next_exact_chunk", "capture": cap_dir.name,
                            "ranges": [list(r) for r in ranges], "merged_from_ids": []},
                    evidence_extra=extra)
            continue

        unmapped.append({"uid": uid_in, "reason": "unknown_section"})

    (out_dir / "exact_index.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "exact_map_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "unmapped.json").write_text(
        json.dumps(unmapped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "source_index": str(index_path),
        "extracted_wavs": bool(extract_wavs),
        "input_items": len(items),
        "mapped_rows": len(rows),
        "independent_exact_chunks": len({r["relative_audio"] for r in rows}),
        "unmapped_items": len(unmapped),
        "overlap_rows_in_input": sum(1 for it in items if it.get("section") == "overlap_boundary"),
        "overlap_rows_mapped": sum(1 for r in rows if r["section"] == "overlap_boundary"),
        "same_range_rows_merged": range_rows_merged,
        "by_match_method": dict(method_counts),
        "by_unmapped_reason": dict(Counter(u["reason"] for u in unmapped)),
        "live_openDub_detected_during_mapping": bool(guard["live_detected"]),
        "scope_note": ("Each row is one exact original chunk (or 9 s manifest WAV), not a wide padded window. "
                       "Scored standalone by bench_audit_150_mt (policy + collapse_repeats, no cross-chunk "
                       "duplicate/overlap state); full sequence state is covered by replay_pipeline sequence."),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _ranges_wav_name(capture_name: str, ranges) -> str:
    import hashlib
    flat = tuple((int(a), int(b)) for a, b in ranges)
    h = hashlib.sha1(f"{capture_name}:{flat}".encode("utf-8")).hexdigest()[:10]
    s = min(a for a, _b in flat) // 1600
    e = max(b for _a, b in flat) // 1600
    return f"chunk_{s}_{e}_{h}.wav"


def _safe_wav_name(uid: str, c: dict) -> str:
    import hashlib
    h = hashlib.sha1(uid.encode("utf-8")).hexdigest()[:8]
    s = int(round(float(c["start_s"]) * 100))
    e = int(round(float(c["end_s"]) * 100))
    return f"chunk_{s}_{e}_{h}.wav"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings-root", type=Path, required=True,
                    help="recordings directory containing review folders and debug-live* captures")
    ap.add_argument("--index", type=Path, default=None, help="default: <recordings>/human-audit-20261228/review_index.json")
    ap.add_argument("--manifest", type=Path, default=None, help="default: <recordings>/refinement-bench-20261227/manifest.json")
    ap.add_argument("--out", type=Path, required=True, help="output directory for exact_index.json + exact WAVs")
    ap.add_argument("--no-extract", action="store_true", help="mapping metadata only (do not slice/write WAVs)")
    args = ap.parse_args(argv)
    rec = args.recordings_root.resolve()
    index = args.index.resolve() if args.index else rec / "human-audit-20261228" / "review_index.json"
    manifest = args.manifest.resolve() if args.manifest else rec / "refinement-bench-20261227" / "manifest.json"
    summary = build_exact_index(rec, index, manifest, args.out.resolve(),
                                extract_wavs=not args.no_extract)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
