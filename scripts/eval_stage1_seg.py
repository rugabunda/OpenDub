#!/usr/bin/env python3
"""Offline Stage 1 evaluation: quiet speech recall, negatives, onset delay, transcript F1.

Runs the real speech-guided `_VadChunker` + FireRed speech-timing stream against a labeled
clip manifest, attenuating each speech clip to -52..-55 dBFS active RMS.  Optional Whisper
comparison transcribes emitted segments for clean vs attenuated clips with the active B8
policy and compares token F1 to the manifest reference and clean-control transcript.

Usage (paths are arguments; no workstation defaults are stored in the repo):
  python scripts/eval_stage1_seg.py --manifest <manifest.json> --fireder-model <model.onnx>
      --cmvn <cmvn.ark> --out-dir <dir> [--whisper-model medium --whisper-limit 20]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from audio_level import active_rms  # noqa: E402
from chunker import _VadChunker, chunk_ramp_limits  # noqa: E402
from music_gate import (  # noqa: E402
    WindowMusicGate, MusicGateStream, SPEECH_GUIDE_WINDOW_S, SPEECH_GUIDE_HOP_S,
)
from speech_guide import SpeechGuide  # noqa: E402

SAMPLE_RATE = 16000
BLOCK = 320
QUIET_TARGETS_DB = (-52.0, -53.0, -54.0, -55.0)
DEFAULT_NEGATIVE_LABELS = ("non_speech", "singing_chant", "music_only", "unknown_non_speech")


def load_wav_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    try:
        from scipy.signal import resample_poly
    except Exception:
        resample_poly = None
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if int(sr) != SAMPLE_RATE:
        if resample_poly is None:
            raise RuntimeError(f"cannot resample {path} from {sr} to {SAMPLE_RATE}")
        g = math.gcd(int(sr), SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return x


def make_quiet(x: np.ndarray, target_db: float) -> np.ndarray:
    r = active_rms(x, SAMPLE_RATE)
    if r <= 1e-8:
        return x.copy()
    gain = (10.0 ** (target_db / 20.0)) / r
    return (x * np.float32(gain)).astype(np.float32)


def run_segmenter(gate, audio: np.ndarray, *, use_guide: bool, threshold: float,
                  silence: float, maxseg: float, ramp_up: bool, pad_s: float = 2.5,
                  stats_out: dict | None = None):
    guide = SpeechGuide() if use_guide else None
    stream = (MusicGateStream(gate, window_s=SPEECH_GUIDE_WINDOW_S, hop_s=SPEECH_GUIDE_HOP_S,
                              analyze_decision=False) if use_guide else None)
    emitted = []

    def emit(seg, max_cut, meta=None):
        emitted.append({"seg": np.asarray(seg, dtype=np.float32), "max_cut": bool(max_cut),
                        "meta": dict(meta or {})})

    ch = _VadChunker(float(threshold), float(silence), float(maxseg), 0.8, lambda _v: None, emit,
                     ramp=(chunk_ramp_limits(maxseg, silence) if ramp_up else ()),
                     speech_guide=guide)
    pad = np.zeros(int(round(pad_s * SAMPLE_RATE)), dtype=np.float32)
    sig = np.concatenate([audio.astype(np.float32), pad])
    rem = len(sig) % BLOCK
    if rem:
        sig = np.concatenate([sig, np.zeros(BLOCK - rem, dtype=np.float32)])
    pos = 0
    for i in range(0, len(sig), BLOCK):
        blk = sig[i:i + BLOCK]
        pos += len(blk)
        if use_guide:
            def cb(abs0, probs):
                if abs0 is not None:
                    guide.publish(abs0, probs)
            stream.feed(blk, frame_cb=cb, abs_end=pos)
        ch.push(blk, abs_end=pos)
    if stats_out is not None and guide is not None:
        stats_out.update(guide.stats(0, pos))
    return emitted


def coverage_intervals(items, max_len: int):
    spans = []
    for it in items:
        m = it.get("meta") or it
        a = max(0, int(m.get("start_sample", 0)))
        b = min(int(max_len), int(m.get("end_sample", 0)))
        if b > a:
            spans.append((a, b))
    if not spans:
        return 0.0
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    covered = sum(b - a for a, b in merged)
    return covered / float(max(1, max_len))


def speech_active_mask(x: np.ndarray) -> np.ndarray:
    """Energy-based active-speech sample mask from the clean reference audio (excludes leading/trailing silence)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=bool)
    m = (n // BLOCK) * BLOCK
    if m == 0:
        return np.abs(x) > 1e-4
    rms = np.sqrt(np.mean(x[:m].reshape(-1, BLOCK).astype(np.float64) ** 2, axis=1))
    peak = float(np.percentile(rms, 95)) if rms.size else 0.0
    thr = max(10.0 ** (-60.0 / 20.0), 0.04 * peak)
    block_active = rms >= thr
    mask = np.zeros(n, dtype=bool)
    mask[:m] = np.repeat(block_active, BLOCK)
    if n > m:
        mask[m:] = bool(np.sqrt(np.mean(x[m:].astype(np.float64) ** 2)) >= thr)
    return mask


def active_speech_coverage(items, mask: np.ndarray) -> float:
    total = int(np.count_nonzero(mask))
    if total <= 0:
        return 0.0
    covered = np.zeros(len(mask), dtype=bool)
    for it in items:
        m = it.get("meta") or it
        a = max(0, int(m.get("start_sample", 0)))
        b = min(len(mask), int(m.get("end_sample", 0)))
        if b > a:
            covered[a:b] = True
    return float(np.count_nonzero(covered & mask)) / float(total)


def emitted_audio(emitted, max_len: int) -> np.ndarray:
    """Concatenate emitted segment audio clipped to the clip range (drop trailing pad)."""
    parts = []
    for it in emitted:
        m = it.get("meta") or it
        a = max(0, int(m.get("start_sample", 0)))
        b = min(int(max_len), int(m.get("end_sample", 0)))
        seg = it["seg"]
        if b > a:
            # segment samples correspond to [end-len, end)
            rel0 = a - (int(m.get("end_sample", 0)) - len(seg))
            if rel0 < 0:
                a -= rel0
                rel0 = 0
            parts.append(seg[rel0:rel0 + (b - a)])
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def token_f1(ref: str, hyp: str) -> float:
    try:
        from replay_pipeline import token_scores
        return float(token_scores(ref or "", hyp or "")["f1"])
    except Exception:
        import re
        rt = re.findall(r"\w+", (ref or "").lower(), flags=re.UNICODE)
        ht = re.findall(r"\w+", (hyp or "").lower(), flags=re.UNICODE)
        if not rt or not ht:
            return 0.0
        rc, hc = Counter(rt), Counter(ht)
        ov = sum((rc & hc).values())
        p = ov / len(ht)
        r = ov / len(rt)
        return round(2 * p * r / (p + r), 4) if (p + r) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fireder-model", required=True)
    ap.add_argument("--cmvn", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.003)
    ap.add_argument("--silence", type=float, default=2.0)
    ap.add_argument("--maxseg", type=float, default=12.0)
    ap.add_argument("--no-ramp", action="store_true")
    ap.add_argument("--negative-labels", default=",".join(DEFAULT_NEGATIVE_LABELS))
    ap.add_argument("--special", action="append", default=[],
                    help="extra negative clip spec path::label (repeatable)")
    ap.add_argument("--whisper-model", default="")
    ap.add_argument("--whisper-device", default="cuda")
    ap.add_argument("--whisper-compute", default="float16")
    ap.add_argument("--whisper-limit", type=int, default=20)
    ap.add_argument("--language", default="")
    ap.add_argument("--bench-live-cpu-ok", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest).resolve()
    clips_root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = list(manifest.get("clips") or [])
    if not clips:
        raise SystemExit("manifest has no clips")
    neg_labels = {s.strip() for s in str(args.negative_labels).split(",") if s.strip()}

    from bench_guard import enforce_benchmark_allowed
    enforce_benchmark_allowed(needs_gpu=bool(args.whisper_model and args.whisper_device == "cuda"),
                              cpu_threads=1, allow_live_cpu=bool(args.bench_live_cpu_ok))
    gate = WindowMusicGate(args.fireder_model, args.cmvn, threads=1)
    ramp_up = not args.no_ramp

    rows = []
    t0 = time.time()
    speech_clips = [c for c in clips if str(c.get("label")) == "speech" and str(c.get("reference") or "").strip()]
    neg_clips = [c for c in clips if str(c.get("label")) in neg_labels]
    for c in speech_clips:
        wav = clips_root / str(c.get("wav") or "")
        x = load_wav_16k(wav)
        target_db = QUIET_TARGETS_DB[len(rows) % len(QUIET_TARGETS_DB)]
        q = make_quiet(x, target_db)
        cg_stats, qg_stats = {}, {}
        clean_guided = run_segmenter(gate, x, use_guide=True, threshold=args.threshold,
                                     silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up,
                                     stats_out=cg_stats)
        quiet_guided = run_segmenter(gate, q, use_guide=True, threshold=args.threshold,
                                     silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up,
                                     stats_out=qg_stats)
        quiet_legacy = run_segmenter(gate, q, use_guide=False, threshold=args.threshold,
                                     silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        n = len(x)
        rec_cg = coverage_intervals(clean_guided, n)
        rec_qg = coverage_intervals(quiet_guided, n)
        rec_ql = coverage_intervals(quiet_legacy, n)
        mask = speech_active_mask(x)
        srec_cg = active_speech_coverage(clean_guided, mask)
        srec_qg = active_speech_coverage(quiet_guided, mask)
        srec_ql = active_speech_coverage(quiet_legacy, mask)
        first = lambda ev: (int(ev[0]["meta"].get("start_sample", 0)) / SAMPLE_RATE) if ev else None
        onset_cg, onset_qg = first(clean_guided), first(quiet_guided)
        onset_delay = None
        if onset_cg is not None and onset_qg is not None:
            onset_delay = max(0.0, onset_qg - onset_cg)
        rows.append({
            "id": c.get("id"), "split": c.get("split"), "dur_s": round(n / SAMPLE_RATE, 3),
            "quiet_target_db": target_db,
            "quiet_active_db": round(20 * math.log10(max(active_rms(q, SAMPLE_RATE), 1e-9)), 2),
            "clean_guided_recall": round(rec_cg, 4),
            "quiet_guided_recall": round(rec_qg, 4),
            "quiet_legacy_recall": round(rec_ql, 4),
            "clean_guided_speech_recall": round(srec_cg, 4),
            "quiet_guided_speech_recall": round(srec_qg, 4),
            "quiet_legacy_speech_recall": round(srec_ql, 4),
            "clean_guided_chunks": len(clean_guided),
            "quiet_guided_chunks": len(quiet_guided),
            "quiet_legacy_chunks": len(quiet_legacy),
            "onset_clean_s": round(onset_cg, 3) if onset_cg is not None else None,
            "onset_quiet_s": round(onset_qg, 3) if onset_qg is not None else None,
            "onset_delay_s": round(onset_delay, 3) if onset_delay is not None else None,
            "clean_guide_speech_frac": cg_stats.get("speech_frac"),
            "clean_guide_speech_mean": cg_stats.get("speech_mean"),
            "clean_guide_music_frac": cg_stats.get("music_frac"),
            "quiet_guide_speech_frac": qg_stats.get("speech_frac"),
            "quiet_guide_music_frac": qg_stats.get("music_frac"),
            "reference": c.get("reference") or "",
            "_clean_segs": clean_guided, "_quiet_segs": quiet_guided,
        })

    neg_rows = []
    for c in neg_clips:
        wav = clips_root / str(c.get("wav") or "")
        if not wav.is_file():
            continue
        x = load_wav_16k(wav)
        n = len(x)
        lg = run_segmenter(gate, x, use_guide=False, threshold=args.threshold,
                           silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        gd = run_segmenter(gate, x, use_guide=True, threshold=args.threshold,
                           silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        qx = make_quiet(x, -55.0)
        qlg = run_segmenter(gate, qx, use_guide=False, threshold=args.threshold,
                            silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        qgd = run_segmenter(gate, qx, use_guide=True, threshold=args.threshold,
                            silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        neg_rows.append({
            "id": c.get("id"), "label": c.get("label"), "dur_s": round(n / SAMPLE_RATE, 3),
            "legacy_rate": round(coverage_intervals(lg, n), 4),
            "guided_rate": round(coverage_intervals(gd, n), 4),
            "legacy_chunks": len(lg), "guided_chunks": len(gd),
            "quiet55_legacy_rate": round(coverage_intervals(qlg, n), 4),
            "quiet55_guided_rate": round(coverage_intervals(qgd, n), 4),
            "quiet55_legacy_chunks": len(qlg), "quiet55_guided_chunks": len(qgd),
        })
    for spec in args.special or []:
        if "::" not in spec:
            continue
        p, lab = spec.rsplit("::", 1)
        wav = Path(p)
        if not wav.is_file():
            continue
        x = load_wav_16k(wav)
        n = len(x)
        lg = run_segmenter(gate, x, use_guide=False, threshold=args.threshold,
                           silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        gd = run_segmenter(gate, x, use_guide=True, threshold=args.threshold,
                           silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        qx = make_quiet(x, -55.0)
        qlg = run_segmenter(gate, qx, use_guide=False, threshold=args.threshold,
                            silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        qgd = run_segmenter(gate, qx, use_guide=True, threshold=args.threshold,
                            silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
        neg_rows.append({
            "id": wav.stem, "label": lab, "dur_s": round(n / SAMPLE_RATE, 3),
            "legacy_rate": round(coverage_intervals(lg, n), 4),
            "guided_rate": round(coverage_intervals(gd, n), 4),
            "legacy_chunks": len(lg), "guided_chunks": len(gd),
            "quiet55_legacy_rate": round(coverage_intervals(qlg, n), 4),
            "quiet55_guided_rate": round(coverage_intervals(qgd, n), 4),
            "quiet55_legacy_chunks": len(qlg), "quiet55_guided_chunks": len(qgd),
        })

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    delays = [r["onset_delay_s"] for r in rows if r.get("onset_delay_s") is not None]
    delays_sorted = sorted(delays)
    p = lambda q: delays_sorted[min(len(delays_sorted) - 1, int(round(q * (len(delays_sorted) - 1))))] if delays_sorted else None
    summary = {
        "manifest": str(manifest_path),
        "threshold": args.threshold, "silence": args.silence, "maxseg": args.maxseg,
        "ramp_up": ramp_up,
        "speech_clips": len(rows),
        "mean_clean_guided_recall": mean([r["clean_guided_recall"] for r in rows]),
        "mean_quiet_guided_recall": mean([r["quiet_guided_recall"] for r in rows]),
        "mean_quiet_legacy_recall": mean([r["quiet_legacy_recall"] for r in rows]),
        "mean_clean_guided_speech_recall": mean([r["clean_guided_speech_recall"] for r in rows]),
        "mean_quiet_guided_speech_recall": mean([r["quiet_guided_speech_recall"] for r in rows]),
        "mean_quiet_legacy_speech_recall": mean([r["quiet_legacy_speech_recall"] for r in rows]),
        "quiet_guided_speech_recall_ge_98_frac": round(
            sum(r["quiet_guided_speech_recall"] >= 0.98 for r in rows) / max(1, len(rows)), 4),
        "quiet_guided_speech_recall_ge_clean_minus_2pp_frac": round(
            sum(r["quiet_guided_speech_recall"] >= r["clean_guided_speech_recall"] - 0.02 for r in rows) / max(1, len(rows)), 4),
        "quiet_guided_recall_ge_98_frac": round(sum(r["quiet_guided_recall"] >= 0.98 for r in rows) / max(1, len(rows)), 4),
        "quiet_guided_recall_ge_clean_minus_2pp_frac": round(
            sum(r["quiet_guided_recall"] >= r["clean_guided_recall"] - 0.02 for r in rows) / max(1, len(rows)), 4),
        "quiet_guided_missing_clips": sum(1 for r in rows if r["quiet_guided_recall"] <= 0.0),
        "quiet_legacy_missing_clips": sum(1 for r in rows if r["quiet_legacy_recall"] <= 0.0),
        "onset_added_median_s": round(p(0.5), 3) if p(0.5) is not None else None,
        "onset_added_p95_s": round(p(0.95), 3) if p(0.95) is not None else None,
        "onset_samples": len(delays),
        "negatives": len(neg_rows),
        "neg_mean_legacy_rate": mean([r["legacy_rate"] for r in neg_rows]),
        "neg_mean_guided_rate": mean([r["guided_rate"] for r in neg_rows]),
        "neg_mean_added_rate": round(sum(r["guided_rate"] - r["legacy_rate"] for r in neg_rows) / max(1, len(neg_rows)), 4),
        "neg_clips_guided_gt_legacy": sum(1 for r in neg_rows if r["guided_rate"] > r["legacy_rate"] + 1e-6),
        "neg_quiet55_mean_legacy_rate": mean([r.get("quiet55_legacy_rate") for r in neg_rows]),
        "neg_quiet55_mean_guided_rate": mean([r.get("quiet55_guided_rate") for r in neg_rows]),
        "neg_quiet55_mean_added_rate": round(
            sum(r.get("quiet55_guided_rate", 0) - r.get("quiet55_legacy_rate", 0) for r in neg_rows) / max(1, len(neg_rows)), 4),
        "neg_quiet55_clips_guided_gt_legacy": sum(
            1 for r in neg_rows if r.get("quiet55_guided_rate", 0) > r.get("quiet55_legacy_rate", 0) + 1e-6),
        "elapsed_s": round(time.time() - t0, 2),
    }

    whisper = None
    if args.whisper_model:
        from faster_whisper import WhisperModel
        from transcribe_policy import get_whisper_policy, transcribe_with_policy
        from text_guard import TextGuardState
        policy = get_whisper_policy()
        wm = WhisperModel(args.whisper_model, device=args.whisper_device,
                          compute_type=args.whisper_compute)
        default_lang = args.language or str(manifest.get("language") or "ar")
        take = [r for r in rows if r.get("split") == "dev"][:max(1, int(args.whisper_limit))]
        wrows = []
        for r in take:
            clip = next(c for c in speech_clips if c.get("id") == r["id"])
            lang = str(clip.get("language") or default_lang)
            if str(lang).lower() in ("auto", "none", ""):
                lang = None
            x = load_wav_16k(clips_root / str(clip.get("wav") or ""))
            q = make_quiet(x, r["quiet_target_db"])
            cg = run_segmenter(gate, x, use_guide=True, threshold=args.threshold,
                               silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
            qg = run_segmenter(gate, q, use_guide=True, threshold=args.threshold,
                               silence=args.silence, maxseg=args.maxseg, ramp_up=ramp_up)
            def transcribe_segments(evs, base):
                texts = []
                guards = TextGuardState(policy, overlap_samples=0, collapse_enabled=True)
                for it in evs:
                    seg = np.asarray(it["seg"], dtype=np.float32)
                    if len(seg) < 160:
                        continue
                    try:
                        tr = transcribe_with_policy(wm, seg, task="transcribe", language=lang,
                                                    model_name=args.whisper_model, policy=policy,
                                                    log=None, base_audio=base)
                        t = (tr.text or "").strip()
                        if not t:
                            continue
                        gd = guards.evaluate(t, combined_audio=seg,
                                             seg_is_max_cut=bool(it.get("max_cut")),
                                             now=time.time(), dur_s=len(seg) / SAMPLE_RATE)
                        if gd.status == "accepted" and (gd.text or "").strip():
                            texts.append(gd.text.strip())
                            guards.note_emitted(gd.norm)
                    except Exception:
                        pass
                return " ".join(texts).strip()
            tc = transcribe_segments(cg, x)
            tq = transcribe_segments(qg, q)
            ref = str(r.get("reference") or "")
            wrows.append({
                "id": r["id"], "quiet_target_db": r["quiet_target_db"],
                "ref_f1_clean": token_f1(ref, tc), "ref_f1_quiet": token_f1(ref, tq),
                "pair_f1_quiet_vs_clean": token_f1(tc, tq),
                "clean_chars": len(tc), "quiet_chars": len(tq),
                "clean_text": tc[:300], "quiet_text": tq[:300],
            })
        whisper = {
            "model": args.whisper_model, "device": args.whisper_device,
            "compute": args.whisper_compute, "clips": len(wrows),
            "mean_ref_f1_clean": mean([w["ref_f1_clean"] for w in wrows]),
            "mean_ref_f1_quiet": mean([w["ref_f1_quiet"] for w in wrows]),
            "mean_pair_f1": mean([w["pair_f1_quiet_vs_clean"] for w in wrows]),
            "rows": wrows,
        }
        del wm

    report = {"summary": summary, "speech": rows, "negatives": neg_rows}
    if whisper is not None:
        report["whisper"] = whisper
    # Strip heavy raw audio from saved rows.
    def clean_obj(o):
        if isinstance(o, dict):
            return {k: clean_obj(v) for k, v in o.items() if not k.startswith("_")}
        if isinstance(o, list):
            return [clean_obj(v) for v in o]
        return o
    (out_dir / "stage1_report.json").write_text(
        json.dumps(clean_obj(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(clean_obj(summary), ensure_ascii=False, indent=2))
    if whisper is not None:
        ws = {k: v for k, v in whisper.items() if k != "rows"}
        print("WHISPER", json.dumps(ws, ensure_ascii=False, indent=2))
    print(f"report: {out_dir / 'stage1_report.json'}")


if __name__ == "__main__":
    main()
