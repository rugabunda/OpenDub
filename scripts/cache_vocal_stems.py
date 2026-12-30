#!/usr/bin/env python3
"""CPU-only aligned vocal-stem cache for Phase C speech/music refinement.

Runs the production `StemStreamer` (HT-Demucs vocals specialist ONNX, one pass -> vocal + bed)
over a capture_stream session WAV set, writing the aligned vocal stem WAV plus a JSON index with
capture/model hashes and sample-range alignment. Refuses to run while OpenDub is live and CPU
threads exceed the live-safe budget (via `bench_guard.enforce_benchmark_allowed`).

Examples:
  python scripts/cache_vocal_stems.py --capture-dir <capture-dir> \
      --model <app-root>/models/demucs/htdemucs_ft_vocals_fp16weights.onnx \
      --out-dir <app-root>/recordings/vocal-stems-cache --max-seconds 600 --name live3-10min
  python scripts/cache_vocal_stems.py --capture-dir <capture-dir> --model <onnx-path> \
      --out-dir <app-root>/recordings/vocal-stems-cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from background_sep import HOP_16K, OVERLAP_16K, SEG_16K, BackgroundSeparator, StemStreamer  # noqa: E402
from bench_guard import enforce_benchmark_allowed  # noqa: E402
from replay_capture import load_segments  # noqa: E402
from replay_pipeline import SAMPLE_RATE, iter_capture_blocks, sha256_file, write_wav16  # noqa: E402

def hash_capture_pcm(capture_dir: Path) -> tuple[str, int]:
    """SHA-256 over concatenated raw PCM bytes and exact logical sample count."""
    sd = Path(capture_dir)
    session, segments = load_segments(sd)
    sr = int(session.get("sample_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"capture sample rate must be {SAMPLE_RATE}, got {sr}")
    h = hashlib.sha256()
    total = 0
    for seg in segments:
        path = sd / seg["file"]
        with wave.open(str(path), "rb") as z:
            if z.getnchannels() != 1 or z.getsampwidth() != 2:
                raise RuntimeError(f"expected mono 16-bit capture segment: {path}")
            if z.getframerate() != SAMPLE_RATE:
                raise RuntimeError(f"capture sample rate mismatch in {path}")
            while True:
                raw = z.readframes(1 << 20)
                if not raw:
                    break
                h.update(raw)
                total += len(raw) // 2
    return h.hexdigest(), total


def build_segment_index(n_samples: int) -> list[dict]:
    return [
        {"index": i, "start_sample": i * HOP_16K,
         "end_sample": min((i + 1) * HOP_16K, int(n_samples))}
        for i in range(0, max(0, int(n_samples)), HOP_16K)
    ]


def cache_vocal_stem(capture_dir: Path, out_dir: Path, model_path: Path | None = None, *,
                     max_seconds: float | None = None, name: str | None = None,
                     threads: int = 8, device: str = "cpu", force: bool = False,
                     log=print) -> dict:
    capture_dir = Path(capture_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if model_path is None:
        raise ValueError("model_path is required (path to htdemucs_ft_vocals_fp16weights.onnx)")
    model_path = Path(model_path).resolve()
    if not capture_dir.is_dir():
        raise FileNotFoundError(capture_dir)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    enforce_benchmark_allowed(needs_gpu=False, cpu_threads=int(threads))

    cap_sha, total_samples = hash_capture_pcm(capture_dir)
    if max_seconds is not None and max_seconds > 0:
        expected_samples = min(total_samples, int(round(float(max_seconds) * SAMPLE_RATE)))
    else:
        expected_samples = total_samples
    if expected_samples <= 0:
        raise RuntimeError("capture has no audio samples")
    slug = name or (capture_dir.name if max_seconds is None else
                    f"{capture_dir.name}-{int(round(expected_samples / SAMPLE_RATE))}s")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{slug}_vocals.wav"
    idx_path = out_dir / f"{slug}_index.json"
    model_sha = sha256_file(model_path)
    if idx_path.is_file() and not force:
        old = json.loads(idx_path.read_text(encoding="utf-8"))
        if (old.get("capture", {}).get("sha256") == cap_sha
                and old.get("capture", {}).get("covered_samples") == expected_samples
                and old.get("model", {}).get("sha256") == model_sha
                and wav_path.is_file()):
            log(f"cached: {idx_path} (use --force to rebuild)")
            return old

    log(f"loading {model_path.name} (threads={threads}, device={device})")
    sep = BackgroundSeparator(str(model_path), threads=threads, device=device)
    streamer = StemStreamer(sep)
    chunks: list[np.ndarray] = []
    produced = 0
    last_logged = 0
    t0 = time.perf_counter()
    for block in iter_capture_blocks(capture_dir, max_seconds=max_seconds, block_samples=320):
        for _bed, voc in streamer.feed(block):
            chunks.append(np.asarray(voc, dtype=np.float32))
            produced += len(voc)
        if produced - last_logged >= HOP_16K * 40:
            log(f"  {produced / SAMPLE_RATE:.1f}s vocal stem produced")
            last_logged = produced
    # Zero-pad to flush the last overlapping windows up to the requested/available length,
    # then trim to exact sample count so cache ranges align with capture sample ranges.
    while produced < expected_samples:
        for _bed, voc in streamer.feed(np.zeros(SEG_16K, dtype=np.float32)):
            chunks.append(np.asarray(voc, dtype=np.float32))
            produced += len(voc)
    if not chunks:
        raise RuntimeError("no vocal segments produced")
    vocals = np.concatenate(chunks)[:expected_samples]
    wall_s = time.perf_counter() - t0
    duration_s = expected_samples / float(SAMPLE_RATE)
    write_wav16(wav_path, vocals)
    index = {
        "schema": 1,
        "capture": {
            "name": capture_dir.name, "dir": str(capture_dir),
            "sha256_pcm": cap_sha, "samples": total_samples,
            "duration_s": round(total_samples / float(SAMPLE_RATE), 3),
            "covered_samples": int(expected_samples),
            "covered_duration_s": round(duration_s, 3),
            "partial": expected_samples < total_samples,
            "sample_rate": SAMPLE_RATE,
            "hop_samples": HOP_16K, "segment_samples": SEG_16K,
            "overlap_samples": OVERLAP_16K,
            "window_s": round(SEG_16K / float(SAMPLE_RATE), 3),
            "hop_s": round(HOP_16K / float(SAMPLE_RATE), 3),
        },
        "model": {"file": model_path.name, "sha256": model_sha},
        "cache": {
            "vocal_wav": wav_path.name, "sha256": sha256_file(wav_path),
            "samples": int(len(vocals)), "segments": len(build_segment_index(expected_samples)),
        },
        "inference": {
            "device": getattr(sep, "device", device), "threads": int(threads),
            "wall_s": round(wall_s, 3), "rtf": round(wall_s / max(0.001, duration_s), 4),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "segments": build_segment_index(expected_samples),
    }
    idx_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {wav_path} + {idx_path} "
        f"({duration_s:.1f}s audio in {wall_s:.1f}s, RTF {index['inference']['rtf']})")
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True, help="path to htdemucs_ft_vocals_fp16weights.onnx")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--name", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    res = cache_vocal_stem(Path(args.capture_dir), Path(args.out_dir), Path(args.model),
                           max_seconds=args.max_seconds, name=args.name or None,
                           threads=args.threads, device=args.device, force=args.force)
    print(json.dumps({k: res[k] for k in ("capture", "cache", "inference")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
