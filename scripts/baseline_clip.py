#!/usr/bin/env python3
"""Offline full-clip baseline for OpenDub: transcript/translation + 0.25 s show map.

Stages (resumable; outputs under --out-dir):
  asr         Whisper large-v3 (faster-whisper CUDA float16, no VAD) transcribe full clip
  translate   Hy-MT3-7B Q4_K_M via local llama-server (GPU) -> English per segment
  firered     FireRedVAD AED 1.5 s / 0.25 s streaming map (10 ms frame probabilities + windows)
  harmochrono Continuous 48 kHz stereo HarmoChrono stem map (vocal/accompaniment RMS dB per 0.25 s)
  assemble    timeline.csv, timeline.txt (10 s blocks of 0..5 scene digits), transcript files, sections.md

Label legend (timeline code 0..5):
  0 silence / none                 3 music or singing performance (no spoken speech)
  1 speech only                    4 speech over vocal/singing music (voiceover over vocal bed)
  2 speech over music              5 uncertain / transition (conflicting or low-confidence)

Speech presence in the map comes from accepted Whisper words (B8 large-v3 confidence limits,
repeat collapse, source-label guard); music/singing presence comes from FireRed AED.
No GPU stage runs while a live OpenDub process/instance lock is detected (bench_guard).

Examples:
  python scripts/baseline_clip.py --clip CLIP.wav --out-dir OUT --stage all
  python scripts/baseline_clip.py --clip CLIP.wav --out-dir OUT --stage firered
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

TICK_S = 0.25
TICK_SAMPLES_48K = 12000
FRAME_SHIFT = 160          # 10 ms at 16 kHz
SAMPLE_RATE_16K = 16000
SPEECH_FRAME_THR = 0.40
SINGING_FRAME_THR = 0.45
MUSIC_FRAME_THR = 0.50
LABELS = {
    0: "silence/none",
    1: "speech only",
    2: "speech over music",
    3: "music/singing performance",
    4: "speech over vocal/singing music",
    5: "uncertain/transition",
}
DEFAULT_HF_HOME = Path(r"D:\AI\.cache\huggingface")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def preactivate_gpu_overlay(installed_root: str) -> None:
    """Activate the app-local onnxruntime-gpu overlay before any CPU ORT import."""
    try:
        import ort_dll_paths
        ok = ort_dll_paths.activate_gpu_overlay()
        if ok:
            ort_dll_paths.prepare_cuda_dll_paths(app_root=str(installed_root))
            log(f"ORT overlay activated: {ort_dll_paths.gpu_overlay_dir()}")
        else:
            log("ORT GPU overlay not found; onnxruntime will use base/CPU package")
    except Exception as e:
        log(f"ORT overlay preactivation warning: {e}")


def atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_time(t: float) -> str:
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60.0
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def fmt_srt_time(t: float) -> str:
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_clip_stereo48(path: Path, slice_seconds: float | None = None):
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr = int(f.samplerate)
        frames = int(f.frames)
        if slice_seconds and slice_seconds > 0:
            frames = min(frames, int(round(float(slice_seconds) * sr)))
        data = f.read(frames, dtype="float32", always_2d=True)
    data = np.asarray(data, dtype=np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    data = data[:, :2]
    if sr != 48000:
        from scipy.signal import resample_poly
        g = math.gcd(sr, 48000)
        data = resample_poly(data, 48000 // g, sr // g, axis=0).astype(np.float32)
    return data, sr


def load_clip_mono16(path: Path, slice_seconds: float | None = None):
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr = int(f.samplerate)
        frames = int(f.frames)
        if slice_seconds and slice_seconds > 0:
            frames = min(frames, int(round(float(slice_seconds) * sr)))
        x = f.read(frames, dtype="float32", always_2d=True)
    x = np.asarray(x, dtype=np.float32)
    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != SAMPLE_RATE_16K:
        from scipy.signal import resample_poly
        g = math.gcd(sr, SAMPLE_RATE_16K)
        mono = resample_poly(mono, SAMPLE_RATE_16K // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def slice_key(args) -> dict:
    return {"slice_seconds": float(args.slice_seconds) if args.slice_seconds else None}


# --------------------------------------------------------------------------- ASR

def build_segments_source(raw: dict, model_name: str) -> dict:
    from text_guard import collapse_repeats, source_label_kind
    from transcribe_policy import get_whisper_policy, resolve_confidence_limits

    policy = get_whisper_policy("B8")
    limits = resolve_confidence_limits(model_name, policy) or {
        "no_speech_cut": 0.90, "logprob_cut": -1.0, "logprob_floor": -1.35,
    }
    out = []
    sid = 0
    for seg in raw.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        collapsed, nrep = collapse_repeats(text, refined=bool(getattr(policy, "repetition_refinement", False)))
        text2 = (collapsed or "").strip()
        if not text2:
            continue
        label_kind = source_label_kind(text2)
        lp = float(seg.get("avg_logprob") or 0.0)
        ns = float(seg.get("no_speech_prob") or 0.0)
        dropped_conf = bool(lp <= float(limits["logprob_floor"])
                            or (ns >= float(limits["no_speech_cut"]) and lp <= float(limits["logprob_cut"])))
        if label_kind:
            status = "non_speech_label"
        elif dropped_conf:
            status = "low_confidence"
        else:
            status = "accepted"
        words = []
        for w in seg.get("words") or []:
            wt = (w.get("w") or "").strip()
            if not wt:
                continue
            words.append({"w": wt, "start": round(float(w["start"]), 3),
                          "end": round(float(w["end"]), 3), "p": round(float(w.get("p", 0.0)), 4)})
        out.append({
            "id": sid,
            "start": round(float(seg["start"]), 3),
            "end": round(float(seg["end"]), 3),
            "dur_s": round(float(seg["end"]) - float(seg["start"]), 3),
            "source": text2,
            "source_raw": text,
            "collapse_removed": int(nrep),
            "avg_logprob": round(lp, 4),
            "no_speech_prob": round(ns, 4),
            "compression_ratio": seg.get("compression_ratio"),
            "temperature": seg.get("temperature"),
            "source_label": label_kind,
            "status": status,
            "words": words,
        })
        sid += 1
    return {"model": model_name, "policy": policy.policy_id, "limits": limits,
            "segment_count": len(out), "segments": out}


def stage_asr(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "asr_raw.json"
    src_path = out_dir / "segments_source.json"
    if raw_path.exists() and src_path.exists() and not args.force:
        log(f"ASR cache exists: {raw_path}")
        return
    from bench_guard import enforce_benchmark_allowed
    enforce_benchmark_allowed(needs_gpu=True)
    if args.hf_home and Path(args.hf_home).exists():
        os.environ.setdefault("HF_HOME", str(args.hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(Path(args.hf_home) / "hub"))
    log(f"ASR: loading Whisper {args.asr_model} (CUDA float16); HF_HOME={os.environ.get('HF_HOME')}")
    from faster_whisper import WhisperModel
    t0 = time.time()
    wm = WhisperModel(args.asr_model, device="cuda", compute_type="float16")
    log(f"ASR: model loaded in {time.time() - t0:.1f}s; audio prepare…")
    audio = load_clip_mono16(Path(args.clip), args.slice_seconds)
    dur_s = len(audio) / SAMPLE_RATE_16K
    log(f"ASR: transcribing {dur_s:.1f}s (language={args.language}, no VAD, word timestamps)…")
    t0 = time.time()
    kwargs = dict(task="transcribe", language=args.language or None, beam_size=5,
                  condition_on_previous_text=False, word_timestamps=True, vad_filter=False,
                  no_speech_threshold=0.6, log_prob_threshold=-1.0,
                  compression_ratio_threshold=2.4,
                  temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    seg_iter, info = wm.transcribe(audio, **kwargs)
    segments = []
    for i, s in enumerate(seg_iter):
        words = []
        if s.words:
            for w in s.words:
                words.append({"w": (w.word or "").strip(), "start": float(w.start),
                              "end": float(w.end), "p": float(getattr(w, "probability", 0.0) or 0.0)})
        segments.append({
            "id": i, "start": float(s.start), "end": float(s.end), "text": (s.text or "").strip(),
            "avg_logprob": float(getattr(s, "avg_logprob", 0.0) or 0.0),
            "no_speech_prob": float(getattr(s, "no_speech_prob", 0.0) or 0.0),
            "compression_ratio": float(getattr(s, "compression_ratio", 0.0) or 0.0),
            "temperature": float(getattr(s, "temperature", 0.0) or 0.0),
            "words": words,
        })
        if (i + 1) % 20 == 0:
            log(f"ASR: {i + 1} segments, audio time {s.end:.1f}/{dur_s:.1f}s, elapsed {time.time() - t0:.1f}s")
    raw = {
        "clip": str(args.clip), "slice": slice_key(args), "asr_model": args.asr_model,
        "language": getattr(info, "language", None), "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration_s": dur_s, "elapsed_s": round(time.time() - t0, 2),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "segments": segments,
    }
    atomic_write_json(raw_path, raw)
    atomic_write_json(src_path, build_segments_source(raw, args.asr_model))
    log(f"ASR: saved {raw_path} ({len(segments)} raw segments) in {time.time() - t0:.1f}s")
    del wm, audio
    gc.collect()


# --------------------------------------------------------------------------- translation

def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> bool:
    import requests
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stage_translate(args) -> None:
    out_dir = Path(args.out_dir)
    src_path = out_dir / "segments_source.json"
    if not src_path.exists():
        raise SystemExit("segments_source.json missing; run --stage asr first")
    src = load_json(src_path)
    cache_path = out_dir / "translations.json"
    cache = load_json(cache_path, {}) or {}
    pending = []
    for seg in src.get("segments", []):
        key = str(seg["id"])
        source = seg.get("source") or ""
        if not source:
            continue
        old = cache.get(key)
        if (not args.force) and old and old.get("source") == source and old.get("en"):
            continue
        pending.append(seg)
    log(f"TRANSLATE: {len(pending)}/{len(src.get('segments', []))} segment(s) pending; {len(cache)} cached")
    if not pending:
        return
    from bench_guard import enforce_benchmark_allowed
    import requests
    enforce_benchmark_allowed(needs_gpu=True)
    inst = Path(args.installed_root)
    exe = inst / "llama-cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if not exe.exists():
        exe = inst / "llama-cpp" / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if not exe.exists():
        raise SystemExit(f"llama-server not found under {inst / 'llama-cpp'}")
    cfg = {
        "7B": ("Hy-MT3-7B-Q4_K_M.gguf", ["-ngl", "99"]),
        "1.8B": ("Hy-MT3-1.8B-Q8_0.gguf", ["-ngl", "99"]),
        "30B": ("Hy-MT3-30B-A3B-Q4_K_M.gguf", ["-ngl", "99", "-cmoe", "-lm", "none", "--moe-cache-cpu-share", "0.6", "--moe-cache-mib", "640"]),
    }
    model_file, extra = cfg[args.mt_model]
    port = args.port or free_port()
    launch = [str(exe), "-m", str(inst / "models" / model_file)] + extra + [
        "-c", "2048", "-np", "1", "--jinja", "--host", "127.0.0.1", "--port", str(port)]
    server_log_path = out_dir / f"server_mt_{args.mt_model}.log"
    server_log = open(server_log_path, "w", encoding="utf-8")
    log(f"TRANSLATE: starting {model_file} ({args.mt_model}) on port {port}…")
    proc = subprocess.Popen(launch, stdout=server_log, stderr=subprocess.STDOUT)
    t_start = time.time()
    try:
        if not wait_health(port, proc):
            tail = server_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
            raise RuntimeError("MT server did not become healthy: " + " | ".join(tail))
        log(f"TRANSLATE: server ready in {time.time() - t_start:.1f}s")
        for pos, seg in enumerate(pending, 1):
            source = seg["source"]
            prompt = ("Translate the following text into English. Note that you should only output the "
                      "translated result without any additional explanation:\n\n" + source)
            body = {"messages": [{"role": "user", "content": prompt}],
                    "temperature": float(args.mt_temperature), "top_p": 0.6, "top_k": 20,
                    "max_tokens": max(64, min(1024, len(source) * 3)), "stream": False}
            t0 = time.time()
            try:
                r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=180)
                r.raise_for_status()
                j = r.json()
                en = (j["choices"][0]["message"].get("content") or "").strip()
                cache[str(seg["id"])] = {"source": source, "en": en,
                                         "wall_s": round(time.time() - t0, 2),
                                         "model": args.mt_model}
            except Exception as e:
                cache[str(seg["id"])] = {"source": source, "en": "", "error": str(e)[:300]}
            if pos % 10 == 0 or pos == len(pending):
                atomic_write_json(cache_path, cache)
                log(f"TRANSLATE: {pos}/{len(pending)} (seg {seg['id']}, {cache[str(seg['id'])].get('wall_s')}s): "
                    f"{(cache[str(seg['id'])].get('en') or cache[str(seg['id'])].get('error', ''))[:70]}")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        server_log.close()
    atomic_write_json(cache_path, cache)
    log("TRANSLATE: done")


# --------------------------------------------------------------------------- FireRed

def stage_firered(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / "firered_frames.npz"
    win_path = out_dir / "firered_windows.json"
    if frames_path.exists() and win_path.exists() and not args.force:
        log(f"FireRed cache exists: {frames_path}")
        return
    from music_gate import WindowMusicGate, MusicGateStream, MusicGateDecision
    inst = Path(args.installed_root)
    model = inst / "models" / "fireredvad_aed.onnx"
    cmvn = inst / "models" / "firered_cmvn.ark"
    log(f"FIRERED: loading {model.name}…")
    gate = WindowMusicGate(model, cmvn, threads=4,
                           decision=MusicGateDecision(early_speech_exit=False, speech_exit_windows=10))
    stream = MusicGateStream(gate, analyze_decision=True)
    audio = load_clip_mono16(Path(args.clip), args.slice_seconds)
    n_frames = int(math.ceil(len(audio) / FRAME_SHIFT)) + 4
    probs = np.full((n_frames, 3), np.nan, dtype=np.float32)
    windows = []

    def frame_cb(abs0, block):
        if abs0 is None:
            return
        f0 = int(round(abs0 / FRAME_SHIFT))
        arr = np.asarray(block, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return
        f1 = min(n_frames, f0 + arr.shape[0])
        if f1 > f0 >= 0:
            probs[f0:f1, :] = arr[: f1 - f0, :3]

    hop_n = 4000  # 0.25 s at 16 kHz
    t0 = time.time()
    pos = 0
    last_log = 0
    for i in range(0, len(audio), hop_n):
        blk = audio[i:i + hop_n]
        pos += len(blk)
        res = stream.feed(blk, frame_cb=frame_cb, abs_end=pos)
        for r in res:
            t_end = pos / SAMPLE_RATE_16K  # one hop evaluation per feed
            item = {"t_end": round(t_end, 3), "state": r.get("state"),
                    "changed": bool(r.get("changed")), "prev_state": r.get("prev_state"),
                    "speech_frac": round(float(r.get("speech_frac", 0.0)), 4),
                    "singing_frac": round(float(r.get("singing_frac", 0.0)), 4),
                    "music_frac": round(float(r.get("music_frac", 0.0)), 4)}
            windows.append(item)
        if pos - last_log >= SAMPLE_RATE_16K * 30:
            last_log = pos
            log(f"FIRERED: {pos / SAMPLE_RATE_16K:.0f}/{len(audio) / SAMPLE_RATE_16K:.0f}s "
                f"({len(windows)} windows, {time.time() - t0:.1f}s)")
    # Frame probabilities stored compactly; NaNs left where publisher had no frame.
    np.savez_compressed(frames_path, probs=probs[: int(math.ceil(len(audio) / FRAME_SHIFT)) + 2])
    atomic_write_json(win_path, {"duration_s": len(audio) / SAMPLE_RATE_16K,
                                 "window_s": 1.5, "hop_s": 0.25,
                                 "decision": {"early_speech_exit": False, "speech_exit_windows": 10},
                                 "windows": windows})
    log(f"FIRERED: saved {frames_path} + {win_path} ({len(windows)} windows) in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- HarmoChrono

def stage_harmochrono(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "harmochrono_ticks.csv"
    if out_csv.exists() and not args.force:
        log(f"HarmoChrono cache exists: {out_csv}")
        return
    from bench_guard import enforce_benchmark_allowed
    import soundfile as sf
    enforce_benchmark_allowed(needs_gpu=True)
    from harmochrono_live import prepare_ort_gpu_overlay, load_harmochrono_separator, HarmoChronoStream
    inst = Path(args.installed_root)
    prepare_ort_gpu_overlay(log)
    t0 = time.time()
    log("HARMOCRONO: loading sep_base_48k (GPU FP16 + CUDA Graph)…")
    sep, desc = load_harmochrono_separator(inst / "models" / ".cache" / "harmochrono-hf", log=log)
    log(f"HARMOCRONO: loaded ({desc})")
    stream = HarmoChronoStream(sep)
    with sf.SoundFile(str(args.clip)) as f:
        sr = int(f.samplerate)
        total_frames = int(f.frames)
        if args.slice_seconds and args.slice_seconds > 0:
            total_frames = min(total_frames, int(round(float(args.slice_seconds) * sr)))
        if sr != 48000:
            raise SystemExit(f"HarmoChrono baseline expects 48 kHz WAV, got {sr}")
        total_ticks = int(math.ceil(total_frames / TICK_SAMPLES_48K))
        t0 = time.time()
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["tick", "t_start", "t_end", "orig_db", "voc_db", "acc_db"])
            for tick in range(total_ticks):
                start = tick * TICK_SAMPLES_48K
                end = min(start + TICK_SAMPLES_48K, total_frames)
                n = end - start
                block = f.read(n, dtype="float32", always_2d=True)
                if block.shape[1] == 1:
                    block = np.repeat(block, 2, axis=1)
                block = np.ascontiguousarray(block[:, :2], dtype=np.float32)

                def _rms_db(x):
                    if x is None or x.size == 0:
                        return -120.0
                    v = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
                    return round(20.0 * math.log10(max(v, 1e-6)), 1)

                acc, voc = stream.process(block)
                w.writerow([tick, round(tick * TICK_S, 2), round(end / 48000.0, 3),
                            _rms_db(block[:len(voc) if len(voc) else None]),
                            _rms_db(voc), _rms_db(acc)])
                if (tick + 1) % 40 == 0:
                    fh.flush()
                    el = time.time() - t0
                    rate = (tick + 1) * TICK_S / max(el, 1e-6)
                    log(f"HARMOCRONO: {tick + 1}/{total_ticks} ticks ({(tick + 1) * TICK_S:.0f}s audio, "
                        f"{el:.0f}s elapsed, {rate:.2f}x realtime)")
        log(f"HARMOCRONO: saved {out_csv} in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- assemble

def load_hc_csv(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[int(r["tick"])] = (float(r["orig_db"]), float(r["voc_db"]), float(r["acc_db"]))
    return out


def slice_stats(probs: np.ndarray, t0: float, t1: float) -> dict:
    if probs is None or probs.size == 0:
        return {"frames": 0, "sp_frac": 0.0, "si_frac": 0.0, "mu_frac": 0.0,
                "sp_mean": 0.0, "si_mean": 0.0, "mu_mean": 0.0}
    f0 = max(0, int(math.floor(t0 / 0.01)))
    f1 = min(probs.shape[0], int(math.ceil(t1 / 0.01)))
    if f1 <= f0:
        return {"frames": 0, "sp_frac": 0.0, "si_frac": 0.0, "mu_frac": 0.0,
                "sp_mean": 0.0, "si_mean": 0.0, "mu_mean": 0.0}
    p = probs[f0:f1]
    p = p[~np.isnan(p[:, 0])]
    if p.size == 0:
        return {"frames": 0, "sp_frac": 0.0, "si_frac": 0.0, "mu_frac": 0.0,
                "sp_mean": 0.0, "si_mean": 0.0, "mu_mean": 0.0}
    return {"frames": int(p.shape[0]),
            "sp_frac": float((p[:, 0] >= SPEECH_FRAME_THR).mean()),
            "si_frac": float((p[:, 1] >= SINGING_FRAME_THR).mean()),
            "mu_frac": float((p[:, 2] >= MUSIC_FRAME_THR).mean()),
            "sp_mean": float(p[:, 0].mean()),
            "si_mean": float(p[:, 1].mean()),
            "mu_mean": float(p[:, 2].mean())}


def stage_assemble(args) -> None:
    out_dir = Path(args.out_dir)
    src_path = out_dir / "segments_source.json"
    raw_path = out_dir / "asr_raw.json"
    trans_path = out_dir / "translations.json"
    fr_frames_path = out_dir / "firered_frames.npz"
    fr_win_path = out_dir / "firered_windows.json"
    hc_path = out_dir / "harmochrono_ticks.csv"
    if not src_path.exists():
        raise SystemExit("segments_source.json missing; run --stage asr")
    src = load_json(src_path)
    trans = load_json(trans_path, {}) or {}
    raw = load_json(raw_path, {}) or {}
    duration = float(src.get("duration_s") or raw.get("duration_s") or 0.0)
    if duration <= 0:
        import soundfile as sf
        info = sf.info(str(args.clip))
        duration = min(float(info.duration), float(args.slice_seconds)) if args.slice_seconds else float(info.duration)
    probs = None
    if fr_frames_path.exists():
        with np.load(fr_frames_path) as z:
            probs = z["probs"].astype(np.float32)
    windows = (load_json(fr_win_path, {}) or {}).get("windows", [])
    hc = load_hc_csv(hc_path)

    n_ticks = int(math.ceil(duration / TICK_S))
    ticks = []
    # FireRed per-0.25 s from frame probabilities
    for k in range(n_ticks):
        t0 = k * TICK_S
        st = slice_stats(probs, t0, t0 + TICK_S)
        ticks.append({"tick": k, "t": round(t0, 2), "time": fmt_time(t0), **st})
    # FireRed 1.5 s window result aligned at its end tick (for live-gate replay visibility)
    win_by_tick = {}
    for w in windows:
        idx = int(round(float(w["t_end"]) / TICK_S))
        if 0 <= idx < n_ticks:
            win_by_tick[idx] = w
    # Classify segments with host FireRed stats
    segs = []
    for seg in src.get("segments", []):
        st = slice_stats(probs, float(seg["start"]), float(seg["end"]))
        seg2 = dict(seg)
        seg2.update({"host_sp_frac": round(st["sp_frac"], 4),
                     "host_si_frac": round(st["si_frac"], 4),
                     "host_mu_frac": round(st["mu_frac"], 4)})
        status = seg.get("status", "accepted")
        if status == "accepted":
            if st["si_frac"] >= 0.50 and st["sp_frac"] < 0.20:
                status = "sung_or_lyric"
        seg2["kind"] = status
        tr = trans.get(str(seg["id"])) or {}
        seg2["en"] = (tr.get("en") or "").strip()
        seg2["translation_error"] = tr.get("error") or ""
        segs.append(seg2)

    # Word/tick coverage sets
    spoken_ticks = {}
    lyric_ticks = {}
    lowconf_ticks = {}
    lyric_words = set()
    low_words = set()
    for seg in segs:
        kind = seg["kind"]
        if kind not in ("accepted", "sung_or_lyric", "low_confidence", "non_speech_label"):
            kind = seg["status"]
        if kind == "non_speech_label":
            continue
        words = seg.get("words") or []
        intervals = []
        if words:
            for w in words:
                a = max(0.0, float(w["start"]) - 0.04)
                b = min(duration, float(w["end"]) + 0.04)
                if b > a:
                    intervals.append((a, b))
        if not intervals:
            intervals = [(float(seg["start"]), float(seg["end"]))]
        for a, b in intervals:
            k0 = max(0, int(math.floor(a / TICK_S)))
            k1 = min(n_ticks - 1, int(math.floor(max(a, b - 1e-4) / TICK_S)))
            for k in range(k0, k1 + 1):
                if kind in ("accepted",):
                    spoken_ticks.setdefault(k, seg["id"])
                elif kind == "sung_or_lyric":
                    lyric_ticks.setdefault(k, seg["id"])
                elif kind == "low_confidence":
                    lowconf_ticks.setdefault(k, seg["id"])
    # Labels
    for row in ticks:
        k = row["tick"]
        w = win_by_tick.get(k, {})
        row["w15_sp"] = w.get("speech_frac")
        row["w15_si"] = w.get("singing_frac")
        row["w15_mu"] = w.get("music_frac")
        row["w15_state"] = w.get("state")
        orig_db, voc_db, acc_db = hc.get(k, (None, None, None))
        row["hc_orig_db"] = orig_db
        row["hc_voc_db"] = voc_db
        row["hc_acc_db"] = acc_db
        sp_frac, si_frac, mu_frac = row["sp_frac"], row["si_frac"], row["mu_frac"]
        # Prefer the live 1.5 s FireRed window (0.25 s hop) for music/singing presence; fall back to
        # the 0.25 s frame-fraction bucket only during the first 1.5 s before windows exist.
        music_on = (float(row["w15_mu"]) >= 0.50) if row.get("w15_mu") is not None else (mu_frac >= 0.50)
        singing_on = (float(row["w15_si"]) >= 0.50) if row.get("w15_si") is not None else (si_frac >= 0.50)
        fire_speech = (float(row["w15_sp"]) >= 0.30) if row.get("w15_sp") is not None else (sp_frac >= 0.30)
        spoken = k in spoken_ticks
        lyric = k in lyric_ticks
        lowc = k in lowconf_ticks
        if spoken:
            if singing_on:
                label = 4
            elif music_on:
                label = 2
            else:
                label = 1
        elif lyric:
            label = 3
        elif lowc:
            label = 5
        elif singing_on or music_on:
            label = 3
        elif fire_speech:
            label = 5
        else:
            label = 0
        row["label"] = label
        row["label_name"] = LABELS[label]
        row["segment_id"] = spoken_ticks.get(k, lyric_ticks.get(k, lowconf_ticks.get(k, "")))
        row["spoken"] = int(spoken)
        row["lyric"] = int(lyric)
        row["uncertain"] = int(lowc)

    # timeline.csv
    csv_path = out_dir / "timeline.csv"
    cols = ["tick", "t", "time", "label", "label_name", "sp_frac", "si_frac", "mu_frac",
            "sp_mean", "si_mean", "mu_mean", "hc_orig_db", "hc_voc_db", "hc_acc_db",
            "w15_sp", "w15_si", "w15_mu", "w15_state", "spoken", "lyric", "uncertain", "segment_id"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for row in ticks:
            wr.writerow({c: ("" if row.get(c) is None else (round(row[c], 4) if isinstance(row.get(c), float) else row.get(c))) for c in cols})

    # transcript files (all, accepted/lyric, low-confidence)
    risk = out_dir / "transcript.jsonl"
    with open(risk, "w", encoding="utf-8") as fh:
        for seg in segs:
            fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
    main_kinds = ("accepted", "sung_or_lyric")
    ordered = sorted(segs, key=lambda s: (float(s["start"]), float(s["end"])))
    with open(out_dir / "transcript.txt", "w", encoding="utf-8") as fh:
        fh.write(f"OpenDub full-clip baseline — {Path(args.clip).name} ({fmt_time(duration)})\n")
        fh.write(f"ASR: Whisper {src.get('model')} ({src.get('policy')}) | translation: Hy-MT3-{args.mt_model}\n")
        fh.write("Labels: spoken = baseline accepted; sung/lyric = singing-dominant; low-confidence = flagged\n\n")
        for seg in ordered:
            if seg["kind"] not in main_kinds:
                continue
            tag = "SUNG/LYRIC" if seg["kind"] == "sung_or_lyric" else "spoken"
            fh.write(f"[{fmt_time(seg['start'])} – {fmt_time(seg['end'])}] ({tag}, seg {seg['id']}, "
                     f"lp {seg['avg_logprob']:.2f}, ns {seg['no_speech_prob']:.2f})\n")
            fh.write(f"  EN: {seg.get('en') or '(missing translation)'}\n")
            fh.write(f"  AR: {seg['source']}\n")
    with open(out_dir / "uncertain.txt", "w", encoding="utf-8") as fh:
        fh.write("Low-confidence / non-speech-label segments (excluded from main transcript)\n\n")
        for seg in ordered:
            if seg["kind"] in main_kinds:
                continue
            fh.write(f"[{fmt_time(seg['start'])} – {fmt_time(seg['end'])}] ({seg['kind']}, seg {seg['id']}, "
                     f"lp {seg['avg_logprob']:.2f}, ns {seg['no_speech_prob']:.2f})\n")
            fh.write(f"  EN: {seg.get('en') or '(none)'}\n  AR: {seg['source']}\n")
    # SRTs
    def write_srt(path: Path, bilingual: bool):
        idx = 1
        with open(path, "w", encoding="utf-8") as fh:
            for seg in ordered:
                if seg["kind"] not in main_kinds or not (seg.get("en") or seg["source"]):
                    continue
                fh.write(f"{idx}\n{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n")
                if bilingual:
                    fh.write(f"{seg['source']}\n{seg.get('en') or ''}\n\n")
                else:
                    fh.write(f"{seg.get('en') or seg['source']}\n\n")
                idx += 1
    write_srt(out_dir / "transcript.en.srt", False)
    write_srt(out_dir / "transcript.bilingual.srt", True)

    # timeline.txt: 10 s blocks of 40 digits + transcript markers
    labels = [int(r["label"]) for r in ticks]
    block_s = 10.0
    ticks_per_block = int(round(block_s / TICK_S))
    segs_by_block = {}
    for seg in ordered:
        if seg["kind"] not in main_kinds:
            continue
        b = int(float(seg["start"]) // block_s)
        segs_by_block.setdefault(b, []).append(seg)
    with open(out_dir / "timeline.txt", "w", encoding="utf-8") as fh:
        fh.write("OpenDub clip timeline — one digit per 0.25 s (40 digits = 10 s)\n")
        fh.write("0 silence  |  1 speech  |  2 speech+music  |  3 music/singing performance  |  "
                 "4 speech over vocal/singing music  |  5 uncertain/transition\n")
        fh.write("Legend detail: speech presence from accepted Whisper words; music/singing from FireRed AED.\n")
        fh.write("Detailed scores/dB: timeline.csv\n\n")
        for b in range(int(math.ceil(duration / block_s))):
            start_t = b * block_s
            digs = "".join(str(labels[k]) for k in range(b * ticks_per_block, min(n_ticks, (b + 1) * ticks_per_block)))
            fh.write(f"{fmt_time(start_t)[3:]}  {digs}\n")
            for seg in segs_by_block.get(b, []):
                tag = "LYRIC" if seg["kind"] == "sung_or_lyric" else "spoken"
                en = (seg.get("en") or "").replace("\n", " ")
                fh.write(f"    [{fmt_time(seg['start'])[3:11]}–{fmt_time(seg['end'])[3:11]}] {tag}: {en[:180]}\n")
            fh.write("\n")

    # sections.md: smooth labels (2 s majority), run-length sections + excerpts
    arr = np.asarray(labels, dtype=np.int16)
    win = 8
    if len(arr) >= win:
        pad = np.pad(arr, (win // 2, win // 2), mode="edge")
        smooth = np.empty_like(arr)
        for k in range(len(arr)):
            vals, counts = np.unique(pad[k:k + win], return_counts=True)
            smooth[k] = int(vals[int(np.argmax(counts))])
    else:
        smooth = arr
    runs = []
    k0 = 0
    for k in range(1, len(smooth) + 1):
        if k == len(smooth) or smooth[k] != smooth[k0]:
            runs.append((k0, k, int(smooth[k0])))
            k0 = k
    from collections import Counter
    totals = Counter(labels)
    with open(out_dir / "sections.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Clip show map — {Path(args.clip).name}\n\n")
        fh.write(f"Duration: **{fmt_time(duration)}** ({duration:.1f} s, {n_ticks} ticks @ 0.25 s)\n\n")
        fh.write("## Overall label coverage\n\n")
        fh.write("| code | meaning | time | % |\n|---:|---|---:|---:|\n")
        for code in range(6):
            t_sec = totals.get(code, 0) * TICK_S
            fh.write(f"| {code} | {LABELS[code]} | {fmt_time(t_sec)} | {100.0 * totals.get(code, 0) / max(1, n_ticks):.1f}% |\n")
        fh.write("\n## Sections (2 s majority smoothing; raw ticks in timeline.csv / timeline.txt)\n\n")
        fh.write("| start | end | dur | code | meaning | music/sing % | excerpt |\n|---:|---:|---:|---:|---|---:|---|\n")
        for a, b, code in runs:
            t_a, t_b = a * TICK_S, min(duration, b * TICK_S)
            if t_b - t_a < 0.5:
                continue
            sub = ticks[a:b]
            mu = 100.0 * sum(1 for r in sub if ((r.get("w15_mu") if r.get("w15_mu") is not None else r["mu_frac"]) >= 0.5)) / max(1, len(sub))
            si = 100.0 * sum(1 for r in sub if ((r.get("w15_si") if r.get("w15_si") is not None else r["si_frac"]) >= 0.5)) / max(1, len(sub))
            ex = []
            for seg in ordered:
                if seg["kind"] in main_kinds and float(seg["end"]) > t_a and float(seg["start"]) < t_b:
                    ex.append((seg.get("en") or seg["source"] or "").replace("\n", " "))
            exc = " / ".join(ex)[:220].replace("|", "/")
            fh.write(f"| {fmt_time(t_a)[3:]} | {fmt_time(t_b)[3:]} | {t_b - t_a:.1f}s | {code} | {LABELS[code]} | "
                     f"mu {mu:.0f}% / si {si:.0f}% | {exc} |\n")
    summary = {
        "clip": str(args.clip), "out_dir": str(out_dir), "duration_s": round(duration, 3),
        "ticks": n_ticks, "asr_model": src.get("model"), "policy": src.get("policy"),
        "mt_model": args.mt_model, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "segments_total": len(segs),
        "segments_by_kind": dict(Counter(s["kind"] for s in segs)),
        "label_seconds": {str(k): round(totals.get(k, 0) * TICK_S, 2) for k in range(6)},
        "label_percent": {str(k): round(100.0 * totals.get(k, 0) / max(1, n_ticks), 2) for k in range(6)},
        "labels": LABELS,
        "files": ["timeline.csv", "timeline.txt", "sections.md", "transcript.txt", "transcript.en.srt",
                  "transcript.bilingual.srt", "transcript.jsonl", "uncertain.txt", "summary.json"],
    }
    atomic_write_json(out_dir / "summary.json", summary)
    log(f"ASSEMBLE: wrote timeline.csv/txt, sections.md, transcript files under {out_dir}")
    log(f"ASSEMBLE: labels % = {summary['label_percent']}")


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--installed-root", default=r"D:\AI\Audio\Zen-Audio")
    ap.add_argument("--hf-home", default=str(DEFAULT_HF_HOME))
    ap.add_argument("--stage", default="all", choices=("asr", "translate", "firered", "harmochrono", "assemble", "all"))
    ap.add_argument("--asr-model", default="large-v3")
    ap.add_argument("--language", default="ar")
    ap.add_argument("--mt-model", default="7B", choices=("7B", "1.8B", "30B"))
    ap.add_argument("--mt-temperature", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--slice-seconds", type=float, default=None, help="debug: only the first N seconds")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if not Path(args.clip).exists():
        raise SystemExit(f"clip missing: {args.clip}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"clip": str(args.clip), "slice_seconds": args.slice_seconds, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not (out_dir / "meta.json").exists():
        atomic_write_json(out_dir / "meta.json", meta)
    stages = ["asr", "translate", "firered", "harmochrono", "assemble"] if args.stage == "all" else [args.stage]
    if "harmochrono" in stages:
        preactivate_gpu_overlay(args.installed_root)
    log(f"baseline stages: {stages} -> {out_dir}")
    for st in stages:
        t0 = time.time()
        if st == "asr":
            stage_asr(args)
        elif st == "translate":
            stage_translate(args)
        elif st == "firered":
            stage_firered(args)
        elif st == "harmochrono":
            stage_harmochrono(args)
        elif st == "assemble":
            stage_assemble(args)
        log(f"stage {st} done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
