#!/usr/bin/env python3
"""Offline refinement pipeline: exact chunker replay, conservative auto-labels, policy eval.

Subcommands:
  build  Extract exact chunker/worker-merge chunks from a capture_stream session into a manifest.
  label  Auto-label manifest clips (Silero VAD + cross-model transcript agreement).
  run    Run a versioned WhisperPolicy + text guard over manifest clips and report metrics.

All paths are CLI arguments; no workstation-specific defaults are stored in the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from chunker import OverlapState, _VadChunker, chunk_ramp_limits  # noqa: E402
from replay_capture import load_segments  # noqa: E402
from text_guard import TextGuardState, collapse_repeats  # noqa: E402
from bench_guard import enforce_benchmark_allowed  # noqa: E402
from language_state import LanguageState  # noqa: E402
from transcribe_policy import (  # noqa: E402
    WhisperPolicy, get_whisper_policy, policy_call_kwargs, transcribe_with_policy,
    vad_speech_seconds,
)

SAMPLE_RATE = 16000
DEFAULT_CHUNKER = {
    "threshold": 0.003,
    "silence": 2.0,
    "maxseg": 9.0,
    "minseg": 0.8,
    "ramp_up": True,
    "merge_min": 2.2,
    "idle_flush": 0.9,
    "hold_cap": 9.0,
}

# Reference decode policy for auto-labeling: VAD-trimmed but no confidence gate, so labels do not
# inherit the thresholds of the policy under evaluation.
LABEL_POLICY = WhisperPolicy(
    policy_id="LABEL",
    vad_filter=True,
    retry_vad_filter=True,
    confidence_gate=False,
    retry_mode="duration_scaled",
    emit_guard_logs=False,
)

_STOP = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "from", "by",
    "with", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those", "it",
    "as", "we", "you", "they", "he", "she", "i", "his", "her", "their", "our", "your",
}


# ---------------------------------------------------------------- audio I/O / capture stream
def read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as z:
        if z.getnchannels() != 1 or z.getsampwidth() != 2:
            raise RuntimeError(f"expected mono 16-bit WAV: {path}")
        sr = z.getframerate()
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"expected {SAMPLE_RATE} Hz WAV, got {sr}: {path}")
        raw = z.readframes(z.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def write_wav16(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as z:
        z.setnchannels(1)
        z.setsampwidth(2)
        z.setframerate(SAMPLE_RATE)
        z.writeframes(pcm.tobytes())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_capture_blocks(capture_dir: Path, *, max_seconds: float | None = None,
                        block_samples: int = 320):
    """Yield mono float32 20 ms blocks across capture segments (cumulative stream frames)."""
    sd = Path(capture_dir)
    session, segments = load_segments(sd)
    sr = int(session.get("sample_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"capture session sample rate must be {SAMPLE_RATE}, got {sr}")
    remaining = None if max_seconds is None else max(0, int(round(max_seconds * sr)))
    carry = np.empty(0, dtype=np.float32)
    for seg in segments:
        wav_path = sd / seg["file"]
        with wave.open(str(wav_path), "rb") as z:
            if z.getnchannels() != 1 or z.getsampwidth() != 2:
                raise RuntimeError(f"expected mono 16-bit capture segment: {wav_path}")
            if z.getframerate() != SAMPLE_RATE:
                raise RuntimeError(f"capture sample rate mismatch in {wav_path}")
            n_total = z.getnframes()
            if remaining is not None:
                n_total = min(n_total, remaining)
            got = 0
            while got < n_total:
                want = min(1 << 18, n_total - got)
                raw = z.readframes(want)
                if not raw:
                    break
                data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                got += len(data)
                if remaining is not None:
                    remaining -= len(data)
                buf = np.concatenate([carry, data]) if len(carry) else data
                off = 0
                while off + block_samples <= len(buf):
                    yield buf[off:off + block_samples]
                    off += block_samples
                carry = buf[off:].copy()
            if remaining is not None and remaining <= 0:
                break
    if len(carry):
        pad = np.zeros(block_samples - len(carry), dtype=np.float32)
        yield np.concatenate([carry, pad])


def collect_raw_chunks(capture_dir: Path, cfg: dict | None = None,
                       max_seconds: float | None = None) -> tuple[dict, list[dict], dict]:
    """Run the real _VadChunker over capture audio; return (session, raw chunk metadata, s)."""
    conf = dict(DEFAULT_CHUNKER)
    if cfg:
        conf.update(cfg)
    sd = Path(capture_dir)
    session, _segments = load_segments(sd)
    ramp = (chunk_ramp_limits(conf["maxseg"], conf["silence"])
            if conf.get("ramp_up", True) else ())
    raw: list[dict] = []
    pos = [0]

    def emit(seg, max_cut, meta=None):
        end = pos[0]
        n = len(seg)
        rms = float(np.sqrt(np.mean(np.square(seg)))) if n else 0.0
        raw.append({
            "range": [end - n, end],
            "max_cut": bool(max_cut),
            "emit_s": end / float(SAMPLE_RATE),
            "rms": rms,
        })

    ch = _VadChunker(float(conf["threshold"]), float(conf["silence"]), float(conf["maxseg"]),
                     float(conf["minseg"]), lambda _v: None, emit=emit, log=None, ramp=ramp)
    for block in iter_capture_blocks(sd, max_seconds=max_seconds,
                                     block_samples=320):
        pos[0] += len(block)
        ch.push(block)

    total_frames = pos[0]
    total_s = total_frames / float(SAMPLE_RATE)
    return session, raw, {"chunker": conf, "total_frames": total_frames, "total_s": total_s}


def merge_raw_chunks(raw_chunks: list[dict], cfg: dict | None = None) -> list[dict]:
    """Reproduce the worker's short-fragment merging + idle flush over raw chunker emissions."""
    conf = dict(DEFAULT_CHUNKER)
    if cfg:
        conf.update(cfg)
    merge_min = float(conf["merge_min"])
    idle_flush = float(conf["idle_flush"])
    hold_cap = float(conf["hold_cap"])
    merged: list[dict] = []
    pending: list[dict] = []

    def flush():
        nonlocal pending
        if not pending:
            return
        ranges = [tuple(r["range"]) for r in pending]
        lengths = [b - a for a, b in ranges]
        dur = sum(lengths) / float(SAMPLE_RATE)
        weights = np.array(lengths, dtype=np.float64)
        rms_vals = np.array([r["rms"] for r in pending], dtype=np.float64)
        rms = float(np.sqrt(np.sum(weights * rms_vals ** 2) / max(1.0, weights.sum())))
        merged.append({
            "ranges": ranges,
            "dur_s": round(dur, 4),
            "start_s": round(ranges[0][0] / float(SAMPLE_RATE), 3),
            "end_s": round(ranges[-1][1] / float(SAMPLE_RATE), 3),
            "max_cut": bool(pending[-1]["max_cut"]),
            "raw_chunks": len(pending),
            "rms": round(rms, 6),
        })
        pending = []

    for item in raw_chunks:
        if pending and (float(item["emit_s"]) - float(pending[-1]["emit_s"])) >= idle_flush:
            flush()
        pending.append(item)
        dur = sum(b - a for a, b in (r["range"] for r in pending)) / float(SAMPLE_RATE)
        if dur >= merge_min or dur >= hold_cap:
            flush()
    flush()
    return merged


def read_absolute_ranges(capture_dir: Path, ranges: list[tuple[int, int]]) -> np.ndarray:
    """Read absolute cumulative stream sample ranges from capture WAV segments."""
    sd = Path(capture_dir)
    session, segments = load_segments(sd)
    sr = int(session.get("sample_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"capture sample rate must be {SAMPLE_RATE}")
    spans = []
    cur = 0
    for seg in segments:
        frames = int(seg.get("frames", 0))
        if frames <= 0:
            path = sd / seg["file"]
            with wave.open(str(path), "rb") as z:
                frames = z.getnframes()
        spans.append((cur, cur + frames, seg["file"]))
        cur += frames
    total = cur
    out = []
    for a, b in ranges:
        a = max(0, min(total, int(a)))
        b = max(a, min(total, int(b)))
        while a < b:
            span = next((s for s in spans if s[0] <= a < s[1]), None)
            if span is None:
                break
            s0, s1, rel = span
            take = min(b, s1) - a
            with wave.open(str(sd / rel), "rb") as z:
                z.setpos(a - s0)
                raw = z.readframes(take)
            out.append(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
            a += take
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------- manifest build
def load_event_flags(capture_dir: Path, start_epoch: float) -> list[tuple[float, tuple[str, ...]]]:
    ep = Path(capture_dir) / "events.jsonl"
    if not ep.exists():
        return []
    out = []
    for line in ep.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        flags = tuple(ev.get("flags") or [])
        if not flags:
            continue
        off = ev.get("offset_s")
        if off is None and ev.get("seen_epoch") is not None:
            off = float(ev["seen_epoch"]) - start_epoch
        if off is not None:
            out.append((float(off), flags))
    return out


def _stratified_sample(items: list[dict], n: int, rng: random.Random,
                       key: str = "start_s") -> list[dict]:
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    ordered = sorted(items, key=lambda c: (float(c.get(key, 0.0)), c.get("end_s", 0.0)))
    bins = np.array_split(np.arange(len(ordered)), n)
    return [ordered[int(rng.choice(bin_))] for bin_ in bins if len(bin_)]


def attach_flag_tags(chunks: list[dict], events: list[tuple[float, tuple[str, ...]]]) -> None:
    for c in chunks:
        c["flag_tags"] = set()
    if not chunks:
        return
    ends = np.array([c["end_s"] for c in chunks], dtype=np.float64)
    order = np.argsort(ends)
    sorted_ends = ends[order]
    for off, flags in events:
        idx = int(np.searchsorted(sorted_ends, off))
        cand = []
        if idx < len(sorted_ends):
            cand.append(int(order[idx]))
        if idx > 0:
            cand.append(int(order[idx - 1]))
        if not cand:
            continue
        best = min(cand, key=lambda i: abs(float(ends[i]) - off))
        if abs(float(ends[best]) - off) <= 12.0:
            chunks[best]["flag_tags"].update(flags)


def select_chunks(chunks: list[dict], max_clips: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if len(chunks) <= max_clips:
        return sorted(chunks, key=lambda c: c["start_s"])
    target = int(max_clips)
    chosen_ids: set[int] = set()
    chosen: list[dict] = []
    for idx, c in enumerate(chunks):
        c["_idx"] = idx

    def add(cs):
        for c in cs:
            if c["_idx"] not in chosen_ids and len(chosen) < target:
                chosen_ids.add(c["_idx"])
                chosen.append(c)

    flagged = [c for c in chunks if c.get("flag_tags")]
    n_flagged = min(len(flagged), max(1, int(round(target * 0.35))))
    add(_stratified_sample(flagged, n_flagged, rng))

    # Low-RMS candidates per time stratum help obtain non-speech/music clips.
    n_low = min(len(chunks), max(1, int(round(target * 0.15))))
    ordered = sorted(chunks, key=lambda c: c["start_s"])
    bins = np.array_split(np.arange(len(ordered)), n_low)
    low_pick = []
    for b in bins:
        if len(b):
            low_pick.append(min((ordered[int(i)] for i in b), key=lambda c: c.get("rms", 1.0)))
    add(low_pick)

    remaining = [c for c in chunks if c["_idx"] not in chosen_ids]
    add(_stratified_sample(remaining, target - len(chosen), rng))
    # Fill any leftover from all chunks if strata skipped duplicates.
    if len(chosen) < target:
        rest = [c for c in chunks if c["_idx"] not in chosen_ids]
        add(rng.sample(rest, min(len(rest), target - len(chosen))))
    chosen.sort(key=lambda c: c["start_s"])
    for c in chosen:
        c.pop("_idx", None)
    return chosen


def build_manifest(capture_dir: Path, out_dir: Path, *, max_clips: int = 140,
                   seed: int = 20261227, max_seconds: float | None = None,
                   task: str = "translate", language: str = "ar",
                   chunker_cfg: dict | None = None) -> dict:
    sd = Path(capture_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    session, raw, meta = collect_raw_chunks(sd, chunker_cfg, max_seconds=max_seconds)
    merged = merge_raw_chunks(raw, chunker_cfg)
    start_epoch = float(session["started_epoch"])
    events = load_event_flags(sd, start_epoch)
    attach_flag_tags(merged, events)
    selected = select_chunks(merged, max_clips, seed)

    # Time-block split: first ~60% of the selected time span = dev, rest = holdout.
    min_t = min(c["start_s"] for c in selected) if selected else 0.0
    max_t = max(c["end_s"] for c in selected) if selected else 0.0
    cutoff_s = round(min_t + 0.60 * (max_t - min_t), 3)
    clips_dir = out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, c in enumerate(selected, 1):
        cid = f"c{i:04d}"
        audio = read_absolute_ranges(sd, c["ranges"])
        wav_rel = f"clips/{cid}.wav"
        wav_path = out / wav_rel
        write_wav16(wav_path, audio)
        t_abs = start_epoch + c["start_s"]
        clips.append({
            "id": cid,
            "split": "dev" if c["start_s"] < cutoff_s else "holdout",
            "start_s": c["start_s"],
            "end_s": c["end_s"],
            "dur_s": c["dur_s"],
            "clock": datetime.fromtimestamp(t_abs).strftime("%H:%M:%S"),
            "source_ranges": [list(r) for r in c["ranges"]],
            "max_cut": c["max_cut"],
            "raw_chunks": c["raw_chunks"],
            "rms": c["rms"],
            "flag_tags": sorted(c.get("flag_tags") or []),
            "label": "",
            "reference": "",
            "wav": wav_rel,
            "sha256": sha256_file(wav_path),
        })
    manifest = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "capture": {
            "started_at": session.get("started_at"),
            "started_epoch": start_epoch,
            "sample_rate": int(session.get("sample_rate", SAMPLE_RATE)),
            "total_s": round(meta["total_s"], 3),
        },
        "chunker": meta["chunker"],
        "selection": {"max_clips": max_clips, "seed": seed},
        "task": task,
        "language": language,
        "split": {
            "cutoff_s": cutoff_s,
            "dev": sum(1 for c in clips if c["split"] == "dev"),
            "holdout": sum(1 for c in clips if c["split"] == "holdout"),
        },
        "clips": clips,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- metrics / auto-label
def _tokens(text: str) -> list[str]:
    low = (text or "").lower()
    words = re.findall(r"\w+", low, flags=re.UNICODE)
    words = [w for w in words if w not in _STOP]
    if len(words) <= 1 and len(re.findall(r"\w", low)) > 12:
        chars = [ch for ch in low if ch.isalnum()]
        return ["".join(chars[i:i + 2]) for i in range(max(0, len(chars) - 1))]
    return words


def token_scores(ref: str, hyp: str) -> dict:
    r = _tokens(ref)
    h = _tokens(hyp)
    if not r or not h:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "ref_tokens": len(r), "hyp_tokens": len(h)}
    rc, hc = Counter(r), Counter(h)
    overlap = sum((rc & hc).values())
    p = overlap / max(1, len(h))
    rec = overlap / max(1, len(r))
    f1 = (2 * p * rec / (p + rec)) if (p + rec) else 0.0
    return {"precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "ref_tokens": len(r), "hyp_tokens": len(h)}


def mt_base_prompt(text: str, target_name: str = "English", glossary_prefix: str = "") -> str:
    """Exact production `mt_translate` prompt text (before optional glossary prefix semantics)."""
    base = ("Translate the following text into " + target_name +
            ". Note that you should only output the translated result without any additional explanation:\n\n" + text)
    return (glossary_prefix or "") + base


def mt_request_body(text: str, target_name: str = "English", temperature: float = 0.7,
                    glossary_prefix: str = "") -> dict:
    """Exact production `mt_translate` HTTP JSON body (default temperature 0.7, top_p .6, top_k 20)."""
    return {"messages": [{"role": "user", "content": mt_base_prompt(text, target_name, glossary_prefix)}],
            "temperature": float(temperature), "top_p": 0.6, "top_k": 20,
            "max_tokens": max(64, min(512, len(text) * 3)), "stream": False}


def mt_translate_http(text: str, mt_url: str, *, target_name: str = "English",
                      temperature: float = 0.7, timeout: float = 20.0, session=None) -> str:
    """Translate via a running llama-server OpenAI chat endpoint using production mt_translate rules.

    Optional API key is read from env `OPENDUB_MT_API_KEY` (never logged). Caller is responsible for
    calling `enforce_benchmark_allowed(needs_gpu=True)` before using a GPU-backed server.
    """
    import os
    import requests
    client = session if session is not None else requests
    api_key = os.environ.get("OPENDUB_MT_API_KEY", "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = client.post(mt_url.rstrip("/") + "/v1/chat/completions",
                    json=mt_request_body(text, target_name, temperature),
                    timeout=float(timeout), headers=headers)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {str(getattr(r, 'text', ''))[:120]}")
    j = r.json()
    return (j["choices"][0]["message"].get("content") or "").strip()


def _load_model(model: str, device: str, compute_type: str):
    is_cuda = str(device).lower() == "cuda"
    enforce_benchmark_allowed(needs_gpu=is_cuda, cpu_threads=1 if is_cuda else 4)
    from faster_whisper import WhisperModel
    return WhisperModel(model, device=device, compute_type=compute_type)


def assign_label(vad_s: float, dur_s: float, outputs: dict[str, str], models: list[str],
                 min_speech_s: float = 0.55, min_agreement: float = 0.45):
    """Conservative auto-label: VAD for non-speech, reference + at least one other model for speech."""
    ref_model = "large-v3" if "large-v3" in models else models[0]
    others = [m for m in models if m != ref_model]
    evidence = {
        "vad_speech_s": round(float(vad_s), 3),
        "vad_fraction": round(float(vad_s) / max(0.01, float(dur_s)), 3),
        "model_outputs": {m: outputs.get(m, "") for m in models},
    }
    if float(vad_s) <= max(0.25, 0.05 * float(dur_s)):
        return "non_speech", "", "low_vad_speech", evidence
    ref_text = (outputs.get(ref_model) or "").strip()
    nonempty = [m for m in models if len((outputs.get(m) or "").strip()) >= 2]
    sims = {}
    if ref_text:
        for m in others:
            if len((outputs.get(m) or "").strip()) >= 2:
                sims[m] = token_scores(ref_text, outputs[m])["f1"]
    evidence["agreement_f1"] = sims
    if ref_text and len(nonempty) >= 2 and sims and max(sims.values()) >= min_agreement \
            and float(vad_s) >= float(min_speech_s):
        return "speech", ref_text, "vad_speech_and_model_agreement", evidence
    if not ref_text:
        return "disputed", "", "empty_reference_output", evidence
    if len(nonempty) < 2:
        return "disputed", "", "empty_model_output", evidence
    return "disputed", "", "low_model_agreement", evidence


def label_manifest(manifest_path: Path, *, models: list[str], device: str = "cuda",
                   compute_type: str = "float16", min_speech_s: float = 0.55,
                   min_agreement: float = 0.45, out_manifest: Path | None = None,
                   reuse_outputs: bool = False) -> dict:
    mp = Path(manifest_path).resolve()
    base = mp.parent
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    task = manifest.get("task", "translate")
    language = manifest.get("language", "ar")
    ref_model = "large-v3" if "large-v3" in models else models[0]

    texts: dict[str, dict[str, str]] = {m: {} for m in models}
    vad_by_id: dict[str, float] = {}
    if reuse_outputs:
        for c in clips:
            ev = c.get("label_evidence") or {}
            if "vad_speech_s" in ev:
                vad_by_id[c["id"]] = float(ev["vad_speech_s"])
                for m in models:
                    texts[m][c["id"]] = str((ev.get("model_outputs") or {}).get(m, ""))
    else:
        # Independent Silero VAD speech duration per clip.
        for c in clips:
            audio = read_wav16(base / c["wav"])
            vad_by_id[c["id"]] = round(vad_speech_seconds(audio), 3)
        # Collect raw transcripts from each model sequentially (free VRAM between models).
        for model in models:
            wm = _load_model(model, device, compute_type)
            try:
                for c in clips:
                    audio = read_wav16(base / c["wav"])
                    res = transcribe_with_policy(wm, audio, task=task, language=language,
                                                 model_name=model, policy=LABEL_POLICY)
                    texts[model][c["id"]] = res.text
            finally:
                del wm

    counts = Counter()
    for c in clips:
        if c["id"] not in vad_by_id:
            raise RuntimeError(f"missing VAD evidence for {c['id']} (cannot reuse outputs)")
        out = {m: texts[m].get(c["id"], "") for m in models}
        label, reference, reason, evidence = assign_label(
            vad_by_id[c["id"]], float(c.get("dur_s", 0.0)), out, models,
            min_speech_s, min_agreement)
        c["label"] = label
        c["reference"] = reference
        c["label_reason"] = reason
        c["label_evidence"] = evidence
        counts[label] += 1
    manifest["labeling"] = {
        "models": models,
        "device": device,
        "compute_type": compute_type,
        "reference_model": ref_model,
        "min_speech_s": min_speech_s,
        "min_agreement": min_agreement,
        "rule": "speech requires VAD >= min_speech_s and >=2 nonempty models with max ref/other agreement_f1 >= min_agreement",
        "counts": dict(counts),
        "labeled_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = Path(out_manifest).resolve() if out_manifest else mp
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest["labeling"]


def _segment_payload(s) -> dict:
    return {
        "text": str(getattr(s, "text", "") or ""),
        "no_speech_prob": float(getattr(s, "no_speech_prob", 0.0) or 0.0),
        "avg_logprob": float(getattr(s, "avg_logprob", 0.0) or 0.0),
        "compression_ratio": float(getattr(s, "compression_ratio", 0.0) or 0.0),
        "start": float(getattr(s, "start", 0.0) or 0.0),
        "end": float(getattr(s, "end", 0.0) or 0.0),
    }


def cache_decodes(manifest_path: Path, *, models: list[str], device: str = "cuda",
                  compute_type: str = "float16", out_dir: Path) -> dict:
    """Cache raw first-pass + forced-retry segments per clip for threshold sweeps (B1 call config)."""
    mp = Path(manifest_path).resolve()
    base = mp.parent
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    task = manifest.get("task", "translate")
    language = manifest.get("language", "ar")
    policy = get_whisper_policy("B1")
    first_kw = policy_call_kwargs(policy, task=task, language=language, retry=False)
    retry_kw = policy_call_kwargs(policy, task=task, language=language, retry=True)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in models:
        wm = _load_model(model, device, compute_type)
        clips_out = {}
        try:
            for c in manifest.get("clips", []):
                audio = read_wav16(base / c["wav"])
                t0 = time.time()
                it1, _info1 = wm.transcribe(audio, **first_kw)
                first = [_segment_payload(s) for s in it1]
                t1 = time.time() - t0
                t0 = time.time()
                it2, _info2 = wm.transcribe(audio, **retry_kw)
                retry = [_segment_payload(s) for s in it2]
                t2 = time.time() - t0
                clips_out[c["id"]] = {
                    "dur_s": len(audio) / float(SAMPLE_RATE),
                    "first": first,
                    "retry": retry,
                    "first_s": round(t1, 4),
                    "retry_s": round(t2, 4),
                }
        finally:
            del wm
        payload = {
            "schema": 1,
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "task": task,
            "language": language,
            "policy_call_config": "B1",
            "first_kwargs": first_kw,
            "retry_kwargs": retry_kw,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "clips": clips_out,
        }
        fp = out_dir / f"decodes_{model}_{device}_{compute_type}.json"
        fp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary.append({"model": model, "path": str(fp), "clips": len(clips_out)})
    return {"models": summary}


def run_sequence(capture_dir: Path, *, policy_id: str, model: str, device: str = "cuda",
                 compute_type: str = "float16", start_s: float = 0.0,
                 end_s: float | None = None, overlap_s: float = 0.3,
                 out_path: Path | None = None, max_seconds: float | None = None,
                 task: str = "translate", language: str | None = "ar",
                 collapse_enabled: bool = True, lang_lock: bool = False,
                 mt_mode: str = "none", mt_map_path=None, mt_url: str = "",
                 mt_target_name: str = "English", mt_temperature: float = 0.7,
                 mt_timeout: float = 20.0, verbose_language: bool = False) -> dict:
    """Run a policy over consecutive merged chunks with shared worker TextGuardState.

    TTS is stubbed (successful enqueue), so cross-chunk state mirrors the text side of the worker.
    Pass task="transcribe" to mirror live transcribe -> Hy-MT3 (guards run on source-language text);
    historical default task="translate" mirrors the older direct-Whisper-translate path.
    language="auto" uses shared LanguageState hysteresis (lang_lock controls locked vs unlocked);
    language=None passes raw Whisper language=None without hysteresis.
    mt_mode: "none" (default, guards only), "map" (offline JSON {source: translation}), or
    "http" (running llama-server at mt_url using exact production mt_translate request body).
    With MT enabled, failed/empty MT results do NOT update `recent` (live worker parity).
    """
    sd = Path(capture_dir).resolve()
    duration = end_s if end_s is not None else max_seconds
    session, raw, meta = collect_raw_chunks(sd, max_seconds=duration)
    merged = merge_raw_chunks(raw)
    chunks = [c for c in merged if c["end_s"] > start_s and (end_s is None or c["start_s"] < end_s)]
    policy = get_whisper_policy(policy_id)
    overlap_n = int(round(max(0.0, overlap_s) * SAMPLE_RATE))
    text_guards = TextGuardState(policy, overlap_samples=overlap_n,
                                 collapse_enabled=collapse_enabled)
    lang_state = (LanguageState("auto", verbose=verbose_language)
                  if isinstance(language, str) and language.strip().lower() == "auto" else None)
    if mt_mode not in ("none", "map", "http"):
        raise ValueError(f"unknown mt_mode: {mt_mode}")
    mt_map = {}
    if mt_mode == "map":
        raw_map = json.loads(Path(mt_map_path).read_text(encoding="utf-8"))
        if isinstance(raw_map, dict) and isinstance(raw_map.get("translations"), dict):
            raw_map = raw_map["translations"]
        if not isinstance(raw_map, dict):
            raise ValueError("mt_map JSON must be an object mapping source text to translation")
        mt_map = raw_map
    mt_guard_checked = False
    mt_http_session = None
    mt_attempts = 0
    mt_time_total = 0.0
    wm = _load_model(model, device, compute_type)
    outputs = []
    counts = Counter()
    try:
        for c in chunks:
            overlap_tail, _prev_text = text_guards.take_overlap()
            audio = read_absolute_ranges(sd, c["ranges"])
            base_audio = audio
            if overlap_tail is not None and len(overlap_tail):
                audio = np.concatenate([overlap_tail, audio])
            logs = []
            if lang_state is not None:
                use_language, _lock_now = lang_state.prepare_chunk(
                    wm, audio, len(audio) / float(SAMPLE_RATE), lang_lock_cfg=lang_lock, log=logs.append)
                offer_info = lang_state.callback(log=logs.append)
            else:
                use_language = language
                offer_info = None
            t0 = time.time()
            res = transcribe_with_policy(wm, audio, task=task, language=use_language,
                                         model_name=model, policy=policy, log=logs.append,
                                         on_first_info=offer_info, base_audio=base_audio)
            elapsed = time.time() - t0
            rec = {
                "start_s": c["start_s"], "end_s": c["end_s"], "dur_s": round(len(audio) / float(SAMPLE_RATE), 3),
                "max_cut": c["max_cut"], "policy_text": res.text, "logs": logs,
                "retry_used": res.retry_used, "elapsed_s": round(elapsed, 4),
                "status": "emitted", "text": "", "removed_overlap": "", "collapsed": 0,
                "language_used": use_language,
                "detected_language": (getattr(res.info, "language", None) if res.info is not None else None),
                "skipped_low_speech": res.skipped_low_speech, "vad_speech_s": res.vad_speech_s,
            }
            counts["chunks"] += 1
            if res.retry_used:
                counts["retry_used"] += 1
            text_guards.collapse_enabled = bool(collapse_enabled)
            gd = text_guards.evaluate(res.text, combined_audio=audio,
                                      seg_is_max_cut=bool(c["max_cut"]),
                                      now=float(c.get("end_s", 0.0)), dur_s=rec["dur_s"])
            rec["collapsed"] = gd.n_rep
            rec["removed_overlap"] = gd.removed_overlap
            rec["guard_logs"] = gd.logs
            if gd.n_rep:
                counts["repetition_collapsed"] += 1
            if gd.removed_overlap:
                counts["overlap_removed"] += 1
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
                rec["text"] = gd.text
                if mt_mode == "none":
                    text_guards.note_emitted(gd.norm)
                    counts["emitted"] += 1
                else:
                    mt_text, mt_err, mt_missing = "", "", False
                    if mt_mode == "map":
                        if gd.text in mt_map:
                            mt_text = str(mt_map.get(gd.text) or "").strip()
                        else:
                            mt_missing = True
                    elif mt_mode == "http":
                        if not mt_guard_checked:
                            enforce_benchmark_allowed(needs_gpu=True)
                            mt_guard_checked = True
                        if mt_http_session is None:
                            import requests
                            mt_http_session = requests.Session()
                        mt_attempts += 1
                        tm0 = time.time()
                        try:
                            mt_text = mt_translate_http(
                                gd.text, mt_url, target_name=mt_target_name,
                                temperature=mt_temperature, timeout=mt_timeout,
                                session=mt_http_session)
                        except Exception as exc:
                            mt_err = str(exc)[:200]
                        dt_mt = time.time() - tm0
                        mt_time_total += dt_mt
                        rec["mt_wall_s"] = round(dt_mt, 4)
                    rec["mt_text"] = mt_text
                    if mt_err:
                        rec["status"] = "mt_error"
                        rec["mt_error"] = mt_err
                        counts["mt_error"] += 1
                    elif not mt_text:
                        rec["status"] = "mt_empty"
                        counts["mt_empty"] += 1
                        if mt_missing:
                            rec["mt_missing"] = True
                            counts["mt_missing"] += 1
                    else:
                        text_guards.note_emitted(gd.norm)
                        counts["emitted"] += 1
            outputs.append(rec)
    finally:
        del wm
    summary = {
        "policy": policy.policy_id, "model": model, "device": device, "compute_type": compute_type,
        "start_s": start_s, "end_s": end_s if end_s is not None else meta["total_s"],
        "overlap_s": overlap_s, "counts": dict(counts),
        "emitted": counts["emitted"],
        "task": task, "language": language, "lang_lock": bool(lang_lock),
        "collapse_enabled": bool(collapse_enabled),
        "mt": {"mode": mt_mode,
               "target_name": mt_target_name if mt_mode != "none" else None,
               "temperature": (float(mt_temperature) if mt_mode != "none" else None),
               "http_calls": mt_attempts,
               "mean_http_s": (round(mt_time_total / mt_attempts, 4) if mt_attempts else None)},
    }
    payload = {"summary": summary, "chunks": outputs}
    if out_path:
        Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    return payload


def summarize_results(manifest: dict, results: list[dict]) -> dict:
    by_id = {c["id"]: c for c in manifest.get("clips", [])}
    counts = Counter()
    non_speech_total = non_speech_false = 0
    speech_total = speech_empty = 0
    speech_f1 = []
    speech_recall = []
    dev = holdout = None
    for split in ("dev", "holdout"):
        subset = [r for r in results if by_id.get(r["clip_id"], {}).get("split") == split]
        stats = {"clips": len(subset)}
        ns = [r for r in subset if by_id.get(r["clip_id"], {}).get("label") == "non_speech"]
        sp = [r for r in subset if by_id.get(r["clip_id"], {}).get("label") == "speech"]
        stats["non_speech_total"] = len(ns)
        stats["non_speech_false_dub"] = sum(1 for r in ns if r.get("text", "").strip())
        stats["speech_total"] = len(sp)
        stats["speech_empty"] = sum(1 for r in sp if not r.get("text", "").strip())
        if sp:
            stats["speech_mean_f1"] = round(sum(r.get("ref_f1", 0.0) for r in sp) / len(sp), 4)
            stats["speech_mean_recall"] = round(sum(r.get("ref_recall", 0.0) for r in sp) / len(sp), 4)
        stats["disputed"] = len([r for r in subset if by_id.get(r["clip_id"], {}).get("label") == "disputed"])
        stats["mean_elapsed_s"] = round(sum(r.get("elapsed_s", 0.0) for r in subset) / max(1, len(subset)), 4)
        if split == "dev":
            dev = stats
        else:
            holdout = stats
    for c in manifest.get("clips", []):
        counts[c.get("label") or "unlabeled"] += 1
        r = next((x for x in results if x["clip_id"] == c["id"]), None)
        if not r:
            continue
        if c.get("label") == "non_speech":
            non_speech_total += 1
            non_speech_false += 1 if r.get("text", "").strip() else 0
        elif c.get("label") == "speech":
            speech_total += 1
            if not r.get("text", "").strip():
                speech_empty += 1
            speech_f1.append(r.get("ref_f1", 0.0))
            speech_recall.append(r.get("ref_recall", 0.0))
    return {
        "clips": len(results),
        "labels": dict(counts),
        "non_speech_total": non_speech_total,
        "non_speech_false_dub": non_speech_false,
        "non_speech_false_dub_rate": round(non_speech_false / max(1, non_speech_total), 4),
        "speech_total": speech_total,
        "speech_empty": speech_empty,
        "speech_missed_rate": round(speech_empty / max(1, speech_total), 4),
        "speech_mean_f1": round(sum(speech_f1) / len(speech_f1), 4) if speech_f1 else None,
        "speech_mean_recall": round(sum(speech_recall) / len(speech_recall), 4) if speech_recall else None,
        "mean_elapsed_s": round(sum(r.get("elapsed_s", 0.0) for r in results) / max(1, len(results)), 4),
        "dev": dev,
        "holdout": holdout,
    }


def run_manifest(manifest_path: Path, *, policy_id: str, model: str, device: str = "cuda",
                 compute_type: str = "float16", out_path: Path | None = None,
                 trace_jsonl: Path | None = None, use_collapse: bool = True) -> dict:
    mp = Path(manifest_path).resolve()
    base = mp.parent
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    policy = get_whisper_policy(policy_id)
    task = manifest.get("task", "translate")
    language = manifest.get("language", "ar")
    wm = _load_model(model, device, compute_type)
    results = []
    trace_lines = []
    try:
        for c in manifest.get("clips", []):
            audio = read_wav16(base / c["wav"])
            logs = []
            t0 = time.time()
            res = transcribe_with_policy(wm, audio, task=task, language=language,
                                         model_name=model, policy=policy, log=logs.append)
            elapsed = time.time() - t0
            text = res.text
            collapsed = text
            n_rep = 0
            if use_collapse and text:
                collapsed, n_rep = collapse_repeats(
                    text, refined=getattr(policy, "repetition_refinement", False))
            ref = c.get("reference") or ""
            sc = token_scores(ref, collapsed) if ref else None
            rec = {
                "clip_id": c["id"],
                "split": c.get("split"),
                "label": c.get("label"),
                "text": collapsed,
                "policy_text": text,
                "collapsed_count": n_rep,
                "retry_used": res.retry_used,
                "retry_accepted": res.retry_accepted,
                "retry_rejected_reason": res.retry_rejected_reason,
                "retry_dropped_segments": res.retry_dropped_segments,
                "dropped_segments": res.dropped_segments,
                "first_segments": len(res.first_segments),
                "retry_segments": len(res.retry_segments),
                "elapsed_s": round(elapsed, 4),
                "logs": logs,
                "skipped_low_speech": res.skipped_low_speech,
                "vad_speech_s": res.vad_speech_s,
                "ref_f1": sc["f1"] if sc else None,
                "ref_recall": sc["recall"] if sc else None,
                "ref_precision": sc["precision"] if sc else None,
            }
            results.append(rec)
            if trace_jsonl:
                tr = dict(rec)
                tr["policy_id"] = policy.policy_id
                tr["model"] = model
                tr["segments"] = [
                    {"text": str(getattr(s, "text", "")),
                     "no_speech_prob": float(getattr(s, "no_speech_prob", 0.0) or 0.0),
                     "avg_logprob": float(getattr(s, "avg_logprob", 0.0) or 0.0),
                     "compression_ratio": float(getattr(s, "compression_ratio", 0.0) or 0.0)}
                    for s in list(res.first_segments) + list(res.retry_segments)
                ]
                trace_lines.append(json.dumps(tr, ensure_ascii=False))
    finally:
        del wm
    summary = summarize_results(manifest, results)
    payload = {
        "schema": 1,
        "policy": policy.policy_id,
        "model": model,
        "device": device,
        "compute_type": compute_type,
        "task": task,
        "language": language,
        "manifest": str(mp.name),
        "ran_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "clips": results,
    }
    if out_path:
        Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    if trace_jsonl:
        Path(trace_jsonl).write_text("\n".join(trace_lines) + ("\n" if trace_lines else ""),
                                     encoding="utf-8")
    return payload


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline exact-chunk Whisper refinement pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build manifest + exact chunk WAVs from a capture session")
    b.add_argument("--capture-dir", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--max-clips", type=int, default=140)
    b.add_argument("--seed", type=int, default=20261227)
    b.add_argument("--max-seconds", type=float, default=None)
    b.add_argument("--task", default="translate")
    b.add_argument("--language", default="ar")

    l = sub.add_parser("label", help="auto-label manifest clips via VAD + cross-model consensus")
    l.add_argument("--manifest", required=True)
    l.add_argument("--models", default="large-v3,medium,small")
    l.add_argument("--device", default="cuda")
    l.add_argument("--compute-type", default="float16")
    l.add_argument("--min-speech-s", type=float, default=0.55)
    l.add_argument("--min-agreement", type=float, default=0.45)
    l.add_argument("--reuse-outputs", action="store_true",
                   help="reapply label rules to stored VAD/model outputs (no GPU inference)")

    r = sub.add_parser("run", help="run a WhisperPolicy + text guards over manifest clips")
    r.add_argument("--manifest", required=True)
    r.add_argument("--policy", default="B1")
    r.add_argument("--model", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--compute-type", default="float16")
    r.add_argument("--out", default="")
    r.add_argument("--trace-jsonl", default="")
    r.add_argument("--no-collapse", action="store_true")

    c = sub.add_parser("cache", help="cache raw first/retry decode segments for threshold sweeps")
    c.add_argument("--manifest", required=True)
    c.add_argument("--models", default="small,medium,large-v3")
    c.add_argument("--device", default="cuda")
    c.add_argument("--compute-type", default="float16")
    c.add_argument("--out-dir", required=True)

    s = sub.add_parser("sequence", help="replay consecutive chunks with overlap/duplicate/repetition guards")
    s.add_argument("--capture-dir", required=True)
    s.add_argument("--policy", default="B2")
    s.add_argument("--model", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--compute-type", default="float16")
    s.add_argument("--start-s", type=float, default=0.0)
    s.add_argument("--end-s", type=float, default=None)
    s.add_argument("--overlap-s", type=float, default=0.3)
    s.add_argument("--out", default="")
    s.add_argument("--task", choices=("translate", "transcribe"), default="translate",
                   help="Whisper task (default translate for historical parity; use transcribe for live transcribe->Hy-MT3)")
    s.add_argument("--language", default="ar", help="Whisper source language, or auto (LanguageState hysteresis; default ar)")
    s.add_argument("--lang-lock", action="store_true", help="with --language auto, lock language on first confident detection")
    s.add_argument("--no-collapse", action="store_true", help="disable collapse_repeats like cfg collapse_repeats=False")
    s.add_argument("--mt-mode", choices=("none", "map", "http"), default="none", help="post-guard MT stage (default none)")
    s.add_argument("--mt-map", default="", help="JSON file mapping source text -> translation for --mt-mode map")
    s.add_argument("--mt-url", default="", help="base URL of running llama-server for --mt-mode http (API key via env OPENDUB_MT_API_KEY)")
    s.add_argument("--mt-target-name", default="English", help="full target language name for MT prompt (default English)")
    s.add_argument("--mt-temperature", type=float, default=0.7, help="MT temperature for --mt-mode http (default 0.7 = production)")
    s.add_argument("--verbose-language", action="store_true",
                   help="log sub-threshold language candidates during unlocked Auto (verbose; default off)")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        man = build_manifest(Path(args.capture_dir), Path(args.out_dir),
                             max_clips=args.max_clips, seed=args.seed,
                             max_seconds=args.max_seconds, task=args.task, language=args.language)
        print(json.dumps({"out": args.out_dir, "clips": len(man["clips"]),
                          "split": man["split"],
                          "flag_tagged": sum(1 for c in man["clips"] if c["flag_tags"])},
                         indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "label":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        info = label_manifest(Path(args.manifest), models=models, device=args.device,
                              compute_type=args.compute_type, min_speech_s=args.min_speech_s,
                              min_agreement=args.min_agreement,
                              reuse_outputs=args.reuse_outputs)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "run":
        payload = run_manifest(Path(args.manifest), policy_id=args.policy, model=args.model,
                               device=args.device, compute_type=args.compute_type,
                               out_path=Path(args.out) if args.out else None,
                               trace_jsonl=Path(args.trace_jsonl) if args.trace_jsonl else None,
                               use_collapse=not args.no_collapse)
        print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "cache":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        info = cache_decodes(Path(args.manifest), models=models, device=args.device,
                             compute_type=args.compute_type, out_dir=Path(args.out_dir))
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "sequence":
        payload = run_sequence(Path(args.capture_dir), policy_id=args.policy, model=args.model,
                               device=args.device, compute_type=args.compute_type,
                               start_s=args.start_s, end_s=args.end_s, overlap_s=args.overlap_s,
                               out_path=Path(args.out) if args.out else None,
                               task=args.task,
                               language=args.language, lang_lock=args.lang_lock,
                               collapse_enabled=not args.no_collapse,
                               mt_mode=args.mt_mode, mt_map_path=(args.mt_map or None),
                               mt_url=args.mt_url, mt_target_name=args.mt_target_name,
                               mt_temperature=args.mt_temperature,
                               verbose_language=args.verbose_language)
        print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
