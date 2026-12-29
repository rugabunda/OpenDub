#!/usr/bin/env python3
"""Evaluate the 150 indexed human-audit clips with standalone Hy-MT3 7B and 30B-A3B.

Pipeline (resumable, saved under --out):
  1. Whisper large-v3 transcribe (--policy, default B7; default language ar) each indexed WAV in an
     isolated child process, then apply policy-aware collapse_repeats; cache in cache/source.json.
  2. Standalone llama-server for Hy-MT3-7B-Q4_K_M (full GPU) -> English for every
     non-empty source; cache in cache/model_7B_Q4_K_M.json.
  3. Standalone llama-server for Hy-MT3-30B-A3B-Q4_K_M (CPU experts + 8192 MiB GPU
     expert cache) -> English for every non-empty source; cache in cache/model_30B_A3B_Q4_K_M.json.
  4. Build report.html (audio + existing evidence + source + both model outputs), results.json,
     results.csv, and summary.json. No glossary is applied; --temperature (default 0.0 greedy;
     production live mt_translate uses 0.7). Scope is isolated WAVs (policy + collapse only, no
     cross-chunk overlap/duplicate guards); review WAVs are wide padded windows, not exact chunks.
     GPU stages refuse to run while a live OpenDub process/instance lock is detected.

The 30B/7B Hy-MT3 models are text translators, not speech recognizers: Whisper creates the
source transcript first, then both models translate that same source text.

Examples:
  python scripts/bench_audit_150_mt.py --root D:/AI/Audio/Zen-Audio --dry-run
  python scripts/bench_audit_150_mt.py --root D:/AI/Audio/Zen-Audio --limit 5 --stage all
  python scripts/bench_audit_150_mt.py --root D:/AI/Audio/Zen-Audio --stage all
"""
from __future__ import annotations

import argparse
import csv
import gc
import html
import json
import math
import os
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_guard import collapse_repeats  # noqa: E402
from bench_guard import enforce_benchmark_allowed  # noqa: E402

MODELS = {
    "7B": {
        "key": "7B_Q4_K_M",
        "label": "Hy-MT3-7B Q4_K_M",
        "file": "Hy-MT3-7B-Q4_K_M.gguf",
        "size": 5145531232,
        "args": ["-ngl", "99"],
    },
    "30B": {
        "key": "30B_A3B_Q4_K_M",
        "label": "Hy-MT3-30B-A3B Q4_K_M",
        "file": "Hy-MT3-30B-A3B-Q4_K_M.gguf",
        "size": 19502694048,
        "args": ["-ngl", "99", "-cmoe", "-lm", "none", "--moe-cache-cpu-share", "0.6"],
    },
}

SOURCE_SCHEMA = 2

PROMPT_TEMPLATE = ("Translate the following text into English. Note that you should only output the translated "
                   "result without any additional explanation:\n\n{text}")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw} in {path}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_items(index_path: Path, section: str | None = None, limit: int | None = None) -> list[dict]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    out = []
    for i, it in enumerate(data):
        if section and it.get("section") != section:
            continue
        audio = (index_path.parent / it["relative_audio"]).resolve()
        out.append({
            "index": i,
            "uid": f"{it.get('section')}::{it.get('id')}",
            "section": it.get("section", ""),
            "group": it.get("group", ""),
            "id": it.get("id", ""),
            "relative_audio": it.get("relative_audio", ""),
            "audio": str(audio),
            "audio_ok": audio.is_file(),
            "clock": it.get("clock", ""),
            "duration_s": it.get("duration_s"),
            "flags": it.get("flags", ""),
            "existing_note_or_verdict": it.get("existing_note_or_verdict", ""),
            "question": it.get("question", ""),
            "evidence": it.get("evidence", ""),
            "status": it.get("status", ""),
            "_raw": it,
        })
    if limit is not None:
        out = out[:max(0, int(limit))]
    return out


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cache_valid(entry) -> bool:
    return isinstance(entry, dict) and not entry.get("error")


def source_cache_valid(entry) -> bool:
    """Current source cache schema (post-collapse source, worker guard scope recorded)."""
    return cache_valid(entry) and entry.get("schema") == SOURCE_SCHEMA


def model_cache_valid(entry, temperature: float) -> bool:
    """MT cache entries are only reusable for the same decoding temperature."""
    if not cache_valid(entry) or "temperature" not in entry:
        return False
    try:
        return abs(float(entry["temperature"]) - float(temperature)) < 1e-9
    except Exception:
        return False


def find_llama_server(root: Path, override: str | None) -> Path | None:
    candidates = []
    if override:
        candidates.append(Path(override))
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates += [root / "llama-cpp" / exe, root / "llama-cpp" / "bin" / exe,
                   root / "llama-cpp-linux" / exe]
    for p in candidates:
        if p.is_file():
            return p
    return None


def check_setup(root: Path, args) -> tuple[Path | None, list[str]]:
    problems = []
    server = find_llama_server(root, args.llama_server)
    if server is None:
        problems.append(f"llama-server not found under {root / 'llama-cpp'}")
    for key, cfg in MODELS.items():
        p = root / "models" / cfg["file"]
        if not p.is_file():
            problems.append(f"missing {key} model: {p}")
        elif p.stat().st_size != cfg["size"]:
            problems.append(f"{key} model size mismatch: {p} ({p.stat().st_size} != {cfg['size']})")
    return server, problems


def model_launch_args(cfg: dict, cache_mib_30b: int) -> list[str]:
    args = list(cfg["args"])
    if cfg["key"] == "30B_A3B_Q4_K_M":
        args += ["--moe-cache-mib", str(int(cache_mib_30b))]
    return args


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> bool:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stage_transcribe(root: Path, args, items: list[dict], out: Path) -> None:
    cache_path = out / "cache" / "source.json"
    cache = load_cache(cache_path)
    todo = [it for it in items if args.force or not source_cache_valid(cache.get(it["uid"]))]
    log(f"transcribe stage: {len(todo)}/{len(items)} item(s) to do ({len(cache)} cached)")
    if not todo:
        return
    enforce_benchmark_allowed(needs_gpu=True)
    from faster_whisper import WhisperModel
    from transcribe_policy import get_whisper_policy, transcribe_with_policy

    language = None if str(args.language).lower() == "auto" else str(args.language)
    policy = get_whisper_policy(args.policy)
    log("loading Whisper large-v3 (CUDA float16)…")
    wm = WhisperModel("large-v3", device="cuda", compute_type="float16")
    try:
        for pos, it in enumerate(todo, 1):
            uid = it["uid"]
            if not it["audio_ok"]:
                cache[uid] = {"error": f"audio missing: {it['audio']}"}
                save_cache(cache_path, cache)
                log(f"ASR {pos}/{len(todo)} ERROR missing audio {it['audio']}")
                continue
            t0 = time.time()
            logs = []
            try:
                audio = read_wav_16k(Path(it["audio"]))
                res = transcribe_with_policy(
                    wm, audio, task="transcribe", language=language, model_name="large-v3",
                    policy=policy, log=logs.append)
                info = res.info
                post_text, n_rep = (collapse_repeats(
                    res.text, refined=bool(getattr(policy, "repetition_refinement", False)))
                    if res.text else ("", 0))
                entry = {
                    "schema": SOURCE_SCHEMA,
                    "source": post_text or "",
                    "raw_policy_text": res.text or "",
                    "collapse_removed": n_rep,
                    "guards_scope": ("transcribe_with_policy+collapse_repeats on isolated WAV; "
                                     "no cross-chunk overlap/duplicate state"),
                    "policy": res.policy_id,
                    "language": getattr(info, "language", None) if info is not None else None,
                    "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4)
                    if info is not None else None,
                    "vad_speech_s": None if res.vad_speech_s is None else round(float(res.vad_speech_s), 2),
                    "skipped_low_speech": bool(res.skipped_low_speech),
                    "retry_used": bool(res.retry_used),
                    "retry_accepted": bool(res.retry_accepted),
                    "retry_rejected_reason": res.retry_rejected_reason or "",
                    "first_raw": res.first_raw or "",
                    "retry_raw": res.retry_raw or "",
                    "transcribe_s": round(time.time() - t0, 3),
                    "logs": logs,
                }
                cache[uid] = entry
                spy = (entry["source"] or "").replace("\n", " ")
                log(f"ASR {pos}/{len(todo)} {uid} {entry['transcribe_s']:.2f}s src={spy[:70]!r}")
            except Exception as exc:
                cache[uid] = {"error": str(exc)}
                log(f"ASR {pos}/{len(todo)} {uid} ERROR {exc}")
            save_cache(cache_path, cache)
    finally:
        del wm
        gc.collect()


def stage_model(root: Path, args, items: list[dict], out: Path, which: str, server: Path) -> None:
    cfg = MODELS[which]
    model_path = root / "models" / cfg["file"]
    cache_path = out / "cache" / f"model_{cfg['key']}.json"
    source_cache = load_cache(out / "cache" / "source.json")
    cache = load_cache(cache_path)
    pending = []
    for it in items:
        uid = it["uid"]
        src_entry = source_cache.get(uid)
        if not source_cache_valid(src_entry):
            continue
        source = (src_entry.get("source") or "").strip()
        if not source:
            if not model_cache_valid(cache.get(uid), args.temperature):
                cache[uid] = {"source": "", "output": "", "skipped": "empty_source",
                              "temperature": float(args.temperature)}
                save_cache(cache_path, cache)
            continue
        old = cache.get(uid)
        if (not args.force) and model_cache_valid(old, args.temperature) and old.get("source") == source:
            continue
        pending.append((it, source))
    log(f"{which} stage: {len(pending)}/{len(items)} item(s) to translate ({len(cache)} cached)")
    if not pending:
        return
    enforce_benchmark_allowed(needs_gpu=True)
    port = args.port or free_port()
    launch = [str(server), "-m", str(model_path)] + model_launch_args(cfg, args.cache_mib_30b) + [
        "-c", "2048", "-np", "1", "--jinja", "--host", "127.0.0.1", "--port", str(port)]
    log(f"{which} starting: {' '.join(launch)}")
    server_log_path = out / f"server_{cfg['key']}.log"
    server_log = open(server_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(launch, stdout=server_log, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        if not wait_health(port, proc):
            tail = server_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
            raise RuntimeError(f"{which} server did not become healthy; {" | ".join(tail)}")
        log(f"{which} server ready in {time.time() - t0:.1f}s on port {port}")
        for pos, (it, source) in enumerate(pending, 1):
            uid = it["uid"]
            body = {
                "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(text=source)}],
                "temperature": float(args.temperature), "top_p": 0.6, "top_k": 20,
                "max_tokens": max(64, min(512, len(source) * 3)), "stream": False,
            }
            req0 = time.time()
            try:
                r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=180)
                dt = time.time() - req0
                r.raise_for_status()
                j = r.json()
                text = (j["choices"][0]["message"].get("content") or "").strip()
                tim = j.get("timings") or {}
                usage = j.get("usage") or {}
                entry = {
                    "schema": SOURCE_SCHEMA, "temperature": float(args.temperature),
                    "source": source, "output": text, "wall_s": round(dt, 3),
                    "usage": usage, "prompt_tok_s": tim.get("prompt_per_second"),
                    "gen_tok_s": tim.get("predicted_per_second"),
                    "predicted_n": tim.get("predicted_n"),
                }
                cache[uid] = entry
                log(f"{which} {pos}/{len(pending)} {uid} {dt:.2f}s out={text[:65]!r}")
            except Exception as exc:
                cache[uid] = {"source": source, "error": str(exc)}
                log(f"{which} {pos}/{len(pending)} {uid} ERROR {exc}")
            save_cache(cache_path, cache)
            if proc.poll() is not None:
                log(f"{which} server exited during translation (code {proc.returncode}); stopping stage")
                break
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
        time.sleep(1.0)
        log(f"{which} server stopped")


def render_audio_src(audio_path: str, out: Path) -> str:
    try:
        rel = os.path.relpath(audio_path, out)
        return Path(rel).as_posix()
    except Exception:
        return Path(audio_path).as_posix()


def stage_report(index_path: Path, out: Path, args) -> None:
    all_items = load_items(index_path)  # always report all 150, pending items included
    source_cache = load_cache(out / "cache" / "source.json")
    caches = {which: load_cache(out / "cache" / f"model_{MODELS[which]['key']}.json") for which in ("7B", "30B")}
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "index": str(index_path),
        "total_items": len(all_items),
        "sections": {},
        "source_done": 0, "source_nonempty": 0,
        "7B_done": 0, "30B_done": 0,
        "B7_policy": args.policy, "policy": args.policy,
        "temperature": float(args.temperature), "top_p": 0.6, "top_k": 20,
        "language": args.language, "cache_mib_30b": args.cache_mib_30b,
        "guards_scope": ("isolated WAVs: transcribe_with_policy + collapse_repeats; no cross-chunk "
                         "overlap/duplicate state. Review clips are wide padded windows, not exact live chunks."),
        "legacy_source_entries": sum(
            1 for it in all_items
            if cache_valid(source_cache.get(it["uid"])) and not source_cache_valid(source_cache.get(it["uid"]))),
        "models": {k: v["label"] for k, v in MODELS.items()},
    }
    merged = []
    for it in all_items:
        uid = it["uid"]
        sec = it["section"]
        summary["sections"].setdefault(sec, {"items": 0, "source_done": 0, "7B_done": 0, "30B_done": 0})
        summary["sections"][sec]["items"] += 1
        src_entry = source_cache.get(uid) or {}
        src = (src_entry.get("source") or "") if cache_valid(src_entry) else ""
        src_done = cache_valid(src_entry) and ("source" in src_entry)
        if src_done:
            summary["source_done"] += 1
            summary["sections"][sec]["source_done"] += 1
        if src:
            summary["source_nonempty"] += 1
        row = {
            "index": it["index"], "uid": uid, "section": sec, "group": it["group"], "id": it["id"],
            "audio": it["audio"], "clock": it["clock"], "duration_s": it["duration_s"],
            "flags": it["flags"], "existing_note_or_verdict": it["existing_note_or_verdict"],
            "question": it["question"], "evidence": it["evidence"], "status": it.get("status", ""),
            "source": src, "source_entry": src_entry if src_done else None,
            "models": {},
        }
        for which in ("7B", "30B"):
            entry = caches[which].get(uid) or {}
            done = cache_valid(entry) and "output" in entry
            if done and not entry.get("skipped"):
                summary[f"{which}_done"] += 1
                summary["sections"][sec][f"{which}_done"] += 1
            elif done and entry.get("skipped"):
                # empty-source skip counts as processed by the model stage
                summary[f"{which}_done"] += 1
                summary["sections"][sec][f"{which}_done"] += 1
            row["models"][which] = entry if cache_valid(entry) else None
        merged.append(row)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out / "results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "section", "group", "id", "audio", "duration_s", "source",
                    "7B_output", "7B_wall_s", "30B_output", "30B_wall_s"])
        for row in merged:
            m7 = row["models"]["7B"] or {}
            m30 = row["models"]["30B"] or {}
            w.writerow([row["index"], row["section"], row["group"], row["id"], row["audio"],
                        row["duration_s"], row["source"], m7.get("output", ""),
                        m7.get("wall_s", ""), m30.get("output", ""), m30.get("wall_s", "")])

    esc = lambda s: html.escape(str(s or ""))
    cards = []
    for row in merged:
        src_entry = row["source_entry"] or {}
        m7 = row["models"]["7B"] or {}
        m30 = row["models"]["30B"] or {}
        audio_src = render_audio_src(row["audio"], out)
        flags = row["flags"] if isinstance(row["flags"], str) else json.dumps(row["flags"], ensure_ascii=False)
        existing = row["existing_note_or_verdict"] or ""
        src_meta = ""
        if src_entry:
            src_meta = (f"{src_entry.get('policy', '')} · lang {src_entry.get('language')} "
                        f"({src_entry.get('language_probability')}) · VAD {src_entry.get('vad_speech_s')}s"
                        f" · retry={src_entry.get('retry_used')} · {src_entry.get('transcribe_s')}s")
            if "collapse_removed" in src_entry:
                src_meta += f" · collapsed_removed={src_entry.get('collapse_removed')} (guards: policy+collapse only)"
        if cache_valid(src_entry) and src_entry.get("error"):
            src_meta = f"ASR ERROR: {src_entry.get('error')}"
        def out_block(entry, label):
            if not entry:
                return f"<div class='col'><h3>{esc(label)}</h3><p class='pending'>pending</p></div>"
            if entry.get("error"):
                return f"<div class='col'><h3>{esc(label)}</h3><p class='err'>ERROR: {esc(entry.get('error'))}</p></div>"
            if entry.get("skipped"):
                return f"<div class='col'><h3>{esc(label)}</h3><p class='pending'>skipped ({esc(entry.get('skipped'))})</p></div>"
            meta = f"{entry.get('wall_s', '?')} s"
            if entry.get("gen_tok_s"):
                meta += f" · gen {entry['gen_tok_s']:.1f} tok/s"
            if entry.get("predicted_n"):
                meta += f" · {entry['predicted_n']} tok"
            return (f"<div class='col'><h3>{esc(label)}</h3><p>{esc(entry.get('output', ''))}</p>"
                    f"<div class='meta2'>{esc(meta)}</div></div>")
        cards.append(f"""
<article class="card" id="item-{row['index'] + 1}">
  <h2>#{row['index'] + 1} · {esc(row['section'])} · {esc(row['id'])}</h2>
  <div class="meta">{esc(row['group'])} · clock {esc(row['clock'])} · {esc(row['duration_s'])} s · flags: {esc(flags)} · status: {esc(row['status'])}</div>
  <audio controls preload="none" src="{esc(audio_src)}"></audio>
  {f'<div class="existing"><b>Existing note/verdict:</b> {esc(existing)}</div>' if existing else ''}
  <details><summary>Question + existing evidence (smaller-model outputs)</summary>
    <p><b>Question:</b> {esc(row['question'])}</p>
    <pre>{esc(row['evidence'])}</pre>
  </details>
  <div class="grid">
    <div class="col"><h3>Whisper large-v3 source</h3><p>{esc(row['source'] or '(empty / not transcribed)')}</p><div class="meta2">{esc(src_meta)}</div></div>
    {out_block(m7, 'Hy-MT3-7B Q4_K_M')}
    {out_block(m30, 'Hy-MT3-30B-A3B Q4_K_M')}
  </div>
</article>""")
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>OpenDub audit 150 — Hy-MT3 7B vs 30B standalone</title>
<style>
body{{background:#15171c;color:#e7e9ee;font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:0;padding:18px}}
h1{{font-size:20px;margin:0 0 6px}} .card{{background:#1f232b;border:1px solid #363c4a;border-radius:8px;padding:12px 14px;margin:12px 0}}
.card h2{{font-size:15px;margin:0 0 4px}} .meta,.meta2{{color:#9aa4b8;font-size:12px}} .meta2{{margin-top:4px}}
audio{{width:100%;max-width:720px;margin:7px 0}} .existing{{background:#2a2d20;border-left:3px solid #c9a227;padding:5px 8px;margin:6px 0;font-size:13px}}
details{{margin:6px 0;color:#c7cedd}} pre{{white-space:pre-wrap;background:#151922;padding:8px;border-radius:6px;font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:8px}}
.col{{background:#171b22;border:1px solid #2c3340;border-radius:6px;padding:8px;min-height:80px}}
.col h3{{font-size:12px;color:#9fc3ff;margin:0 0 5px;text-transform:uppercase;letter-spacing:.03em}}
.col p{{margin:0;white-space:pre-wrap}} .pending{{color:#8b93a5}} .err{{color:#ff8a8a}}
.summary{{background:#1c2433;border:1px solid #33415a;border-radius:8px;padding:10px 12px;margin-bottom:10px}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>OpenDub 150-item audit — standalone Hy-MT3 7B vs 30B-A3B</h1>
<div class="summary">
<b>Progress:</b> source {summary['source_done']}/{summary['total_items']} (non-empty {summary['source_nonempty']}),
7B {summary['7B_done']}/{summary['total_items']}, 30B {summary['30B_done']}/{summary['total_items']}.
<b>Method:</b> Whisper large-v3 {esc(summary['policy'])} transcribe ({esc(args.language)}) + collapse_repeats → temperature={esc(summary['temperature'])} translation, no glossary (isolated WAVs, no cross-chunk overlap/dup guards);
standalone 7B full GPU and standalone 30B CPU experts + {summary['cache_mib_30b']} MiB GPU cache.
<b>Generated:</b> {esc(summary['created'])}.
</div>
{''.join(cards)}
</body></html>"""
    (out / "report.html").write_text(report, encoding="utf-8")
    log(f"report: {out / 'report.html'} (source {summary['source_done']}/{summary['total_items']}, "
        f"7B {summary['7B_done']}/{summary['total_items']}, 30B {summary['30B_done']}/{summary['total_items']})")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("OPENDUB_ROOT") or Path(__file__).resolve().parents[1]),
                    help="installed OpenDub root (models/, llama-cpp/, recordings/)")
    ap.add_argument("--index", type=Path, default=None,
                    help="default: <root>/recordings/human-audit-20261228/review_index.json")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <root>/recordings/audit-150-7b-30b-20261229")
    ap.add_argument("--stage", choices=("all", "transcribe", "7b", "30b", "report"), default="all")
    ap.add_argument("--section", choices=("disputed_manifest", "review_clip", "overlap_boundary"), default=None)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N filtered items (pilot test)")
    ap.add_argument("--language", default="ar", help="Whisper source language (default ar; pass auto to detect)")
    ap.add_argument("--policy", default="B7", help="Whisper policy ID (default B7; must be registered in transcribe_policy)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="MT decoding temperature (default 0.0 greedy; production live mt_translate uses 0.7)")
    ap.add_argument("--force", action="store_true", help="ignore existing caches for the selected stage")
    ap.add_argument("--dry-run", action="store_true", help="validate paths/counts/models and exit without GPU work")
    ap.add_argument("--llama-server", default=None, help="override llama-server executable path")
    ap.add_argument("--port", type=int, default=None, help="fixed llama-server port (default: auto free port)")
    ap.add_argument("--cache-mib-30b", type=int, default=8192, help="standalone 30B MoE GPU expert cache MiB (default 8192)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.resolve()
    index_path = (args.index.resolve() if args.index else
                  root / "recordings" / "human-audit-20261228" / "review_index.json")
    out = (args.out.resolve() if args.out else root / "recordings" / "audit-150-7b-30b-20261229")
    args.out = out
    if not index_path.is_file():
        print(f"ERROR: index not found: {index_path}", file=sys.stderr)
        return 2
    server, problems = check_setup(root, args)
    items = load_items(index_path, args.section, args.limit)
    missing_audio = [it for it in items if not it["audio_ok"]]
    if missing_audio:
        problems.append(f"{len(missing_audio)} indexed audio file(s) missing, e.g. {missing_audio[0]['audio']}")
    if args.dry_run:
        from collections import Counter
        print("root:", root)
        print("index:", index_path)
        print("out:", out)
        print("items selected:", len(items))
        print("sections:", dict(Counter(it["section"] for it in items)))
        print("total audio seconds:", round(sum(float(it.get("duration_s") or 0) for it in items), 1))
        print("llama-server:", server)
        print("30B launch args:", " ".join(model_launch_args(MODELS["30B"], args.cache_mib_30b)))
        print("7B launch args:", " ".join(model_launch_args(MODELS["7B"], args.cache_mib_30b)))
        print("problems:", problems or "none")
        return 1 if problems else 0
    if problems:
        for p in problems:
            print("ERROR:", p, file=sys.stderr)
        return 2
    if args.stage == "all":
        child = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--stage", "transcribe",
                 "--root", str(root), "--index", str(index_path), "--out", str(out),
                 "--language", str(args.language), "--cache-mib-30b", str(args.cache_mib_30b),
                 "--policy", str(args.policy), "--temperature", str(args.temperature)]
        if args.section:
            child += ["--section", args.section]
        if args.limit is not None:
            child += ["--limit", str(args.limit)]
        if args.force:
            child.append("--force")
        if args.llama_server:
            child += ["--llama-server", args.llama_server]
        log("starting isolated Whisper transcribe stage (child process)…")
        rc = subprocess.run(child).returncode
        if rc != 0:
            print(f"ERROR: transcribe stage exited {rc}", file=sys.stderr)
            return rc
        assert server is not None
        stage_model(root, args, items, out, "7B", server)
        stage_model(root, args, items, out, "30B", server)
        stage_report(index_path, out, args)
        return 0
    if args.stage == "transcribe":
        stage_transcribe(root, args, items, out)
        return 0
    if args.stage in ("7b", "30b"):
        assert server is not None
        stage_model(root, args, items, out, "7B" if args.stage == "7b" else "30B", server)
        stage_report(index_path, out, args)
        return 0
    stage_report(index_path, out, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
