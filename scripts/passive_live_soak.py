#!/usr/bin/env python3
"""Passive 60-minute live soak monitor for a normal OpenDub 30B dubbing session.

Reads only: nvidia-smi memory/util queries (no CUDA context), psutil process metadata, and the
newest OpenDub session log tail. Never loads models, creates inference servers, or runs Demucs.

It waits for dubbing start (`capturing app pid` / `chunk` log lines), then samples every 5 s for
the requested soak duration (default 60 min) and writes samples.jsonl, events.jsonl, status.json,
and summary.json (per-10-minute bins + overall percentiles + pass/fail gate).

Example:
  python scripts/passive_live_soak.py --out-dir <recordings>/passive-soak-YYYYMMDD-HHMM \
      --duration-minutes 60 --wait-minutes 20
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import psutil

_TIME_RE = re.compile(
    r"\bin\s+([\d.]+)s\b.*?\btext\s+([\d.]+)s\b(?:.*?\bmt\s+([\d.]+)s\b)?.*?\btts\s+([\d.]+)s\b")
_CHUNK_RE = re.compile(r"\bchunk\s+\d+(?:\.\d+)?s\b")
_FLAG_PATTERNS = {
    "no_speech_gate": "whisper no-speech gate hit",
    "repetition_collapsed": "whisper repetition collapsed",
    "duplicate_skipped": "skipped duplicate",
    "overlap_removed": "overlap: removed repeated boundary text",
    "overlap_only_skipped": "overlap-only speech",
    "non_speech_label_skipped": "non-speech source label skipped",
    "translator_error": "translator error",
    "tts_error": "tts error",
    "stale_drop": "stale",
    "overload_gap": "overload",
    "timeout": "timed out",
    "whisper_error": "whisper error",
}


def iso_now(t: float | None = None) -> str:
    return datetime.fromtimestamp(t if t is not None else time.time(), tz=timezone.utc).astimezone().isoformat(timespec="seconds")


def gpu_sample() -> dict:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        line = (r.stdout or "").strip().splitlines()[0]
        used, total, util = [int(float(x.strip())) for x in line.split(",")[:3]]
        return {"gpu_used_mib": used, "gpu_total_mib": total,
                "gpu_util_pct": util, "gpu_pct": round(100.0 * used / max(1, total), 2)}
    except Exception as exc:
        return {"gpu_error": str(exc)[:120]}


def proc_snapshot() -> list[dict]:
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "")
            cmd = " ".join(p.info.get("cmdline") or ())
            low = (name + " " + cmd).lower()
            if "llama-server" in low:
                kind = "llama-server"
            elif "opendub.pyw" in low:
                kind = "opendub"
            else:
                continue
            mi = p.memory_info()
            private = getattr(mi, "private", None)
            out.append({
                "kind": kind, "pid": p.info["pid"], "name": name,
                "rss_mib": round(mi.rss / 1048576.0, 1),
                "private_mib": (round(private / 1048576.0, 1) if private is not None else None),
                "cmd": cmd[:240],
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        except Exception:
            continue
    out.sort(key=lambda x: (x["kind"], x["pid"]))
    return out


def newest_log(log_dir: Path) -> Path | None:
    files = sorted(Path(log_dir).glob("OpenDub-*.log"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def read_new_lines(path: Path, offset: int, partial: bytes):
    size = path.stat().st_size
    if size < offset:
        offset = 0
        partial = b""
    if size == offset:
        return [], offset, partial
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    offset += len(data)
    buf = partial + data
    parts = buf.split(b"\n")
    partial = parts.pop()
    lines = [p.decode("utf-8", "replace").rstrip("\r") for p in parts]
    return lines, offset, partial


def parse_line(line: str, now: float) -> dict | None:
    low = line.lower()
    rec = {"t": round(now, 3), "iso": iso_now(now), "line": line[:500]}
    m = _TIME_RE.search(line)
    if m:
        rec["type"] = "timing"
        rec["total_s"] = float(m.group(1))
        rec["text_s"] = float(m.group(2))
        rec["mt_s"] = (float(m.group(3)) if m.group(3) is not None else None)
        rec["tts_s"] = float(m.group(4))
    flags = [name for name, needle in _FLAG_PATTERNS.items() if needle in low]
    if flags:
        rec["flags"] = flags
    if "capturing app pid" in low:
        rec["start_marker"] = True
    if _CHUNK_RE.search(line):
        rec["chunk_marker"] = True
    if "type" in rec or flags or rec.get("start_marker") or rec.get("chunk_marker"):
        return rec
    return None


def pct(vals: list[float], p: float):
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 3),
            "p50": pct(vals, 0.50), "p95": pct(vals, 0.95),
            "p99": pct(vals, 0.99), "max": round(max(vals), 3)}


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_summary(samples: list[dict], events: list[dict], status: dict, interval_s: float) -> dict:
    soak_start = status.get("soak_start_epoch")
    soak_end = status.get("soak_end_epoch")
    ss = [s for s in samples if s.get("phase") == "soaking" and
          (soak_start is None or s["t"] >= soak_start)]
    ev = [e for e in events if soak_start is None or e["t"] >= soak_start]
    timing = [e for e in ev if e.get("type") == "timing"]
    flag_counts = Counter()
    for e in ev:
        for f in e.get("flags") or []:
            flag_counts[f] += 1
    gpu_used = [s["gpu_used_mib"] for s in ss if "gpu_used_mib" in s]
    gpu_pct = [s["gpu_pct"] for s in ss if "gpu_pct" in s]
    gpu_util = [s["gpu_util_pct"] for s in ss if "gpu_util_pct" in s]
    free_mib = [(s["gpu_total_mib"] - s["gpu_used_mib"]) for s in ss if "gpu_total_mib" in s]
    avail_ram = [s["ram_avail_gib"] for s in ss if s.get("ram_avail_gib") is not None]
    text_t = [e["text_s"] for e in timing]
    mt_t = [e["mt_s"] for e in timing if e.get("mt_s") is not None]
    tts_t = [e["tts_s"] for e in timing]
    tot_t = [e["total_s"] for e in timing]
    # Process memory peaks per kind.
    proc_peaks = {}
    for kind in ("llama-server", "opendub"):
        rss_by_t, priv_by_t = [], []
        for s in ss:
            ps = [p for p in s.get("procs", []) if p["kind"] == kind]
            if ps:
                rss_by_t.append(sum(p["rss_mib"] for p in ps))
                privs = [p["private_mib"] for p in ps if p.get("private_mib") is not None]
                if privs:
                    priv_by_t.append(sum(privs))
        proc_peaks[kind] = {"max_sum_rss_mib": max(rss_by_t) if rss_by_t else None,
                            "median_sum_rss_mib": pct(rss_by_t, 0.5),
                            "max_sum_private_mib": max(priv_by_t) if priv_by_t else None}
    bins = []
    if soak_start is not None:
        actual_end = soak_end or (samples[-1]["t"] if samples else soak_start)
        n_bins = max(1, int(math.ceil(max(1.0, actual_end - soak_start) / 600.0)))
        for i in range(n_bins):
            a, b = soak_start + i * 600.0, soak_start + (i + 1) * 600.0
            bs = [s for s in ss if a <= s["t"] < b]
            be = [e for e in ev if a <= e["t"] < b]
            bt = [e for e in be if e.get("type") == "timing"]
            bf = Counter(f for e in be for f in (e.get("flags") or []))
            bins.append({
                "minute": f"{i * 10}-{(i + 1) * 10}",
                "samples": len(bs),
                "gpu_pct_p95": pct([s["gpu_pct"] for s in bs if "gpu_pct" in s], 0.95),
                "gpu_pct_max": max([s["gpu_pct"] for s in bs if "gpu_pct" in s], default=None),
                "mt_p95_s": pct([e["mt_s"] for e in bt if e.get("mt_s") is not None], 0.95),
                "mt_max_s": max([e["mt_s"] for e in bt if e.get("mt_s") is not None], default=None),
                "tts_p95_s": pct([e["tts_s"] for e in bt], 0.95),
                "tts_max_s": max([e["tts_s"] for e in bt], default=None),
                "timings": len(bt),
                "flags": dict(bf),
            })
    mt_timeouts = flag_counts.get("timeout", 0)
    stale_drops = flag_counts.get("stale_drop", 0)
    peak_pct = max(gpu_pct) if gpu_pct else None
    mt_p95 = pct(mt_t, 0.95)
    complete = status.get("state") == "done" and status.get("soak_completed", False)
    gate = {
        "soak_completed": bool(complete),
        "mt_timeouts_zero": mt_timeouts == 0,
        "stale_drops_zero": stale_drops == 0,
        "gpu_peak_le_95pct": (peak_pct is not None and peak_pct <= 95.0),
        "mt_p95_le_4s": (mt_p95 is not None and mt_p95 <= 4.0),
    }
    gate["pass"] = bool(all(gate[k] for k in ("soak_completed", "mt_timeouts_zero", "stale_drops_zero",
                                             "gpu_peak_le_95pct", "mt_p95_le_4s")))
    return {
        "schema": 1, "generated_utc": iso_now(),
        "state": status, "soak_completed": bool(complete),
        "duration_planned_s": status.get("duration_s"), "sample_interval_s": interval_s,
        "samples_soaking": len(ss), "timings": len(timing), "chunks_logged": sum(
            1 for e in ev if e.get("chunk_marker")),
        "gpu": {
            "used_mib": summarize(gpu_used), "pct": summarize(gpu_pct),
            "util_pct": summarize(gpu_util), "min_free_mib": min(free_mib) if free_mib else None,
            "seconds_above_95pct_approx": round(sum(1 for x in gpu_pct if x > 95.0) * interval_s, 1),
        },
        "system": {"ram_available_gib": summarize(avail_ram)},
        "timings_s": {"total": summarize(tot_t), "text": summarize(text_t),
                      "mt": summarize(mt_t), "tts": summarize(tts_t)},
        "flag_counts": dict(flag_counts),
        "events": {
            "mt_timeouts": mt_timeouts, "stale_drops": stale_drops,
            "translator_errors": flag_counts.get("translator_error", 0),
            "tts_errors": flag_counts.get("tts_error", 0),
            "non_speech_label_skipped": flag_counts.get("non_speech_label_skipped", 0),
            "duplicate_skipped": flag_counts.get("duplicate_skipped", 0),
            "repetition_collapsed": flag_counts.get("repetition_collapsed", 0),
        },
        "process_peaks": proc_peaks,
        "bins_10m": bins, "gate": gate,
        "timing_examples_gt_10s": [
            {"iso": e["iso"], "total_s": e["total_s"], "text_s": e["text_s"],
             "mt_s": e.get("mt_s"), "tts_s": e["tts_s"], "line": e["line"][:260]}
            for e in sorted(timing, key=lambda x: x["total_s"], reverse=True)[:10]
        ],
        "flag_examples": [
            {"iso": e["iso"], "flags": e["flags"], "line": e["line"][:260]}
            for e in ev if e.get("flags")
        ][:40],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--log-dir", required=True, help="path to OpenDub logs folder")
    ap.add_argument("--duration-minutes", type=float, default=60.0)
    ap.add_argument("--wait-minutes", type=float, default=20.0)
    ap.add_argument("--sample-seconds", type=float, default=5.0)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    stop_file = out_dir / "STOP"
    status_path = out_dir / "status.json"
    samples_path = out_dir / "samples.jsonl"
    events_path = out_dir / "events.jsonl"
    log_path = newest_log(log_dir)
    log_offset = log_path.stat().st_size if log_path else 0
    log_partial = b""
    log_mtime = log_path.stat().st_mtime if log_path else 0.0
    started = time.time()
    state = "waiting"
    soak_start = soak_end = None
    wait_deadline = started + float(args.wait_minutes) * 60.0
    soak_end = None
    soak_completed = False
    samples: list[dict] = []
    events: list[dict] = []

    def status(state_name: str) -> dict:
        return {
            "state": state_name, "pid": __import__("os").getpid(),
            "started_epoch": started, "started_utc": iso_now(started),
            "soak_start_epoch": soak_start, "soak_start_utc": (iso_now(soak_start) if soak_start else None),
            "soak_end_epoch": soak_end, "soak_end_utc": (iso_now(soak_end) if soak_end else None),
            "soak_completed": soak_completed, "duration_s": float(args.duration_minutes) * 60.0,
            "sample_interval_s": float(args.sample_seconds),
            "out_dir": str(out_dir), "log_path": str(log_path) if log_path else None,
            "samples": len(samples), "events": len(events),
            "stop_file": str(stop_file),
        }

    try:
        # If dubbing already started just before monitor launch, detect via recent log tail.
        if log_path and (time.time() - log_mtime) <= 45.0 and log_path.stat().st_size > 0:
            with open(log_path, "rb") as f:
                tail = f.read()[-8192:].decode("utf-8", "replace")
            if "capturing app pid" in tail.lower() or _CHUNK_RE.search(tail):
                state = "soaking"
                soak_start = time.time()
                soak_end = soak_start + float(args.duration_minutes) * 60.0
                write_json(status_path, status(state))
                print(f"[{iso_now()}] dubbing already active; soak started", flush=True)
        write_json(status_path, status(state))
        print(f"[{iso_now()}] monitor pid {status(state)['pid']} state={state} out={out_dir}", flush=True)

        interval = max(1.0, float(args.sample_seconds))
        next_tick = time.monotonic()
        while True:
            now = time.time()
            if stop_file.exists():
                state = "stopped"
                break
            new_log = newest_log(log_dir)
            if new_log and (log_path is None or new_log != log_path):
                log_path, log_offset, log_partial = new_log, 0, b""
                log_mtime = log_path.stat().st_mtime
            if log_path and log_path.exists():
                lines, log_offset, log_partial = read_new_lines(log_path, log_offset, log_partial)
                for line in lines:
                    low = line.lower()
                    rec = parse_line(line, time.time())
                    if rec is not None:
                        events.append(rec)
                        with open(events_path, "a", encoding="utf-8") as ef:
                            ef.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if state == "waiting" and ("capturing app pid" in low or _CHUNK_RE.search(line)):
                        state = "soaking"
                        soak_start = time.time()
                        soak_end = soak_start + float(args.duration_minutes) * 60.0
                        print(f"[{iso_now()}] dubbing start detected; soak started", flush=True)
            if state == "waiting" and now >= wait_deadline:
                state = "timeout"
                break
            if state == "soaking" and soak_end is not None and now >= soak_end:
                state = "done"
                soak_completed = True
                break

            vm = psutil.virtual_memory()
            sample = {"t": round(time.time(), 3), "iso": iso_now(), "phase": state,
                      "ram_avail_gib": round(vm.available / 1073741824.0, 2),
                      "procs": proc_snapshot()}
            sample.update(gpu_sample())
            samples.append(sample)
            with open(samples_path, "a", encoding="utf-8") as sf:
                sf.write(json.dumps(sample, ensure_ascii=False) + "\n")
            write_json(status_path, status(state))

            next_tick += interval
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        state = "stopped"
    finally:
        st = status(state)
        write_json(status_path, st)
        summary = build_summary(samples, events, st, float(args.sample_seconds))
        write_json(out_dir / "summary.json", summary)
        print(f"[{iso_now()}] monitor finished state={state} samples={len(samples)} "
              f"pass={summary['gate']['pass']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
