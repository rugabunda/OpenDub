#!/usr/bin/env python3
"""Offline realtime-paced DubEngine harness (real worker + real VAD/chunker; fake TTS/Whisper).

Feeds captured 16 kHz audio in wall-clock time through the real _VadChunker and DubEngine._worker,
simulates TTS latency, and checks normal load, overload/_GAP, overlap reset, auto/graceful reset,
shutdown/relaunch safety, and CPU VAD throughput. No audio devices or real model servers are used.

Example:
  python scripts/realtime_paced_replay.py --capture-dir <capture_session> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def make_wav_bytes(seconds: float = 0.2, sr: int = 48000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as z:
        z.setnchannels(1)
        z.setsampwidth(2)
        z.setframerate(sr)
        z.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def load_capture_audio(session_dir: Path, start_s: float, duration_s: float):
    """Read [start_s, start_s+duration_s) from finalized capture segments -> float32 16 kHz mono."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from replay_capture import load_segments
    session, segments = load_segments(Path(session_dir))
    start_ep = float(session["started_epoch"])
    sr = int(session.get("sample_rate", 16000))
    want = int(round(max(0.0, duration_s) * sr))
    out = []
    got = 0
    for seg in segments:
        seg_start = float(seg["start_epoch"]) - start_ep
        seg_frames = int(seg.get("frames", 0))
        seg_dur = seg_frames / float(seg.get("sr", sr))
        seg_end = seg_start + seg_dur
        a = max(start_s, seg_start)
        b = min(start_s + duration_s, seg_end)
        if b <= a:
            continue
        with wave.open(str(Path(session_dir) / seg["file"]), "rb") as src:
            f0 = int(round((a - seg_start) * src.getframerate()))
            f1 = int(round((b - seg_start) * src.getframerate()))
            src.setpos(min(f0, src.getnframes()))
            raw = src.readframes(max(0, min(f1 - f0, src.getnframes() - f0)))
        pcm = np.frombuffer(raw, dtype="<i2")
        if pcm.size:
            out.append(pcm)
            got += pcm.size
            if got >= want:
                break
    if not out:
        return np.zeros(want, dtype=np.float32)
    data = np.concatenate(out)[:want].astype(np.float32) / 32768.0
    if data.size < want:
        data = np.pad(data, (0, want - data.size))
    return data


class RecordingQueue(queue.Queue):
    """Queue that tracks max depth and _GAP markers."""
    def __init__(self, gap_marker=None):
        super().__init__()
        self.gap_marker = gap_marker
        self.max_qsize = 0
        self.gaps = 0
        self.item_count = 0

    def put(self, item, *args, **kwargs):
        if item is self.gap_marker:
            self.gaps += 1
        elif item is not None:
            self.item_count += 1
        super().put(item, *args, **kwargs)
        self.max_qsize = max(self.max_qsize, self.qsize())


_FAKE_WORDS = (
    "amber birch cobalt delta ember fern granite harbor ivory jasmine kelp lantern meadow nectar "
    "onyx pebble quartz river saddle timber umber velvet willow xenon yarrow zephyr apricot basalt "
    "cedar dusk eagle falcon glacier hazel indigo juniper kestrel larch marble nickel orchid pine "
    "quiver raven saffron thistle upland violet walnut yonder zenith acorn brook canyon dune elm "
    "fjord grove heather inlet jade knoll lagoon moss nordic olive prairie quail ridge spruce tide "
    "urban vale wind xerus yucca zinnia alder bluff creek drift eagle fern glade hollow island"
).split()


class FakeWhisper:
    def __init__(self, latency_s=0.05):
        self.latency_s = latency_s
        self.calls = []
        self.lock = threading.Lock()
        self.counter = 0

    def transcribe(self, audio, **kwargs):
        if self.latency_s:
            time.sleep(self.latency_s)
        with self.lock:
            self.counter += 1
            n = self.counter
            self.calls.append({"len": int(len(audio)), "time": time.monotonic(), "task": kwargs.get("task")})
        import random
        words = random.Random(n * 7919 + 17).sample(_FAKE_WORDS, 9)
        seg = types.SimpleNamespace(text=" ".join(words), no_speech_prob=0.10, avg_logprob=-0.20)
        info = types.SimpleNamespace(language="ar", language_probability=0.99)
        return [seg], info


class FakeResp:
    status_code = 200
    text = ""
    def __init__(self, content):
        self.content = content


class FakeHttp:
    def __init__(self, latency_s=0.2):
        self.latency_s = latency_s
        self.calls = []
        self.lock = threading.Lock()
        self.active = 0
        self.started = threading.Event()
        self._wav = make_wav_bytes(0.2)
        self.fail = False

    def post(self, url, json=None, timeout=None, headers=None):
        with self.lock:
            self.calls.append({"url": url, "text": (json or {}).get("input", ""), "time": time.monotonic()})
            self.active += 1
            self.started.set()
        try:
            time.sleep(self.latency_s)
            if self.fail:
                raise RuntimeError("fake TTS failure")
            return FakeResp(self._wav)
        finally:
            with self.lock:
                self.active -= 1


def load_opendub():
    """Import opendub.pyw with throwaway config/log dirs so tests never touch user files."""
    tmp = tempfile.mkdtemp(prefix="opendub-rt-")
    os.environ["OPENDUB_CONFIG"] = str(Path(tmp) / "config.json")
    os.environ["OPENDUB_LOGS_DIR"] = str(Path(tmp) / "logs")
    loader = importlib.machinery.SourceFileLoader("opendub", str(ROOT / "opendub.pyw"))
    spec = importlib.util.spec_from_loader("opendub", loader)
    m = importlib.util.module_from_spec(spec)
    sys.modules["opendub"] = m
    loader.exec_module(m)
    return m


def make_cfg(op, **overrides):
    cfg = dict(op.DEFAULTS)
    cfg.update({
        "model": "medium", "lang": "ar", "target_lang": "en", "english_via_mt": False,
        "voice_label": op.DEFAULT_VOICE_LABEL, "capture_mode": "loopback",
        "ramp_up": False, "keep_background": False, "auto_reset_voices": False,
        "speaker_voices": False, "gender_match": False, "threshold": 0.003,
        "silence": 0.7, "maxseg": 4.0, "use_overlap": True, "chunk_overlap": 0.3,
        "collapse_repeats": True, "playback_speed": 1.0, "volume": 100,
    })
    cfg.update(overrides)
    return cfg


class HarnessEngine:
    def __init__(self, op, cfg, fake_whisper, fake_http, queue_cls=None):
        self.op = op
        self.logs = []
        self.fake_whisper = fake_whisper
        self.fake_http = fake_http
        op._http = lambda: fake_http
        self.engine = op.DubEngine(cfg, None, self.logs.append,
                                   preloaded_whisper=(fake_whisper, "fake", 0.01, cfg["model"]))
        self.engine.chunks_q = (queue_cls or RecordingQueue)(getattr(op, "_GAP", None))
        self.engine.audio_q = RecordingQueue()
        self.audio_items = []
        self._drain_stop = threading.Event()
        self.worker = threading.Thread(target=self.engine._worker, daemon=True)
        self.drain = threading.Thread(target=self._drain, daemon=True)

    def _drain(self):
        while not self._drain_stop.is_set():
            try:
                item = self.engine.audio_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                continue
            self.audio_items.append(item)

    def start(self):
        self.worker.start()
        self.drain.start()

    def wait_calls(self, n, timeout=8.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(self.fake_whisper.calls) >= n:
                return True
            time.sleep(0.02)
        return False

    def wait_audio(self, n, timeout=8.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(self.audio_items) >= n:
                return True
            time.sleep(0.02)
        return False

    def wait_idle(self, timeout=15.0, quiet_s=0.6):
        deadline = time.time() + timeout
        last_change = time.time()
        prev = None
        while time.time() < deadline:
            state = (self.engine.chunks_q.qsize(), len(self.fake_whisper.calls),
                     len(self.fake_http.calls), len(self.audio_items),
                     getattr(self.fake_whisper, "active", 0), getattr(self.fake_http, "active", 0))
            if state != prev:
                prev = state; last_change = time.time()
            if (self.engine.chunks_q.qsize() == 0 and len(self.audio_items) >= len(self.fake_http.calls)
                    and self.fake_http.active == 0 and time.time() - last_change >= quiet_s):
                return True
            time.sleep(0.05)
        return False

    def stop(self, timeout=8.0):
        self.engine.stop_ev.set()
        self.engine.chunks_q.put(None)
        self.worker.join(timeout=timeout)
        self._drain_stop.set()
        self.drain.join(timeout=2.0)
        return not self.worker.is_alive()


def feed_realtime(chunker, audio, real_time=True, block=320):
    """Push audio through the real chunker in 20 ms blocks; real_time paces to wall clock."""
    t0 = time.monotonic()
    for i in range(0, len(audio), block):
        if real_time:
            target = t0 + i / 16000.0
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        chunker.push(audio[i:i + block])
    return time.monotonic() - t0


def count_logs(logs, needle):
    return sum(1 for x in logs if needle in x)


def run_normal(op, capture_dir, out_dir):
    fa = load_capture_audio(capture_dir, 200.0, 16.0)
    fw = FakeWhisper(0.05); fh = FakeHttp(1.2)
    cfg = make_cfg(op, maxseg=4.0, silence=0.7, use_overlap=True)
    h = HarnessEngine(op, cfg, fw, fh)
    ch = h.engine._chunker()
    h.start()
    feed_t = feed_realtime(ch, fa)
    feed_realtime(ch, np.zeros(16000 * 2, dtype=np.float32), real_time=False)
    idle = h.wait_idle(timeout=15)
    logs = list(h.logs)
    stopped = h.stop()
    result = {
        "scenario": "normal_load", "audio_s": 18.0, "feed_wall_s": round(feed_t, 3),
        "chunks_enqueued": h.engine.chunks_q.item_count, "worker_calls": len(fw.calls),
        "tts_calls": len(fh.calls), "audio_cues": len(h.audio_items),
        "max_queue": h.engine.chunks_q.max_qsize, "gaps": h.engine.chunks_q.gaps,
        "stale_drops": count_logs(logs, "dropped "),
        "errors": sum(1 for x in logs if "error" in x.lower() or "failed" in x.lower()),
        "idle": idle, "stopped": stopped,
        "pass": bool(idle and stopped and len(fw.calls) > 0 and len(fh.calls) == len(fw.calls)
                     and count_logs(logs, "dropped ") == 0 and len(h.audio_items) >= len(fh.calls)),
        "logs_tail": logs[-8:],
    }
    (out_dir / "normal_load.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_overload(op, capture_dir, out_dir):
    fa = load_capture_audio(capture_dir, 200.0, 16.0)
    fw = FakeWhisper(0.05); fh = FakeHttp(6.0)
    cfg = make_cfg(op, maxseg=2.0, silence=0.5, use_overlap=True)
    h = HarnessEngine(op, cfg, fw, fh)
    ch = h.engine._chunker()
    h.start()
    feed_t = feed_realtime(ch, fa)
    feed_realtime(ch, np.zeros(16000 * 2, dtype=np.float32), real_time=False)
    # Wait briefly until bounded-queue stale drops are guaranteed to have happened.
    deadline = time.time() + 4.0
    while time.time() < deadline and h.engine.chunks_q.gaps == 0:
        time.sleep(0.1)
    time.sleep(0.4)
    logs = list(h.logs)
    alive_before_stop = h.worker.is_alive()
    stopped = h.stop(timeout=12)
    result = {
        "scenario": "overload_gap", "audio_s": 18.0, "feed_wall_s": round(feed_t, 3),
        "chunks_enqueued": h.engine.chunks_q.item_count, "worker_calls": len(fw.calls),
        "tts_calls": len(fh.calls), "audio_cues": len(h.audio_items),
        "max_queue": h.engine.chunks_q.max_qsize, "gaps": h.engine.chunks_q.gaps,
        "stale_drops": count_logs(logs, "dropped "),
        "errors": sum(1 for x in logs if "error" in x.lower() or "failed" in x.lower()),
        "alive_before_stop": alive_before_stop, "stopped": stopped,
        "pass": bool(alive_before_stop and stopped and h.engine.chunks_q.gaps >= 1
                     and count_logs(logs, "dropped ") >= 1 and count_logs(logs, "stale waiting chunk") >= 1
                     and len(fw.calls) >= 1 and count_logs(logs, "error") == 0),
        "logs_tail": logs[-12:],
    }
    (out_dir / "overload_gap.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_overlap_gap(op, capture_dir, out_dir):
    a = load_capture_audio(capture_dir, 200.0, 20.0)
    segs = [a[i * 48000:(i + 1) * 48000] for i in range(4)]  # 3.0 s speech slices
    fw = FakeWhisper(0.01); fh = FakeHttp(0.02)
    cfg = make_cfg(op, maxseg=9.0, silence=2.0, use_overlap=True, chunk_overlap=0.3)
    h = HarnessEngine(op, cfg, fw, fh)
    h.start()
    h.engine.chunks_q.put((segs[0], True)); h.wait_calls(1)
    h.engine.chunks_q.put((segs[1], True)); h.wait_calls(2)
    h.engine.chunks_q.put(op._GAP)
    h.engine.chunks_q.put((segs[2], True)); h.wait_calls(3)
    h.engine.chunks_q.put((segs[3], True)); h.wait_calls(4)
    h.wait_idle(timeout=8)
    h.engine.set_overlap(True, 0.5)   # real live change: old 0.3 s tail must be cleared
    h.engine.chunks_q.put((segs[0], True)); h.wait_calls(5)
    h.engine.chunks_q.put((segs[1], True)); h.wait_calls(6)
    h.wait_idle(timeout=8)
    stopped = h.stop()
    lengths = [c["len"] for c in fw.calls]
    base = 48000; ov = 4800; ov5 = 8000
    # call2 includes 0.3s overlap from call1; call3 after _GAP has base only;
    # call5 after live 0.5s switch has base only (old tail cleared); call6 includes new 0.5s tail.
    ok_overlap = len(lengths) >= 6 and lengths[1] == base + ov
    ok_gap_clear = len(lengths) >= 6 and lengths[2] == base
    ok_live_reset = len(lengths) >= 6 and lengths[4] == base
    ok_live_new = len(lengths) >= 6 and lengths[5] == base + ov5
    result = {
        "scenario": "overlap_gap_reset", "call_audio_samples": lengths[:6],
        "expected": {"with_overlap_03": base + ov, "base": base, "with_overlap_05": base + ov5},
        "overlap_added": ok_overlap, "gap_cleared_overlap": ok_gap_clear,
        "live_set_overlap_cleared_tail": ok_live_reset,
        "live_new_overlap_applied": ok_live_new, "stopped": stopped,
        "pass": bool(stopped and ok_overlap and ok_gap_clear and ok_live_reset and ok_live_new),
    }
    (out_dir / "overlap_gap_reset.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_auto_reset_timed(op, out_dir):
    fw = FakeWhisper(0.01); fh = FakeHttp(0.05)
    cfg = make_cfg(op, voice_label=op.REALTIME_CLONE_SINGLE_LABEL,
                   auto_reset_voices=True, auto_reset_seconds=1, auto_reset_graceful=False,
                   speaker_voices=False)
    h = HarnessEngine(op, cfg, fw, fh)
    h.start()
    time.sleep(2.35)
    logs = list(h.logs)
    ramp_set = h.engine._ramp_reset_ev.is_set()
    stopped = h.stop()
    resets = sum(1 for x in logs if "auto-reset every 1s" in x and "voices reset" in x)
    result = {
        "scenario": "auto_reset_timed", "resets": resets, "ramp_reset_event": ramp_set,
        "stopped": stopped, "pass": bool(stopped and resets >= 1 and ramp_set),
        "logs_tail": logs[-10:],
    }
    (out_dir / "auto_reset_timed.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_auto_reset_graceful(op, capture_dir, out_dir):
    audio = load_capture_audio(capture_dir, 200.0, 12.0)
    seg = audio[:48000]  # 3s
    fw = FakeWhisper(0.01); fh = FakeHttp(0.05)
    state = {"speaker": 0, "resets": 0}
    class FakeTracker:
        def __init__(self, *a, **k): pass
        def available(self): return True
        def assign(self, a):
            return {"known": True, "speaker": state["speaker"], "anchor": a,
                    "turns": [{"speaker": state["speaker"], "start": 0.0,
                               "end": len(a) / 16000.0}]}
        def reset(self): state["resets"] += 1
    fake_mod = types.ModuleType("speaker_diarize")
    fake_mod.SpeakerTracker = FakeTracker
    old_mod = sys.modules.get("speaker_diarize")
    old_ok = op.diarize_models_ok
    sys.modules["speaker_diarize"] = fake_mod
    op.diarize_models_ok = lambda: True
    try:
        cfg = make_cfg(op, voice_label=op.REALTIME_CLONE_SINGLE_DIAR_LABEL,
                       auto_reset_voices=True, auto_reset_seconds=1, auto_reset_graceful=True,
                       speaker_voices=True, use_overlap=False)
        h = HarnessEngine(op, cfg, fw, fh)
        h.start()
        h.engine.chunks_q.put((seg, False))
        h.wait_calls(1)
        time.sleep(1.35)  # let auto-reset become pending
        state["speaker"] = 1
        h.engine.chunks_q.put((seg, False))
        h.wait_calls(2)
        h.wait_idle(timeout=8)
        time.sleep(0.35)
        logs = list(h.logs)
        ramp_set = h.engine._ramp_reset_ev.is_set()
        stopped = h.stop()
        pending = sum(1 for x in logs if "auto-reset pending" in x)
        graceful_trigger = sum(1 for x in logs if "auto-reset graceful, speaker change" in x)
        result = {
            "scenario": "auto_reset_graceful", "pending_logs": pending,
            "graceful_resets": graceful_trigger, "tracker_resets": state["resets"],
            "ramp_reset_event": ramp_set, "stopped": stopped,
            "pass": bool(stopped and pending >= 1 and graceful_trigger >= 1
                         and state["resets"] >= 1 and ramp_set),
            "logs_tail": logs[-14:],
        }
        (out_dir / "auto_reset_graceful.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        op.diarize_models_ok = old_ok
        if old_mod is not None:
            sys.modules["speaker_diarize"] = old_mod
        else:
            sys.modules.pop("speaker_diarize", None)


def run_shutdown_relaunch(op, capture_dir, out_dir):
    audio = load_capture_audio(capture_dir, 200.0, 4.0)
    seg = audio[:48000]
    fw = FakeWhisper(0.01); fh = FakeHttp(0.6)
    cfg = make_cfg(op, use_overlap=False)
    h = HarnessEngine(op, cfg, fw, fh)
    h.start()
    h.engine.chunks_q.put((seg, False))
    t0 = time.time(); h.wait_calls(1, timeout=4)
    deadline = time.time() + 4
    while time.time() < deadline and not fh.started.is_set():
        time.sleep(0.01)
    stop_started = time.time()
    stopped = h.stop(timeout=4.0)
    stop_elapsed = time.time() - stop_started
    after_stop_audio = len(h.audio_items)
    # Relaunch fresh worker
    fw2 = FakeWhisper(0.01); fh2 = FakeHttp(0.05)
    h2 = HarnessEngine(op, cfg, fw2, fh2)
    h2.start()
    h2.engine.chunks_q.put((seg, False))
    ok2 = h2.wait_calls(1) and h2.wait_idle(timeout=4)
    stopped2 = h2.stop(timeout=3.0)
    result = {
        "scenario": "shutdown_relaunch", "stopped_during_tts": stopped,
        "stop_join_s": round(stop_elapsed, 3), "audio_after_stop": after_stop_audio,
        "relaunch_ok": stopped2 and bool(ok2), "relaunch_audio": len(h2.audio_items),
        "pass": bool(stopped and stop_elapsed < 3.0 and after_stop_audio == 0
                     and stopped2 and ok2 and len(h2.audio_items) >= 1),
    }
    (out_dir / "shutdown_relaunch.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_cpu_vad(op, capture_dir, out_dir):
    from transcribe_policy import vad_speech_seconds
    audio = load_capture_audio(capture_dir, 200.0, 60.0)
    segs = []
    cfg = make_cfg(op, maxseg=9.0, silence=2.0, ramp_up=True)
    eng = op.DubEngine(cfg, None, lambda s: None)
    ch = eng._chunker()
    ch.emit = lambda seg, max_cut=False: segs.append(seg)
    t0 = time.monotonic()
    for i in range(0, len(audio), 320):
        ch.push(audio[i:i + 320])
    for _ in range(100):  # 2s silence flush
        ch.push(np.zeros(320, dtype=np.float32))
    t_feed = time.monotonic() - t0
    t1 = time.monotonic()
    vad_s = [vad_speech_seconds(s) for s in segs]
    t_vad = time.monotonic() - t1
    total = t_feed + t_vad
    result = {
        "scenario": "cpu_vad_throughput", "audio_s": 60.0,
        "chunker_s": round(t_feed, 3), "silero_vad_s": round(t_vad, 3),
        "total_cpu_s": round(total, 4), "speed_factor": round(60.0 / max(total, 1e-9), 1),
        "ms_per_audio_minute": round(total * 1000.0, 2), "chunks": len(segs),
        "speech_s_values": [round(x, 2) for x in vad_s[:10]],
        "pass": bool(len(segs) >= 2 and total < 60.0 * 0.5),
    }
    (out_dir / "cpu_vad_throughput.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default="", help="comma-separated scenario names")
    args = ap.parse_args(argv)
    cap = Path(args.capture_dir).resolve()
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    op = load_opendub()
    scenarios = {
        "normal": lambda: run_normal(op, cap, out),
        "overload": lambda: run_overload(op, cap, out),
        "overlap_gap": lambda: run_overlap_gap(op, cap, out),
        "auto_timed": lambda: run_auto_reset_timed(op, out),
        "auto_graceful": lambda: run_auto_reset_graceful(op, cap, out),
        "shutdown": lambda: run_shutdown_relaunch(op, cap, out),
        "cpu_vad": lambda: run_cpu_vad(op, cap, out),
    }
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    results = []
    for name, fn in scenarios.items():
        if only and name not in only:
            continue
        print(f"RUN {name}", flush=True)
        try:
            res = fn()
            print(f"RESULT {name}: pass={res.get('pass')} keys={ {k: v for k, v in res.items() if k not in ('logs_tail',)} }", flush=True)
        except Exception as e:
            res = {"scenario": name, "pass": False, "error": f"{type(e).__name__}: {e}"}
            print(f"RESULT {name}: ERROR {e}", flush=True)
        results.append(res)
    (out / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = ["# Realtime-paced DubEngine harness report", ""]
    for r in results:
        md.append(f"- **{r.get('scenario')}**: {'PASS' if r.get('pass') else 'FAIL'}")
        for k, v in r.items():
            if k in ("scenario", "pass", "logs_tail"):
                continue
            md.append(f"  - {k}: {v}")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0 if all(r.get("pass") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
