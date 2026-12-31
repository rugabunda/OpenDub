"""Stage 2 Stem Bus calibration, hop-latency, and zero-underrun soak harness.

Runs only with OpenDub stopped for real GPU runs: `bench_guard.enforce_benchmark_allowed(needs_gpu=True)`
raises while any OpenDub process or held instance lock is detected. Use `--fake-delay` for a
lightweight CPU-only harness smoke test (no model load, allowed during live OpenDub).

Gate targets (see docs/HARMOCRONO-2026-12-30.md M4 Stage 2):
  - measured separator lag within <= 1 ms of the cross-correlation reference
  - separator hop p95 < 10 ms
  - mixer underruns == 0, dropped blocks == 0, discontinuities == 0, separator_resets == 1
  - duration default 900 s (15 min); use 1800 s for the full 30 min soak
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from bench_guard import enforce_benchmark_allowed, query_gpu_memory  # noqa: E402
from stem_bus import (  # noqa: E402
    HOP, SAMPLE_RATE, StemBus, StemMixer, estimate_delay_samples, measure_separator_delay,
)

DEFAULT_CACHE = ROOT / "models" / ".cache" / "harmochrono-hf"
NOMINAL_DELAY = 2528


class _FakeDelaySep:
    """Deterministic fake separator: stems are the source delayed by `delay_frames`."""

    def __init__(self, delay_frames: int):
        self.delay_frames = int(delay_frames)
        self.algorithmic_delay_samples = int(delay_frames)
        self.resets = 0
        self._hist = np.zeros((0, 2), dtype=np.float32)

    def reset(self):
        self.resets += 1
        self._hist = np.zeros((0, 2), dtype=np.float32)

    def step_10ms(self, frame):
        x = np.asarray(frame, dtype=np.float32).reshape(-1, 2)
        self._hist = np.concatenate([self._hist, x], axis=0)
        end = len(self._hist) - self.delay_frames
        start = end - HOP
        out = np.zeros((HOP, 2), dtype=np.float32)
        if start >= 0:
            out[:] = self._hist[start:end]
        elif end > 0:
            out[-start:] = self._hist[0:end]
        return out * 0.25, out * 0.75


def _synth_source(seconds: float = 16.0) -> np.ndarray:
    n = int(round(seconds * SAMPLE_RATE))
    rng = np.random.default_rng(12345)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * t)
    left = (0.22 * np.sin(2 * np.pi * 220 * t)
            + 0.12 * np.sin(2 * np.pi * 330 * t + 0.4)
            + 0.06 * mod * np.sin(2 * np.pi * 880 * t)
            + 0.03 * rng.standard_normal(n))
    right = (0.20 * np.sin(2 * np.pi * 220 * t + 0.15)
             + 0.14 * np.sin(2 * np.pi * 440 * t + 0.9)
             + 0.05 * mod * np.sin(2 * np.pi * 1320 * t)
             + 0.03 * rng.standard_normal(n))
    return np.stack([left, right], axis=1).astype(np.float32)


def _load_audio(path: str | None) -> np.ndarray:
    if not path:
        return _synth_source()
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x[:, :1], 2, axis=1)
    else:
        x = x[:, :2]
    if int(sr) != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, int(sr) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def _reference_streaming_lag(separator, x: np.ndarray, max_lag: int = 9600):
    """Compare streaming sum(vocals+accompaniment) with delay-removed process_array output."""
    seg = np.ascontiguousarray(x[: min(len(x), SAMPLE_RATE * 8)], dtype=np.float32)
    if len(seg) < SAMPLE_RATE:
        return None
    try:
        ref_v, ref_a = separator.process_array(seg, 48000)
        ref = np.asarray(ref_v, dtype=np.float32) + np.asarray(ref_a, dtype=np.float32)
    except Exception as e:
        return {"error": str(e)[:160]}
    try:
        if hasattr(separator, "reset"):
            separator.reset()
        vocs, accs = [], []
        for i in range(len(seg) // HOP):
            v, a = separator.step_10ms(seg[i * HOP:(i + 1) * HOP])
            vocs.append(np.asarray(v, dtype=np.float32).reshape(-1, 2))
            accs.append(np.asarray(a, dtype=np.float32).reshape(-1, 2))
        if hasattr(separator, "reset"):
            separator.reset()
        stream = np.concatenate([np.concatenate(vocs, axis=0) + np.concatenate(accs, axis=0)], axis=0)
        n = min(len(ref), len(stream))
        return estimate_delay_samples(ref[:n], stream[:n], max_lag_frames=max_lag)
    except Exception as e:
        return {"error": str(e)[:160]}


def _run_soak(separator, x: np.ndarray, delay_frames: int, seconds: float,
              prefill_seconds: float = 0.30, block_frames: int = 960):
    bus = StemBus(separator, delay_frames=int(delay_frames),
                  capacity_frames=SAMPLE_RATE * 3, threaded=True)
    bus.start()
    mixer = StemMixer(bus, start_frame=0)
    cap = 0
    src_pos = 0
    prefill = int(round(prefill_seconds * SAMPLE_RATE))
    playing = False
    blocks = max(1, int(math.ceil(seconds * SAMPLE_RATE / float(block_frames))))
    tick = block_frames / float(SAMPLE_RATE)
    t0 = time.perf_counter()
    render_errors = 0
    try:
        for k in range(blocks):
            # Loop source audio, arbitrary block size.
            if src_pos >= len(x):
                src_pos = 0
            end = src_pos + block_frames
            if end <= len(x):
                blk = x[src_pos:end]
            else:
                tail = x[src_pos:]
                blk = np.concatenate([tail, x[:end - len(x)]], axis=0)
            src_pos = (src_pos + block_frames) % len(x)
            bus.feed_capture(cap, blk)
            cap += len(blk)
            if not playing:
                ready = bus.ready_end(("original", "vocals", "accompaniment"))
                if cap >= prefill and ready >= cap - prefill:
                    mixer.cursor = max(0, cap - prefill)
                    playing = True
            if playing:
                try:
                    # Read both aligned streams continuously; values are discarded.
                    mixer.render(len(blk), original_gain=0.25, accompaniment_gain=0.75)
                except Exception:
                    render_errors += 1
            deadline = t0 + (k + 1) * tick
            rem = deadline - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
    finally:
        bus.stop(timeout=2.0)
    elapsed = time.perf_counter() - t0
    stats = bus.stats
    stats.update({
        "soak_seconds_requested": float(seconds),
        "soak_seconds_elapsed": round(elapsed, 3),
        "mixer_underruns": int(mixer.underruns),
        "mixer_underrun_frames": int(mixer.underrun_frames),
        "mixer_blocks": int(mixer.blocks),
        "render_errors": int(render_errors),
    })
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", help="48 kHz or resamplable stereo WAV; synthetic signal if omitted")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--soak-seconds", type=float, default=900.0,
                    help="soak duration (default 900 s = 15 min; use 1800 for 30 min)")
    ap.add_argument("--prefill-seconds", type=float, default=0.30)
    ap.add_argument("--fake-delay", type=int, default=None,
                    help="use a deterministic fake separator (harness smoke test; no GPU/model)")
    ap.add_argument("--out", help="optional JSON report path")
    args = ap.parse_args(argv)

    fake = args.fake_delay is not None
    if fake:
        # CPU-only, single-threaded harness smoke is live-safe; no model loading.
        enforce_benchmark_allowed(needs_gpu=False, cpu_threads=1)
        sep = _FakeDelaySep(int(args.fake_delay))
        label = f"fake delay {args.fake_delay} frames"
    else:
        enforce_benchmark_allowed(needs_gpu=True)
        from harmochrono_live import load_harmochrono_separator, prepare_ort_gpu_overlay
        prepare_ort_gpu_overlay(print)
        sep, label = load_harmochrono_separator(args.cache_dir, log=print)

    x = _load_audio(args.audio)
    nominal = int(getattr(sep, "algorithmic_delay_samples", NOMINAL_DELAY) or NOMINAL_DELAY)
    calib_need = min(len(x), max(SAMPLE_RATE, int(SAMPLE_RATE * 1.5)))
    t0 = time.perf_counter()
    meas = measure_separator_delay(sep, x[:calib_need], max_lag_frames=9600)
    cal_elapsed = time.perf_counter() - t0
    if fake:
        ref = {"lag_samples": int(args.fake_delay),
               "lag_ms": round(args.fake_delay * 1000.0 / SAMPLE_RATE, 3), "score": 1.0}
    else:
        ref = _reference_streaming_lag(sep, x, max_lag=9600)
    if ref and "lag_samples" in ref:
        ref_lag = int(ref["lag_samples"])
        cal_lag = int(meas.get("lag_samples", nominal))
        if meas.get("used_calibration"):
            use_delay = cal_lag
        else:
            use_delay = nominal
        cal_error_ms = (use_delay - ref_lag) * 1000.0 / SAMPLE_RATE
        ref_info = {"lag_samples": ref_lag, "lag_ms": ref.get("lag_ms"), "score": ref.get("score")}
    else:
        use_delay = int(meas.get("lag_samples", nominal)) if meas.get("used_calibration") else nominal
        cal_error_ms = None
        ref_info = ref or {"error": "reference unavailable"}

    before_gpu = query_gpu_memory() if not fake else None
    soak = _run_soak(sep, x, use_delay, args.soak_seconds,
                     prefill_seconds=args.prefill_seconds)
    after_gpu = query_gpu_memory() if not fake else None

    checks = {
        "calibration_within_1ms": (cal_error_ms is not None and abs(cal_error_ms) <= 1.0),
        "hop_p95_under_10ms": bool(soak.get("hop_ms_p95", 999.0) < 10.0),
        "zero_mixer_underruns": int(soak.get("mixer_underruns", 1)) == 0,
        "zero_dropped_blocks": int(soak.get("dropped_blocks", 1)) == 0,
        "zero_discontinuities": int(soak.get("discontinuities", 1)) == 0,
        "single_startup_reset": int(soak.get("separator_resets", 0)) == 1,
        "zero_render_errors": int(soak.get("render_errors", 1)) == 0,
    }
    ok = all(checks.values())
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "separator": label,
        "audio": args.audio or "synthetic",
        "nominal_delay_frames": nominal,
        "calibration": meas,
        "calibration_seconds": round(cal_elapsed, 3),
        "reference": ref_info,
        "used_delay_frames": int(use_delay),
        "used_delay_ms": round(use_delay * 1000.0 / SAMPLE_RATE, 3),
        "calibration_error_ms": (None if cal_error_ms is None else round(cal_error_ms, 4)),
        "soak": soak,
        "gpu_before": before_gpu,
        "gpu_after": after_gpu,
        "checks": checks,
        "pass": bool(ok),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved: {out}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
