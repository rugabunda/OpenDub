"""Offline Stage 3 scene-router simulator (synthetic labeled scenarios, CPU-only).

This is a fast deterministic router check; it is NOT a substitute for the labeled real-capture
corpus A/B required before promoting Stage 3. Scenarios exercise the two-axis router on
phone/no-music, speech-over-music, singing/music performance, brief FireRed speech spikes,
music gaps, and transitions into speech/phone.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from music_scene import MusicSceneRouter  # noqa: E402

DT = 0.25


def _steps(seconds):
    return int(round(seconds / DT))


def _scenario_sequence():
    """Return list of (name, duration_s, truth_fn, sample_fn, eval_from_s)."""
    def const(v):
        return lambda t: v

    def phone_sample(t):
        return {"vocal_db": -24.0, "acc_db": -92.0, "speech": 0.9, "singing": 0.0, "music": 0.0}

    def news_sample(t):
        return {"vocal_db": -22.0, "acc_db": -28.0, "speech": 0.8, "singing": 0.0, "music": 0.9}

    def song_sample(t):
        # FireRed sometimes emits brief speech spikes inside singing; router must hold.
        spike = (6.0 <= t < 7.0) or (13.0 <= t < 14.0)
        return {"vocal_db": -24.0, "acc_db": -27.0, "speech": 0.45 if spike else 0.0,
                "singing": 0.92, "music": 1.0}

    def instrumental_sample(t):
        return {"vocal_db": -90.0, "acc_db": -30.0, "speech": 0.0, "singing": 0.0, "music": 0.95}

    def song_to_speech_sample(t):
        if t < 6.0:
            return {"vocal_db": -24.0, "acc_db": -27.0, "speech": 0.0, "singing": 0.95, "music": 1.0}
        return {"vocal_db": -22.0, "acc_db": -27.0, "speech": 0.85, "singing": 0.05, "music": 0.8}

    def song_to_speech_truth(t):
        return "music_performance" if t < 6.0 else "speech_over_music"

    def song_to_phone_sample(t):
        if t < 6.0:
            return {"vocal_db": -24.0, "acc_db": -27.0, "speech": 0.0, "singing": 0.95, "music": 1.0}
        return {"vocal_db": -24.0, "acc_db": -95.0, "speech": 0.9, "singing": 0.0, "music": 0.0}

    def song_to_phone_truth(t):
        return "music_performance" if t < 6.0 else "speech_only"

    def brief_gap_sample(t):
        if 5.0 <= t < 5.5:
            return {"vocal_db": -22.0, "acc_db": -95.0, "speech": 0.8, "singing": 0.0, "music": 0.0}
        return {"vocal_db": -22.0, "acc_db": -28.0, "speech": 0.8, "singing": 0.0, "music": 0.9}

    def silence_sample(t):
        return {"vocal_db": -120.0, "acc_db": -120.0, "speech": 0.0, "singing": 0.0, "music": 0.0}

    return [
        ("phone_no_music", 20.0, const("speech_only"), phone_sample, 0.25),
        ("speech_over_music_news", 20.0, const("speech_over_music"), news_sample, 0.25),
        ("singing_song", 20.0, const("music_performance"), song_sample, 2.0),
        ("instrumental_music", 20.0, const("music_performance"), instrumental_sample, 2.0),
        ("song_to_speech_over_music", 20.0, song_to_speech_truth, song_to_speech_sample, 2.0),
        ("song_to_phone", 20.0, song_to_phone_truth, song_to_phone_sample, 2.0),
        ("speech_over_music_brief_gap", 12.0, const("speech_over_music"), brief_gap_sample, 0.25),
        ("uncertain_silence", 8.0, const("speech_only"), silence_sample, 0.25),
    ]


def run():
    scenarios = []
    all_pass = True
    for name, dur_s, truth_fn, sample_fn, eval_from in _scenario_sequence():
        router = MusicSceneRouter()
        t = 0.0
        rows = []
        for i in range(_steps(dur_s)):
            t = (i + 1) * DT
            s = sample_fn(t)
            dec = router.update(t, s["vocal_db"], s["acc_db"], s["speech"],
                                s["singing"], s["music"], dt=DT)
            rows.append({
                "t": round(t, 3), "truth": truth_fn(t), "scene": dec.scene,
                "changed": dec.changed, "reason": dec.reason,
                "layer_on": dec.scene in ("speech_over_music", "music_performance"),
                "tts_allowed": dec.scene != "music_performance",
            })
        ev = [r for r in rows if r["t"] >= eval_from]
        phone_raw_s = 0.0
        transition_phone_raw_s = 0.0
        perf_tts_s = 0.0
        truth_perf_s = 0.0
        pred_perf_truth_perf_s = 0.0
        flips = 0
        prev_scene = None
        max_transition_latency = 0.0
        grace_s = 1.25
        truth_changed_at = None
        pending_transition_t = None
        pending_transition_target = None
        last_truth = None
        for r in rows:
            if last_truth is not None and r["truth"] != last_truth:
                truth_changed_at = r["t"]
                pending_transition_t = r["t"]
                pending_transition_target = r["truth"]
            last_truth = r["truth"]
            in_transition = (truth_changed_at is not None
                             and (r["t"] - truth_changed_at) <= grace_s)
            if r["t"] >= eval_from:
                if r["truth"] == "speech_only" and r["layer_on"]:
                    if in_transition:
                        transition_phone_raw_s += DT
                    else:
                        phone_raw_s += DT
                if r["truth"] == "music_performance":
                    truth_perf_s += DT
                    if r["scene"] == "music_performance":
                        pred_perf_truth_perf_s += DT
                    if r["tts_allowed"]:
                        perf_tts_s += DT
                if prev_scene is not None and r["scene"] != prev_scene:
                    flips += 1
                prev_scene = r["scene"]
                if pending_transition_t is not None and r["scene"] == pending_transition_target:
                    max_transition_latency = max(
                        max_transition_latency, r["t"] - pending_transition_t)
                    pending_transition_t = None
                    pending_transition_target = None
            else:
                prev_scene = r["scene"]
        preservation = (pred_perf_truth_perf_s / truth_perf_s) if truth_perf_s > 0 else 1.0
        checks = {
            "phone_no_raw_original_steady": phone_raw_s == 0.0,
            "performance_tts_suppressed": perf_tts_s == 0.0,
            "music_preservation_ge_95pct": (preservation >= 0.95 if truth_perf_s > 0 else True),
            "transition_latency_le_1_5s": max_transition_latency <= 1.5,
        }
        ok = all(checks.values())
        all_pass = all_pass and ok
        scenarios.append({
            "name": name, "duration_s": dur_s, "eval_from_s": eval_from,
            "transition_grace_s": grace_s,
            "pass": ok, "checks": checks,
            "phone_raw_original_seconds": round(phone_raw_s, 2),
            "phone_raw_original_during_transition_seconds": round(transition_phone_raw_s, 2),
            "performance_tts_allowed_seconds": round(perf_tts_s, 2),
            "music_preservation": round(preservation, 3),
            "scene_changes_after_eval_start": flips,
            "transition_latency_s": round(max_transition_latency, 2),
            "final_scene": rows[-1]["scene"] if rows else router.scene,
        })
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": "synthetic_router_simulation (not a labeled real-corpus gate)",
        "dt_s": DT,
        "scenarios": scenarios,
        "pass": bool(all_pass),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="optional JSON path")
    args = ap.parse_args(argv)
    report = run()
    print(json.dumps(report, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"saved: {out}")
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
