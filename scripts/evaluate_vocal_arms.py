#!/usr/bin/env python3
"""Phase C offline evaluator for Arms A–E (vocal-stem gating/fallback on cached vocal stems).

Arms (all run with the same shared `TextGuardState` and `LanguageState` code as live):
- A: mix control (base policy, frozen default B7; override with --policy B8 to test label guard).
- B: diagnostic negative control (min_speech_s overrides, dev split only by default; not promotable).
- C: vocal-VAD gate (speech_s=vocal VAD seconds on base vocal stem; Whisper still sees mix audio).
- D: gated vocal-stem fallback ASR when mix skipped low-VAD or returned empty after retry, and
     vocal VAD >= v_min and vocal ratio >= r_min; fallback policy uses stricter logprob_floor.
- E: cross-view consistency — Arm D fallback candidate is accepted only when its token F1 with
     an unfiltered/gate-open mix decode on the same chunk reaches cross_f1.

Design notes / parity:
- Frozen policies in `transcribe_policy.BASELINE_POLICIES` are NEVER mutated. All arm policies
  are `dataclasses.replace` copies with deep-copied confidence profiles.
- Whisper model calls go through an in-memory cache wrapper: only actual model `transcribe` /
  `detect_language` calls are cached by audio hash + exact kwargs. Policy logic, `LanguageState`
  updates (`prepare_chunk`, `on_first_info`), and `TextGuardState` are executed fresh per arm.
- `LanguageState` advances once per chunk from the primary mix call. Vocal fallback passes
  `on_first_info` only when mix skipped precheck (no mix Whisper pass happened); cross-view
  mix-open helper never calls `on_first_info`. Pass --no-cache to verify uncached equivalence.
- Overlap ring buffer commits the mix combined audio (same sample indices as the stem overlap),
  keeping overlap tail samples in mix domain for subsequent mix transcription.

CLI:
  # Print a ready-to-edit JSON config template (no filesystem changes):
  python scripts/evaluate_vocal_arms.py --example-config

  # Validate inputs/coverage/labels with zero model loads:
  python scripts/evaluate_vocal_arms.py --config config.json --out OUT_DIR --dry-run

  # Smoke (40 chunks/run, small D/E grid), then full run; --resume skips completed arms:
  python scripts/evaluate_vocal_arms.py --config config.json --out OUT_DIR --limit 40 \
      --arms A,C,D --v-mins 1.0 --r-mins 0.2 --floors -1.35
  python scripts/evaluate_vocal_arms.py --config config.json --out OUT_DIR --models large-v3,medium,small --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from bench_guard import enforce_benchmark_allowed  # noqa: E402
from language_state import LanguageState  # noqa: E402
from replay_pipeline import (  # noqa: E402
    SAMPLE_RATE, _load_model, collect_raw_chunks, merge_raw_chunks, read_absolute_ranges, read_wav16,
)
from text_guard import TextGuardState, source_label_kind  # noqa: E402
from transcribe_policy import (  # noqa: E402
    WhisperPolicy, get_whisper_policy, vad_speech_seconds, transcribe_with_policy,
)

VERSION = "1.0.0"

# Offline audit-only phrase counters; NEVER used to filter/drop rows.
BROAD_OUTRO_RE = re.compile(
    r"(thank\s*you\s*for\s*watching|thanks?\s*for\s*watching|see\s*you\s*next\s*time|"
    r"اشتركوا في القناة|ترجمة نانسي|موسيقى)", re.I)


def _token_list(s: str) -> list[str]:
    return [t for t in re.findall(r"\w+", str(s or "").casefold()) if t != "_"]


def token_f1(ref: str, hyp: str) -> float:
    a, b = Counter(_token_list(ref)), Counter(_token_list(hyp))
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    p = inter / sum(b.values())
    r = inter / sum(a.values())
    return 0.0 if p + r == 0 else 2.0 * p * r / (p + r)


def token_recall(ref: str, hyp: str) -> float:
    a, b = Counter(_token_list(ref)), Counter(_token_list(hyp))
    if not a:
        return 1.0
    return sum((a & b).values()) / sum(a.values())


def _resolve_path(value: str | Path, base: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def example_config() -> dict:
    return {
        "task": "transcribe",
        "language": "auto",
        "lang_lock": False,
        "policy": "B7",
        "models": ["large-v3"],
        "device": "cuda",
        "compute_type": "float16",
        "overlap_s": 0.3,
        "collapse_enabled": True,
        "mix_open": {"vad_filter": False, "retry_enabled": False, "cross_f1": [0.4, 0.5, 0.6]},
        "arms": {
            "A": True,
            "B": {"enabled": False, "min_speech_s": [0.5, 0.0], "only_split": "dev"},
            "C": True,
            "D": {"enabled": True, "v_min": [1.0, 1.5], "r_min": [0.15, 0.20, 0.25],
                  "floors": [-1.35, -1.25]},
            "E": {"enabled": True, "cross_f1": [0.4, 0.5, 0.6]},
        },
        "runs": [
            {
                "name": "live3_dev",
                "capture_dir": "<path-to-debug-live3-20261227-1805>",
                "vocal_index": "<path-to-live3_index.json>",
                "split": "dev",
                "max_seconds": None,
                "labels_path": "",
            },
            {
                "name": "untouched_holdout",
                "capture_dir": "<path-to-untouched-capture>",
                "vocal_index": "<path-to-untouched-vocal_index.json>",
                "split": "holdout",
                "max_seconds": None,
                "labels_path": "",
            },
        ],
    }


def _arm_section(arms: dict, key: str) -> tuple[bool, dict]:
    v = (arms or {}).get(key, None)
    if v is None:
        return False, {}
    if isinstance(v, bool):
        return bool(v), {}
    if isinstance(v, dict):
        return bool(v.get("enabled", True)), dict(v)
    return bool(v), {}


def _num_tag(v: float) -> str:
    return str(v).replace("-", "m").replace(".", "p")


def with_policy_changes(policy: WhisperPolicy, *, policy_id: str | None = None,
                        min_speech_s: float | None = None,
                        logprob_floor: float | None = None,
                        confidence_gate: bool | None = None,
                        vad_filter: bool | None = None,
                        retry_enabled: bool | None = None,
                        emit_guard_logs: bool | None = None) -> WhisperPolicy:
    kw: dict[str, Any] = {}
    if policy_id is not None:
        kw["policy_id"] = policy_id
    if min_speech_s is not None:
        kw["min_speech_s"] = float(min_speech_s)
    if confidence_gate is not None:
        kw["confidence_gate"] = bool(confidence_gate)
    if vad_filter is not None:
        kw["vad_filter"] = vad_filter
        kw["retry_vad_filter"] = vad_filter
    if retry_enabled is not None:
        kw["retry_enabled"] = bool(retry_enabled)
    if emit_guard_logs is not None:
        kw["emit_guard_logs"] = bool(emit_guard_logs)
    if logprob_floor is not None:
        # Deep-copy profiles so frozen policy snapshots are never touched.
        profiles = json.loads(json.dumps(policy.confidence_profiles)) if policy.confidence_profiles else None
        if profiles is None:
            profiles = json.loads(json.dumps(__import__("text_guard").WHISPER_CONFIDENCE_PROFILES))
        for prof in profiles.values():
            prof["logprob_floor"] = float(logprob_floor)
        kw["confidence_profiles"] = profiles
    return replace(policy, **kw)


def build_mix_open_policy(base_policy: WhisperPolicy, cfg: dict | None = None) -> WhisperPolicy:
    cfg = cfg or {}
    return WhisperPolicy(
        policy_id="MIX_OPEN",
        vad_filter=cfg.get("vad_filter", False),
        retry_vad_filter=cfg.get("vad_filter", False),
        confidence_gate=bool(cfg.get("confidence_gate", False)),
        retry_enabled=bool(cfg.get("retry_enabled", False)),
        retry_mode="none",
        min_speech_s=float(cfg.get("min_speech_s", 0.0)),
        condition_on_previous_text=False,
        emit_guard_logs=False,
    )


def build_arm_specs(base_policy: WhisperPolicy, cfg: dict) -> list[dict]:
    arms_cfg = cfg.get("arms") or {}
    out: list[dict] = []

    # A is the pairwise control; include by default (can still be omitted via --arms).
    out.append({"id": "A", "kind": "control", "params": {}, "mix_policy": base_policy})

    en, bc = _arm_section(arms_cfg, "B")
    if en:
        for m in bc.get("min_speech_s", [0.5, 0.0]):
            mp = with_policy_changes(base_policy, policy_id=f"B_min{m}", min_speech_s=float(m))
            out.append({"id": f"B_min{_num_tag(float(m))}", "kind": "control", "diagnostic": True,
                        "only_split": bc.get("only_split", "dev"),
                        "params": {"min_speech_s": float(m)}, "mix_policy": mp})

    en, _ = _arm_section(arms_cfg, "C")
    if en:
        out.append({"id": "C", "kind": "vocal_gate", "params": {}, "mix_policy": base_policy})

    dc_section = arms_cfg.get("D") if isinstance(arms_cfg.get("D"), dict) else {}
    dc_default = {
        "v_min": dc_section.get("v_min", [1.0, 1.5]),
        "r_min": dc_section.get("r_min", [0.15, 0.20, 0.25]),
        "floors": dc_section.get("floors", [-1.35, -1.25]),
    }
    en, dc = _arm_section(arms_cfg, "D")
    if en:
        for v in dc.get("v_min", dc_default["v_min"]):
            for r in dc.get("r_min", dc_default["r_min"]):
                for fl in dc.get("floors", dc_default["floors"]):
                    v, r, fl = float(v), float(r), float(fl)
                    fp = with_policy_changes(base_policy, policy_id=f"FB_l{fl}",
                                             min_speech_s=0.0, logprob_floor=fl)
                    out.append({
                        "id": f"D_v{_num_tag(v)}_r{_num_tag(r)}_l{_num_tag(fl)}",
                        "kind": "vocal_fallback",
                        "params": {"v_min": v, "r_min": r, "floor": fl},
                        "mix_policy": base_policy, "fallback_policy": fp,
                    })

    en, ec = _arm_section(arms_cfg, "E")
    if en:
        cross_vals = ec.get("cross_f1", (cfg.get("mix_open") or {}).get("cross_f1", [0.4, 0.5, 0.6]))
        for v in ec.get("v_min", dc_default["v_min"]):
            for r in ec.get("r_min", dc_default["r_min"]):
                for fl in ec.get("floors", dc_default["floors"]):
                    for cf in cross_vals:
                        v, r, fl, cf = float(v), float(r), float(fl), float(cf)
                        fp = with_policy_changes(base_policy, policy_id=f"FB_l{fl}",
                                                 min_speech_s=0.0, logprob_floor=fl)
                        out.append({
                            "id": f"E_v{_num_tag(v)}_r{_num_tag(r)}_l{_num_tag(fl)}_c{_num_tag(cf)}",
                            "kind": "cross_view",
                            "params": {"v_min": v, "r_min": r, "floor": fl, "cross_f1": cf},
                            "mix_policy": base_policy, "fallback_policy": fp,
                            "mix_open_policy": build_mix_open_policy(base_policy, cfg.get("mix_open")),
                        })
    return out


def filter_arms(specs: list[dict], requested: str | None) -> list[dict]:
    if not requested:
        return specs
    want = [x.strip() for x in requested.split(",") if x.strip()]
    selected = []
    for w in want:
        if w == "B":
            selected.extend(s for s in specs if s["id"].startswith("B_"))
        elif w == "D":
            selected.extend(s for s in specs if s["kind"] == "vocal_fallback")
        elif w == "E":
            selected.extend(s for s in specs if s["kind"] == "cross_view")
        else:
            selected.extend(s for s in specs if s["id"] == w)
    seen, unique = set(), []
    for s in selected:
        if s["id"] not in seen:
            seen.add(s["id"])
            unique.append(s)
    return unique


def arm_public(spec: dict) -> dict:
    d = {k: spec[k] for k in ("id", "kind", "params") if k in spec}
    for opt in ("only_split", "diagnostic"):
        if opt in spec:
            d[opt] = spec[opt]
    return d


class DecodeCacheWhisper:
    """Caches only raw model outputs; policy + LanguageState logic still runs fresh."""

    def __init__(self, wm, enabled: bool = True):
        self.wm = wm
        self.enabled = bool(enabled)
        self._transcribe: dict[tuple, tuple[tuple, Any]] = {}
        self._detect: dict[tuple, tuple] = {}
        self.stats = {
            "transcribe_calls": 0, "transcribe_hits": 0, "transcribe_misses": 0,
            "detect_calls": 0, "detect_hits": 0, "detect_misses": 0, "model_wall_s": 0.0,
        }

    @staticmethod
    def _audio_key(audio) -> tuple[str, int]:
        arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        h = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()
        return h, int(arr.size)

    def transcribe(self, audio, **kwargs):
        self.stats["transcribe_calls"] += 1
        key = (self._audio_key(audio), json.dumps(kwargs, sort_keys=True, default=str))
        if self.enabled and key in self._transcribe:
            self.stats["transcribe_hits"] += 1
            segs, info = self._transcribe[key]
            return iter(segs), info
        t0 = time.perf_counter()
        raw_segs, info = self.wm.transcribe(audio, **kwargs)
        segs = tuple(raw_segs)
        self.stats["model_wall_s"] += time.perf_counter() - t0
        if self.enabled:
            self._transcribe[key] = (segs, info)
            self.stats["transcribe_misses"] += 1
        return iter(segs), info

    def detect_language(self, audio=None, **kwargs):
        self.stats["detect_calls"] += 1
        key = (self._audio_key(audio), json.dumps(kwargs, sort_keys=True, default=str))
        if self.enabled and key in self._detect:
            self.stats["detect_hits"] += 1
            return self._detect[key]
        t0 = time.perf_counter()
        res = self.wm.detect_language(audio=audio, **kwargs)
        self.stats["model_wall_s"] += time.perf_counter() - t0
        res = tuple(res) if isinstance(res, tuple) else res
        if self.enabled:
            self._detect[key] = res
            self.stats["detect_misses"] += 1
        return res

    def snapshot(self) -> dict:
        return dict(self.stats)

    def delta(self, before: dict) -> dict:
        now = self.snapshot()
        out = {k: now[k] - before.get(k, 0) for k in now if k != "model_wall_s"}
        out["model_wall_s"] = round(now["model_wall_s"] - before.get("model_wall_s", 0.0), 4)
        return out


def slice_ranges(audio: np.ndarray, ranges, expected_len: int | None = None) -> np.ndarray:
    parts = [audio[int(s):int(e)] for s, e in ranges]
    out = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if expected_len is not None and len(out) != int(expected_len):
        raise RuntimeError(f"range slice length {len(out)} != expected {expected_len}")
    return out


def _overlap_vocal_tail(vocal_audio: np.ndarray, chunk_ranges, tail_samples: int) -> np.ndarray:
    if tail_samples <= 0 or not chunk_ranges:
        return np.zeros(0, dtype=np.float32)
    end = int(chunk_ranges[-1][1])
    start = max(0, end - int(tail_samples))
    return np.asarray(vocal_audio[start:end], dtype=np.float32)


def _token_f1_safe(ref: str, hyp: str) -> float:
    return token_f1(ref, hyp) if ref else 0.0


def run_arm_stream(
    spec: dict, chunks: list[dict], *, wm: DecodeCacheWhisper, base_policy: WhisperPolicy,
    task: str, language: str, lang_lock: bool, overlap_s: float, collapse_enabled: bool,
    model_name: str, mix_audio_fn: Callable[[dict], np.ndarray], vocal_audio: np.ndarray,
    mix_vad_s: list[float], vocal_vad_s: list[float],
    mix_log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    """Simulate one arm's guard/language state across a consecutive chunk stream."""
    text_guards = TextGuardState(base_policy, overlap_samples=int(round(overlap_s * SAMPLE_RATE)),
                                 collapse_enabled=collapse_enabled)
    lang_state = LanguageState("auto" if str(language or "auto").lower() == "auto" else str(language))
    only_split = spec.get("only_split")
    kind = spec["kind"]
    mix_policy = spec.get("mix_policy", base_policy)
    rows = []
    for i, c in enumerate(chunks):
        target_split = True
        cur_kind = kind
        cur_mix_policy = mix_policy
        if only_split and c.get("split") != only_split:
            # Simulate outside target split with base policy so holdout guard state remains populated.
            target_split = False
            cur_kind = "control"
            cur_mix_policy = base_policy

        mix_overlap, _ = text_guards.take_overlap()
        mix_base = np.asarray(mix_audio_fn(c), dtype=np.float32)
        mix_audio = (np.concatenate([mix_overlap, mix_base])
                     if mix_overlap is not None and len(mix_overlap) else mix_base)
        base_dur = len(mix_base) / float(SAMPLE_RATE)
        comb_dur = len(mix_audio) / float(SAMPLE_RATE)
        logs: list[str] = []
        t0 = time.perf_counter()
        use_lang, _lock_now = lang_state.prepare_chunk(
            wm, mix_audio, comb_dur, lang_lock_cfg=lang_lock, log=logs.append)
        offer_info = lang_state.callback(log=logs.append)
        if cur_kind == "vocal_gate":
            gate_speech_s = float(vocal_vad_s[i])
        else:
            gate_speech_s = (float(mix_vad_s[i]) if mix_vad_s[i] is not None else None)
        res_mix = transcribe_with_policy(
            wm, mix_audio, task=task, language=use_lang, model_name=model_name,
            policy=cur_mix_policy, log=logs.append, on_first_info=offer_info,
            base_audio=mix_base, speech_s=gate_speech_s)

        out_res = res_mix
        fallback_candidate = False
        fallback_decoded = False
        fallback_selected = False
        cross_rejected = False
        cross_f1 = None
        voc_text = ""

        if cur_kind in ("vocal_fallback", "cross_view"):
            v_min = float(spec["params"]["v_min"])
            r_min = float(spec["params"]["r_min"])
            v_s = float(vocal_vad_s[i])
            ratio = (v_s / base_dur) if base_dur > 0 else 0.0
            mix_eligible = bool(res_mix.skipped_low_speech or not (res_mix.text or "").strip())
            if mix_eligible and v_s >= v_min and ratio >= r_min:
                fallback_candidate = True
                expected_base = sum(int(e) - int(s) for s, e in c["ranges"])
                if len(mix_base) != expected_base:
                    raise RuntimeError("base mix audio length does not match chunk sample ranges")
                voc_base = slice_ranges(vocal_audio, c["ranges"], expected_len=len(mix_base))
                tail_n = len(mix_overlap) if mix_overlap is not None else 0
                voc_tail = _overlap_vocal_tail(vocal_audio, c["ranges"], tail_n)
                if tail_n and len(voc_tail) != tail_n:
                    raise RuntimeError("vocal overlap tail length mismatch")
                voc_audio = (np.concatenate([voc_tail, voc_base])
                             if len(voc_tail) else voc_base)
                # Only pass language callback when mix precheck skipped (no mix Whisper first pass).
                fb_cb = offer_info if res_mix.skipped_low_speech else None
                res_voc = transcribe_with_policy(
                    wm, voc_audio, task=task, language=use_lang, model_name=model_name,
                    policy=spec["fallback_policy"], log=logs.append,
                    on_first_info=fb_cb, base_audio=voc_base)
                fallback_decoded = True
                voc_text = res_voc.text
                out_res = res_voc
                if cur_kind == "cross_view":
                    res_open = transcribe_with_policy(
                        wm, mix_audio, task=task, language=use_lang, model_name=model_name,
                        policy=spec["mix_open_policy"], log=logs.append,
                        on_first_info=None, base_audio=mix_base)
                    cross_f1 = round(token_f1(res_voc.text, res_open.text), 4)
                    if not res_voc.text or cross_f1 < float(spec["params"]["cross_f1"]):
                        cross_rejected = True
                        out_res = res_mix
                    else:
                        fallback_selected = True
                else:
                    fallback_selected = True

        gd = text_guards.evaluate(
            out_res.text, combined_audio=mix_audio, seg_is_max_cut=bool(c["max_cut"]),
            now=float(c.get("end_s", 0.0)), dur_s=comb_dur)
        elapsed = time.perf_counter() - t0
        st = gd.status
        out_status = st
        out_text = gd.text
        if st in ("empty", "loop_discarded"):
            out_status = "empty"
            out_text = ""
        elif st == "overlap_only":
            out_status = "overlap_only"
            out_text = ""
        elif st == "duplicate":
            out_status = "duplicate"
        elif st == "non_speech_label":
            out_status = "non_speech_label"
        else:
            out_status = "emitted"
            text_guards.note_emitted(gd.norm)

        rows.append({
            "index": i, "start_s": c["start_s"], "end_s": c["end_s"],
            "max_cut": bool(c["max_cut"]), "split": c.get("split", "unassigned"),
            "in_target_split": target_split,
            "label": c.get("label", "unlabeled"), "tier": c.get("tier"),
            "reference": c.get("reference") or "",
            "mix_policy_text": res_mix.text, "policy_text": out_res.text,
            "vocal_fallback_text": voc_text, "text": out_text, "status": out_status,
            "mix_skipped_low_speech": bool(res_mix.skipped_low_speech),
            "mix_vad_s": round(float(mix_vad_s[i]), 3) if mix_vad_s[i] is not None else None,
            "vocal_vad_s": round(float(vocal_vad_s[i]), 3) if vocal_vad_s[i] is not None else None,
            "fallback_candidate": fallback_candidate, "fallback_decoded": fallback_decoded,
            "fallback_selected": fallback_selected, "cross_rejected": cross_rejected,
            "cross_f1": cross_f1, "removed_overlap": gd.removed_overlap,
            "collapsed": gd.n_rep, "guard_logs": gd.logs, "logs": logs,
            "elapsed_s": round(elapsed, 4),
        })
    return rows


def _ratio(a: int | float, b: int | float):
    return (round(a / float(b), 4) if b else None)


def _labeled_group(rows: list[dict]) -> dict:
    speech = [r for r in rows if r.get("label") == "speech"]
    nonspeech = [r for r in rows if r.get("label") == "non_speech"]
    singing = [r for r in rows if r.get("label") == "singing"]
    disputed = [r for r in rows if r.get("label") == "disputed"]
    s_nonempty = sum(1 for r in speech if r["status"] == "emitted" and r["text"])
    ns_false = sum(1 for r in nonspeech if r["status"] == "emitted" and r["text"])
    s_with_ref = [r for r in speech if r.get("reference")]
    sing_with_ref = [r for r in singing if r.get("reference")]
    sing_nonempty = sum(1 for r in singing if r["status"] == "emitted" and r["text"])
    return {
        "speech_total": len(speech), "speech_non_empty": s_nonempty,
        "speech_empty": len(speech) - s_nonempty,
        "speech_miss_rate": _ratio(len(speech) - s_nonempty, len(speech)),
        "speech_ref_f1_mean": (round(sum(token_f1(r["reference"], r["text"]) for r in s_with_ref)
                                     / len(s_with_ref), 4) if s_with_ref else None),
        "non_speech_total": len(nonspeech), "non_speech_false_dubs": ns_false,
        "non_speech_false_dub_rate": _ratio(ns_false, len(nonspeech)),
        "singing_total": len(singing), "singing_non_empty": sing_nonempty,
        "singing_ref_f1_mean": (round(sum(token_f1(r["reference"], r["text"]) for r in sing_with_ref)
                                      / len(sing_with_ref), 4) if sing_with_ref else None),
        "disputed_total": len(disputed),
        "disputed_emitted": sum(1 for r in disputed if r["status"] == "emitted"),
    }


def _bootstrap_ci(diff_values: list[float], n_boot: int = 2000, seed: int = 20261229) -> list[float] | None:
    if not diff_values:
        return None
    rng = random.Random(seed)
    n = len(diff_values)
    vals = []
    for _ in range(n_boot):
        vals.append(sum(diff_values[rng.randrange(n)] for _ in range(n)) / n)
    vals.sort()
    lo = vals[max(0, int(0.025 * (n_boot - 1)))]
    hi = vals[min(n_boot - 1, int(0.975 * (n_boot - 1)))]
    return [round(lo, 4), round(hi, 4)]


def summarize_rows(rows: list[dict], *, capture_hours: float, wall_s: float,
                   cache_delta: dict) -> dict:
    target = [r for r in rows if r.get("in_target_split", True)]
    statuses = Counter(r["status"] for r in target)
    exact_music = sum(1 for r in target if r["status"] == "emitted" and source_label_kind(r["text"]) == "music")
    exact_credit = sum(1 for r in target if r["status"] == "emitted" and source_label_kind(r["text"]) == "credit")
    exact_cta = sum(1 for r in target if r["status"] == "emitted" and source_label_kind(r["text"]) == "cta")
    broad = sum(1 for r in target if r["status"] == "emitted" and BROAD_OUTRO_RE.search(r["text"]))
    out = {
        "target_chunks": len(target), "emitted": statuses.get("emitted", 0),
        "statuses": dict(statuses),
        "empty": statuses.get("empty", 0), "duplicate_skipped": statuses.get("duplicate", 0),
        "overlap_only": statuses.get("overlap_only", 0),
        "non_speech_label_skipped": statuses.get("non_speech_label", 0),
        "overlap_removed_chunks": sum(1 for r in target if r["removed_overlap"]),
        "repetition_collapsed_chunks": sum(1 for r in target if r["collapsed"]),
        "capture_hours": round(capture_hours, 4),
        "exact_labels_per_hour": _ratio(exact_music + exact_credit + exact_cta, capture_hours) if capture_hours else None,
        "exact_labels": {"music": exact_music, "credit": exact_credit, "cta": exact_cta,
                         "total": exact_music + exact_credit + exact_cta},
        "broad_outro_regex_per_hour": (_ratio(broad, capture_hours) if capture_hours else None),
        "fallback": {
            "candidates": sum(1 for r in target if r["fallback_candidate"]),
            "decoded": sum(1 for r in target if r["fallback_decoded"]),
            "selected_for_guards": sum(1 for r in target if r["fallback_selected"]),
            "emitted_after_guards": sum(1 for r in target
                                        if r["fallback_selected"] and r["status"] == "emitted"),
            "cross_rejected": sum(1 for r in target if r["cross_rejected"]),
        },
        "labels_by_tier": {},
        "timing": {"arm_wall_s": round(wall_s, 2), "model_calls_wall_s": cache_delta.get("model_wall_s"),
                   "model_transcribe_calls": cache_delta.get("transcribe_calls"),
                   "model_transcribe_hits": cache_delta.get("transcribe_hits"),
                   "note": "Arm A (uncached first pass when cache starts empty) pays real Whisper decode time; later arms only spend model_wall_s on cache misses. Use --no-cache for pure uncached timing."},
    }
    tiers = sorted({(r.get("tier") or "proxy") for r in target if r.get("label") != "unlabeled"})
    for t in tiers:
        out["labels_by_tier"][t] = _labeled_group([r for r in target if (r.get("tier") or "proxy") == t])
    out["labels_all"] = _labeled_group([r for r in target if r.get("label") != "unlabeled"])
    return out


def pairwise_summary(ref_rows: list[dict], arm_rows: list[dict], *, n_boot: int = 2000) -> dict:
    # Pair by stream position (index resets per capture when multiple runs are aggregated).
    pairs = [(a, b) for a, b in zip(ref_rows, arm_rows)
             if a.get("in_target_split", True) and b.get("in_target_split", True)]
    s_pairs = [(a, b) for a, b in pairs if a.get("label") == "speech"]
    ns_pairs = [(a, b) for a, b in pairs if a.get("label") == "non_speech"]
    better_miss = sum(1 for a, b in s_pairs if not (a["status"] == "emitted" and a["text"]) and (b["status"] == "emitted" and b["text"]))
    worse_miss = sum(1 for a, b in s_pairs if (a["status"] == "emitted" and a["text"]) and not (b["status"] == "emitted" and b["text"]))
    better_f1 = worse_f1 = 0
    for a, b in s_pairs:
        if not a.get("reference"):
            continue
        fa, fb = token_f1(a["reference"], a["text"]), token_f1(b["reference"], b["text"])
        if fb > fa + 0.01:
            better_f1 += 1
        elif fb < fa - 0.01:
            worse_f1 += 1
    ns_new_false = sum(1 for a, b in ns_pairs
                       if not (a["status"] == "emitted" and a["text"]) and (b["status"] == "emitted" and b["text"]))
    ns_reduced_false = sum(1 for a, b in ns_pairs
                           if (a["status"] == "emitted" and a["text"]) and not (b["status"] == "emitted" and b["text"]))
    diffs = [(1.0 if (b["status"] == "emitted" and b["text"]) else 0.0)
             - (1.0 if (a["status"] == "emitted" and a["text"]) else 0.0) for a, b in s_pairs]
    mean_net = round(sum(diffs) / len(diffs), 4) if diffs else None
    return {
        "speech_items": len(s_pairs), "miss_recovered": better_miss, "miss_newly_lost": worse_miss,
        "net_miss_recovered": better_miss - worse_miss,
        "net_speech_nonempty_rate_gain": mean_net,
        "net_speech_nonempty_rate_gain_95ci": _bootstrap_ci(diffs, n_boot=n_boot),
        "f1_better": better_f1, "f1_worse": worse_f1,
        "non_speech_new_false_dubs": ns_new_false, "non_speech_reduced_false_dubs": ns_reduced_false,
        "text_changed_rows": sum(1 for a, b in pairs if a["text"] != b["text"]),
    }


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")[:160]


def load_vocal_cache(index_path: Path) -> tuple[dict, np.ndarray, Path]:
    index_path = Path(index_path).resolve()
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    wav_rel = (idx.get("cache") or {}).get("vocal_wav")
    if not wav_rel:
        raise ValueError(f"{index_path} missing cache.vocal_wav")
    wav_path = (index_path.parent / wav_rel).resolve()
    if not wav_path.is_file():
        raise FileNotFoundError(wav_path)
    return idx, read_wav16(wav_path), wav_path


def load_labels_for_run(path: Path, chunks: list[dict], match_tol_s: float = 0.35) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    if items is None and isinstance(data, dict) and isinstance(data.get("labels"), list):
        items = data["labels"]
    if not isinstance(items, list):
        raise ValueError(f"{path}: labels JSON must be a list or {{'items': [...]}}")
    matched, unmatched = 0, []
    for item in items:
        found = None
        for c in chunks:
            if item.get("id") and c.get("id") == item["id"]:
                found = c
                break
            if item.get("start_s") is not None:
                if abs(float(c["start_s"]) - float(item["start_s"])) <= float(item.get("tol_s", match_tol_s)):
                    # Also require end closeness if end_s given so near-identical starts don't cross-match.
                    if item.get("end_s") is None or abs(float(c["end_s"]) - float(item["end_s"])) <= float(item.get("tol_s", match_tol_s)) + 1.0:
                        found = c
                        break
        if found is None:
            unmatched.append(item.get("id") or f"{item.get('start_s')}")
            continue
        found["label"] = item.get("label") or "disputed"
        found["tier"] = item.get("tier") or "proxy"
        found["reference"] = item.get("reference") or ""
        found["anchor_id"] = item.get("id") or found.get("id")
        matched += 1
    return {"requested": len(items), "matched": matched, "unmatched": unmatched}


def prepare_run_chunks(run_cfg: dict, base_dir: Path, *, limit: int | None = None,
                       covered_samples: int, vocal_audio: np.ndarray) -> tuple[list[dict], dict]:
    capture_dir = _resolve_path(run_cfg["capture_dir"], base_dir)
    session, raw, meta = collect_raw_chunks(capture_dir, max_seconds=run_cfg.get("max_seconds"))
    merged = merge_raw_chunks(raw)
    start_min = float(run_cfg.get("start_s", 0.0) or 0.0)
    end_max = run_cfg.get("end_s")
    chunks = [dict(c) for c in merged
              if float(c["end_s"]) > start_min and (end_max is None or float(c["start_s"]) < float(end_max))]
    default_split = run_cfg.get("split", "dev")
    blocks = run_cfg.get("split_blocks") or []
    for c in chunks:
        c["label"] = "unlabeled"
        c["tier"] = None
        c["reference"] = ""
        c["id"] = f"{run_cfg.get('name', capture_dir.name)}@{c['start_s']:.2f}-{c['end_s']:.2f}"
        c["split"] = default_split
        for b in blocks:
            if float(b["start_s"]) <= float(c["start_s"]) < float(b["end_s"]):
                c["split"] = b.get("split", default_split)
    n_limit = limit if limit is not None else run_cfg.get("limit")
    if n_limit is not None and int(n_limit) > 0:
        chunks = chunks[:int(n_limit)]
    covered = min(len(vocal_audio), int(covered_samples))
    bad = [c["id"] for c in chunks
           if any(int(s) < 0 or int(e) <= int(s) or int(e) > covered for s, e in c["ranges"])]
    if bad:
        raise ValueError(f"{len(bad)} chunks extend beyond vocal cache coverage (first: {bad[:3]}); "
                         "cache the full capture or lower max_seconds/limit in the run config")
    labels_info = None
    lp = run_cfg.get("labels_path") or ""
    if lp:
        labels_info = load_labels_for_run(_resolve_path(lp, base_dir), chunks)
    span_s = (max(float(c["end_s"]) for c in chunks) - min(float(c["start_s"]) for c in chunks)) if chunks else 0.0
    meta_out = {
        "capture_dir": str(capture_dir), "capture_total_s": round(float(meta["total_s"]), 3),
        "chunks": len(chunks), "span_s": round(span_s, 3),
        "capture_hours": round(span_s / 3600.0, 4),
        "splits": dict(Counter(c["split"] for c in chunks)),
        "label_counts": dict(Counter(c["label"] for c in chunks)),
        "labels_load": labels_info, "task": run_cfg.get("task", "transcribe"),
        "language": run_cfg.get("language", "auto"), "lang_lock": bool(run_cfg.get("lang_lock", False)),
    }
    return chunks, meta_out


def ensure_vad_arrays(run_name: str, chunks: list[dict], mix_audio_fn, vocal_audio,
                      out_dir: Path, use_cache: bool = True) -> tuple[list[float], list[float]]:
    vp = out_dir / "vad_cache" / f"{_safe_name(run_name)}.json"
    if use_cache and vp.is_file():
        try:
            d = json.loads(vp.read_text(encoding="utf-8"))
            if len(d.get("mix_vad_s", [])) == len(chunks) and len(d.get("vocal_vad_s", [])) == len(chunks):
                return [float(x) for x in d["mix_vad_s"]], [float(x) for x in d["vocal_vad_s"]]
        except Exception:
            pass
    mix_v, voc_v = [], []
    for c in chunks:
        mb = mix_audio_fn(c)
        vb = slice_ranges(vocal_audio, c["ranges"])
        mix_v.append(float(vad_speech_seconds(mb)))
        voc_v.append(float(vad_speech_seconds(vb)))
    if use_cache:
        vp.parent.mkdir(parents=True, exist_ok=True)
        vp.write_text(json.dumps({"mix_vad_s": mix_v, "vocal_vad_s": voc_v}) + "\n", encoding="utf-8")
    return mix_v, voc_v


def result_path(out_dir: Path, model: str, run_name: str, arm_id: str) -> Path:
    return out_dir / "results" / f"{_safe_name(model)}__{_safe_name(run_name)}__{_safe_name(arm_id)}.json"


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_evaluation(cfg: dict, out_dir: Path, base_dir: Path, *,
                   models: list[str] | None = None, arms_filter: str | None = None,
                   policy_id: str | None = None, language_override: str | None = None,
                   limit: int | None = None, no_cache: bool = False, resume: bool = False,
                   dry_run: bool = False, log=print) -> dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_policy = get_whisper_policy(policy_id or cfg.get("policy") or "B7")
    task = cfg.get("task", "transcribe")
    lang_val = language_override if language_override is not None else cfg.get("language", "auto")
    language = "auto" if str(lang_val).lower() in ("auto", "none") else str(lang_val)
    lang_lock = bool(cfg.get("lang_lock", False))
    device = cfg.get("device", "cuda")
    compute_type = cfg.get("compute_type", "float16")
    overlap_s = float(cfg.get("overlap_s", 0.3))
    collapse_enabled = bool(cfg.get("collapse_enabled", True))
    model_list = models or cfg.get("models") or ["large-v3"]
    specs = filter_arms(build_arm_specs(base_policy, cfg), arms_filter)
    if not specs:
        raise ValueError("no arms selected")
    if not any(s["id"] == "A" for s in specs) and arms_filter:
        # Ensure control A is present for pairwise comparisons if caller filtered arms.
        specs = filter_arms(build_arm_specs(base_policy, cfg), "A") + specs

    resolved_runs = []
    run_bundles = []
    for run_cfg in cfg.get("runs") or []:
        rname = str(run_cfg.get("name") or Path(run_cfg["capture_dir"]).name)
        vidx_path = _resolve_path(run_cfg["vocal_index"], base_dir)
        vidx, vocal_audio, vocal_wav_path = load_vocal_cache(vidx_path)
        # Verify cache belongs to this capture's PCM content.
        from cache_vocal_stems import hash_capture_pcm
        capture_dir = _resolve_path(run_cfg["capture_dir"], base_dir)
        cap_sha, _cap_samples = hash_capture_pcm(capture_dir)
        expected_sha = (vidx.get("capture") or {}).get("sha256_pcm")
        if expected_sha and expected_sha != cap_sha:
            raise ValueError(f"{rname}: vocal cache capture SHA mismatch ({expected_sha} != {cap_sha})")
        run_for_prep = dict(run_cfg)
        run_for_prep["task"] = run_cfg.get("task", task)
        run_for_prep["language"] = run_cfg.get("language", language)
        chunks, run_meta = prepare_run_chunks(
            run_for_prep, base_dir, limit=limit,
            covered_samples=int((vidx.get("capture") or {}).get("covered_samples") or len(vocal_audio)),
            vocal_audio=vocal_audio)
        run_meta["capture_sha_match"] = True
        resolved_runs.append((rname, run_cfg, chunks, vocal_audio, run_meta, vidx))
        run_bundles.append({
            "name": rname, "chunks": len(chunks), "meta": run_meta,
            "vocal_wav_sha256": (vidx.get("cache") or {}).get("sha256"),
            "vocal_wav": str(vocal_wav_path),
        })

    if dry_run:
        summary = {
            "mode": "dry_run", "version": VERSION, "policy": base_policy.policy_id,
            "task": task, "language": language, "lang_lock": lang_lock,
            "models": model_list, "arms": [arm_public(s) for s in specs],
            "runs": run_bundles, "gpu_loaded": False,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _write_json(out_dir / "dry_run.json", summary)
        return summary

    # Real model runs: enforce safety before any GPU work.
    needs_gpu = str(device).lower() == "cuda"
    enforce_benchmark_allowed(needs_gpu=needs_gpu, cpu_threads=4)

    for model in model_list:
        log(f"\n=== model {model} ===")
        wm = _load_model(model, device, compute_type)
        cwm = DecodeCacheWhisper(wm, enabled=not no_cache)
        try:
            for rname, run_cfg, chunks, vocal_audio, run_meta, vidx in resolved_runs:
                run_language = run_cfg.get("language", language)
                if isinstance(run_language, str) and run_language.lower() in ("auto", "none"):
                    run_language_norm = "auto" if run_language.lower() == "auto" else (cfg.get("language") or "auto")
                else:
                    run_language_norm = str(run_language)
                run_task = run_cfg.get("task", task)
                run_lang_lock = bool(run_cfg.get("lang_lock", lang_lock))
                log(f"run {rname} ({len(chunks)} chunks): preparing VAD arrays (CPU)")
                cur_capture_dir = Path(run_meta["capture_dir"])
                mix_audio_fn = lambda c, cd=cur_capture_dir: read_absolute_ranges(cd, c["ranges"])
                mix_vad_s, vocal_vad_s = ensure_vad_arrays(rname, chunks, mix_audio_fn, vocal_audio, out_dir)

                def mix_fn(c, fn=mix_audio_fn):
                    return fn(c)

                for spec in specs:
                    rp = result_path(out_dir, model, rname, spec["id"])
                    sig_obj = {
                        "version": VERSION, "model": model, "run_name": rname,
                        "capture_dir": run_meta["capture_dir"], "first": chunks[0]["start_s"], "last": chunks[-1]["end_s"],
                        "chunk_ranges": [[list(x) for x in c["ranges"]] for c in chunks],
                        "arm": arm_public(spec), "policy_id": base_policy.policy_id,
                        "task": run_task, "language": run_language_norm, "lang_lock": run_lang_lock,
                        "overlap_s": overlap_s, "collapse_enabled": collapse_enabled,
                        "vocal_sha": (vidx.get("cache") or {}).get("sha256"),
                        "mix_open": cfg.get("mix_open") or {},
                    }
                    sig = hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()
                    if resume and rp.is_file():
                        old = json.loads(rp.read_text(encoding="utf-8"))
                        if old.get("signature") == sig:
                            log(f"  skip {spec['id']} (resumed)")
                            continue
                    before = cwm.snapshot()
                    t0 = time.perf_counter()
                    log(f"  {model} {rname} {spec['id']}...")
                    rows = run_arm_stream(
                        spec, chunks, wm=cwm, base_policy=base_policy, task=run_task,
                        language=run_language_norm, lang_lock=run_lang_lock, overlap_s=overlap_s,
                        collapse_enabled=collapse_enabled, model_name=model,
                        mix_audio_fn=mix_fn, vocal_audio=vocal_audio,
                        mix_vad_s=mix_vad_s, vocal_vad_s=vocal_vad_s)
                    wall_s = time.perf_counter() - t0
                    cache_delta = cwm.delta(before)
                    rmeta = {k: run_meta[k] for k in ("capture_dir", "chunks", "span_s", "splits", "label_counts")}
                    summary = summarize_rows(rows, capture_hours=run_meta["capture_hours"],
                                             wall_s=wall_s, cache_delta=cache_delta)
                    _write_json(rp, {
                        "version": VERSION, "signature": sig, "model": model, "run_name": rname,
                        "arm": arm_public(spec), "summary": summary, "meta": rmeta, "rows": rows,
                    })
        finally:
            try:
                del wm
            except Exception:
                pass
            import gc
            gc.collect()

    summary = build_summary(cfg, out_dir, model_list, specs, base_policy.policy_id,
                            task, language, lang_lock, resolved_runs, no_cache)
    _write_json(out_dir / "summary.json", summary)
    write_markdown_report(out_dir / "report.md", summary)
    return summary


def _load_saved_rows(out_dir: Path, model: str, run_name: str, arm_id: str) -> list[dict]:
    p = result_path(out_dir, model, run_name, arm_id)
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("rows") or []


def build_summary(cfg, out_dir, model_list, specs, policy_id, task, language, lang_lock,
                  resolved_runs, no_cache) -> dict:
    out = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": policy_id, "task": task, "language": language, "lang_lock": lang_lock,
        "models": list(model_list), "no_cache": bool(no_cache), "arms": [arm_public(s) for s in specs],
        "models_detail": {}, "warnings": [
            "Metrics using auto-label references (large-v3 consensus) are proxy, not human ground truth.",
            "Arm B is diagnostic negative control on dev only; never use B results for promotion.",
            "Singing buckets are reported separately and never traded against non-speech precision.",
            "No frozen policy or default config is changed by this script.",
        ],
    }
    for model in model_list:
        m_detail = {"runs": {}, "aggregate": {}}
        for rname, _rc, chunks, _va, rmeta, _vidx in resolved_runs:
            hours = rmeta["capture_hours"]
            ref_rows = _load_saved_rows(out_dir, model, rname, "A")
            r_entry = {"meta": rmeta, "arms": {}, "pairwise_vs_A": {}}
            for spec in specs:
                rp = result_path(out_dir, model, rname, spec["id"])
                if not rp.is_file():
                    continue
                payload = json.loads(rp.read_text(encoding="utf-8"))
                s = payload["summary"]
                r_entry["arms"][spec["id"]] = s
                if spec["id"] != "A" and ref_rows:
                    r_entry["pairwise_vs_A"][spec["id"]] = pairwise_summary(ref_rows, payload.get("rows") or [])
            m_detail["runs"][rname] = r_entry

        # Aggregate across runs for the same policy/arm.
        all_arm_ids = [s["id"] for s in specs]
        for aid in all_arm_ids:
            parts = []
            for rname, _rc, _chunks, _va, rmeta, _vidx in resolved_runs:
                p = result_path(out_dir, model, rname, aid)
                if p.is_file():
                    parts.append((json.loads(p.read_text(encoding="utf-8")), rmeta["capture_hours"]))
            if not parts:
                continue
            combined = {
                "target_chunks": sum(x["summary"]["target_chunks"] for x, _ in parts),
                "emitted": sum(x["summary"]["emitted"] for x, _ in parts),
                "empty": sum(x["summary"]["empty"] for x, _ in parts),
                "duplicate_skipped": sum(x["summary"]["duplicate_skipped"] for x, _ in parts),
                "non_speech_label_skipped": sum(x["summary"]["non_speech_label_skipped"] for x, _ in parts),
                "capture_hours": round(sum(h for _, h in parts), 4),
                "exact_labels": {k: sum(x["summary"]["exact_labels"][k] for x, _ in parts)
                                 for k in ("music", "credit", "cta", "total")},
                "fallback": {k: sum(x["summary"]["fallback"][k] for x, _ in parts)
                             for k in ("candidates", "decoded", "selected_for_guards", "emitted_after_guards", "cross_rejected")},
            }
            lbl_combined = _aggregate_labels_from_rows(out_dir, model, resolved_runs, aid)
            combined["labels_all"] = lbl_combined.get("all", {})
            combined["labels_by_tier"] = {k: v for k, v in lbl_combined.items() if k != "all"}

            # Pairwise aggregate against A.
            pair_agg = None
            if aid != "A":
                ref_all, arm_all = [], []
                for rname, _rc, _chunks, _va, _rmeta, _vidx in resolved_runs:
                    rr = _load_saved_rows(out_dir, model, rname, "A")
                    ar = _load_saved_rows(out_dir, model, rname, aid)
                    if rr and ar:
                        ref_all.extend(rr)
                        arm_all.extend(ar)
                pair_agg = pairwise_summary(ref_all, arm_all) if ref_all and arm_all else None
            m_detail["aggregate"][aid] = {"summary": combined, "pairwise_vs_A": pair_agg}
        out["models_detail"][model] = m_detail
    return out


def _aggregate_labels_from_rows(out_dir: Path, model: str, resolved_runs: list, aid: str) -> dict:
    rows = []
    for rname, *_rest in resolved_runs:
        rows.extend(_load_saved_rows(out_dir, model, rname, aid))
    target = [r for r in rows if r.get("in_target_split", True)]
    out = {"all": _labeled_group_all_tiers(target)}
    for t in sorted({(r.get("tier") or "proxy") for r in target if r.get("label") != "unlabeled"}):
        out[t] = _labeled_group([r for r in target if (r.get("tier") or "proxy") == t])
    return out


def _labeled_group_all_tiers(target: list[dict]) -> dict:
    rows = [r for r in target if r.get("label") != "unlabeled"]
    d = _labeled_group(rows)
    sing_ref = [r for r in rows if r.get("label") == "singing" and r.get("reference")]
    d["singing_ref_f1_mean"] = (round(sum(token_f1(r["reference"], r["text"]) for r in sing_ref) / len(sing_ref), 4)
                                if sing_ref else None)
    return d


def write_markdown_report(path: Path, summary: dict) -> None:
    lines = [
        "# Phase C vocal-stem Arms A–E evaluation report",
        "",
        f"Generated: {summary['created_utc']} · version {summary['version']} · policy **{summary['policy']}** · "
        f"task `{summary['task']}` · language `{summary['language']}` (lock={summary['lang_lock']})",
        "",
        "Notes: pairings are against Arm A (mix control). Arms B are diagnostic dev-only negative controls. "
        "Label metrics are proxy unless anchors are Tier-1. `model_wall_s` on Arm A is real first-pass Whisper time; "
        "later cached arms only show cache-miss model time.",
        "",
    ]
    for w in summary["warnings"]:
        lines.append(f"- {w}")
    for model in summary["models"]:
        lines.append(f"\n## Model {model}\n")
        md = summary["models_detail"][model]
        lines.append("### Aggregate across runs\n")
        lines.append("| Arm | Chunks | Emitted | Empty | Dup skips | Label skips | Exact labels/h | Fallback selected | Labeled speech empty | Non-speech false dubs | vs A net miss recovered [95% CI] | F1 +/− |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for aid, rec in md["aggregate"].items():
            s, p = rec["summary"], rec["pairwise_vs_A"]
            lb = (s.get("labels_all") or {})
            ci = "—"
            net = "—"
            f1pm = "—"
            if p:
                net = f"{p['net_miss_recovered']:+d}" + (f" [{p['net_speech_nonempty_rate_gain_95ci']}]" if p.get("net_speech_nonempty_rate_gain_95ci") else "")
                f1pm = f"{p['f1_better']}/{p['f1_worse']}"
            elph = s.get("exact_labels_per_hour")
            lines.append(f"| {aid} | {s['target_chunks']} | {s['emitted']} | {s['empty']} | {s['duplicate_skipped']} | "
                         f"{s['non_speech_label_skipped']} | {elph if elph is not None else '—'} | "
                         f"{s['fallback']['selected_for_guards']} | "
                         f"{(str(lb['speech_empty'])+'/'+str(lb['speech_total'])) if lb.get('speech_total') is not None else '—'} | "
                         f"{(str(lb['non_speech_false_dubs'])+'/'+str(lb['non_speech_total'])) if lb.get('non_speech_total') is not None else '—'} | "
                         f"{net} | {f1pm} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--example-config", action="store_true", help="print JSON config template and exit")
    ap.add_argument("--config", default="", help="JSON config file path")
    ap.add_argument("--out", default="", help="output directory under untracked recordings/")
    ap.add_argument("--models", default="", help="comma-separated ASR models (default config models)")
    ap.add_argument("--arms", default="", help="comma-separated arm IDs/groups, e.g. A,C,D,E or A,C,D")
    ap.add_argument("--policy", default="", help="base Whisper policy ID (default config policy, B7)")
    ap.add_argument("--language", default="", help="override language (auto or code like ar)")
    ap.add_argument("--v-mins", default="", help="D/E sweep override, e.g. 1.0,1.5")
    ap.add_argument("--r-mins", default="", help="D/E sweep override, e.g. 0.15,0.2,0.25")
    ap.add_argument("--floors", default="", help="D/E fallback floor sweep override, e.g. -1.35,-1.25")
    ap.add_argument("--cross-f1", default="", help="E cross-view F1 threshold override, e.g. 0.4,0.5,0.6")
    ap.add_argument("--limit", type=int, default=None, help="max chunks per run (smoke)")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs/arms/coverage only; no model/GPU load")
    ap.add_argument("--no-cache", action="store_true", help="disable model call cache (slower, uncached)")
    ap.add_argument("--resume", action="store_true", help="skip matching already-completed result files")
    args = ap.parse_args(argv)

    if args.example_config:
        print(json.dumps(example_config(), ensure_ascii=False, indent=2))
        return 0
    if not args.config or not args.out:
        ap.error("--config and --out are required (or use --example-config)")

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_dir = cfg_path.parent

    # Apply CLI sweep overrides onto arm config without mutating frozen files.
    arms_cfg = dict(cfg.get("arms") or {})
    for key, val in (("v-mins", args.v_mins), ("r-mins", args.r_mins), ("floors", args.floors)):
        if val:
            fk = key.replace("-", "_").replace("v_mins", "v_min").replace("r_mins", "r_min")
            for sec_name in ("D", "E"):
                cur = arms_cfg.get(sec_name)
                if cur is False or (isinstance(cur, dict) and cur.get("enabled") is False):
                    continue
                cur_d = dict(cur) if isinstance(cur, dict) else {}
                cur_d["enabled"] = True
                cur_d[fk] = _float_list(val)
                arms_cfg[sec_name] = cur_d
    if args.cross_f1:
        ec = arms_cfg.get("E")
        ec = dict(ec) if isinstance(ec, dict) else {}
        ec["enabled"] = True
        ec["cross_f1"] = _float_list(args.cross_f1)
        arms_cfg["E"] = ec
    if args.arms:
        # Allow --arms B to enable Arm B section if omitted/disabled in config.
        if "B" in [x.strip() for x in args.arms.split(",")] and not _arm_section(arms_cfg, "B")[0]:
            arms_cfg["B"] = {"enabled": True, "min_speech_s": [0.5, 0.0], "only_split": "dev"}
    cfg["arms"] = arms_cfg
    if args.arms:
        # Persist requested-only arm selection in config? Keep full config; filter_arms below selects.
        pass

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    summary = run_evaluation(
        cfg, Path(args.out), base_dir, models=models, arms_filter=(args.arms or None),
        policy_id=args.policy or None, language_override=(args.language or None),
        limit=args.limit, no_cache=args.no_cache, resume=args.resume, dry_run=args.dry_run)
    if args.dry_run:
        print(f"DRY RUN OK: {len(summary['runs'])} run(s), {len(summary['arms'])} arm spec(s), GPU loaded={summary['gpu_loaded']}")
        for r in summary["runs"]:
            print(f"  {r['name']}: chunks={r['chunks']} splits={r['meta']['splits']} labels={r['meta']['label_counts']}")
    else:
        print(f"Wrote {Path(args.out).resolve() / 'summary.json'} and report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
