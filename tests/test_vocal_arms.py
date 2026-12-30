import copy
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_vocal_arms as eva  # noqa: E402
from evaluate_vocal_arms import (  # noqa: E402
    DecodeCacheWhisper, build_arm_specs, filter_arms, pairwise_summary, run_arm_stream,
)
from transcribe_policy import get_whisper_policy  # noqa: E402

SR = 16000


class FakeWM:
    def __init__(self):
        self.mix_text = {}
        self.mix_open_text = {}
        self.vocal_text = {}
        self.main_info_lang = "fr"
        self.open_info_lang = "de"
        self.calls = []
        self.detect_calls = 0

    def transcribe(self, audio, **kwargs):
        b = np.asarray(audio, dtype=np.float32).tobytes()
        self.calls.append((b, dict(kwargs)))
        is_open = kwargs.get("vad_filter") is False
        if b in self.vocal_text:
            txt = self.vocal_text[b]
            lang = self.main_info_lang
        elif is_open:
            txt = self.mix_open_text.get(b, "")
            lang = self.open_info_lang
        else:
            txt = self.mix_text.get(b, "")
            lang = self.main_info_lang
        info = SimpleNamespace(language=lang, language_probability=0.99)
        segs = ([SimpleNamespace(text=txt, no_speech_prob=0.1, avg_logprob=-0.2)]
                if txt else [])
        return iter(segs), info

    def detect_language(self, audio=None, **kwargs):
        self.detect_calls += 1
        return ("ar", 0.95, None)


def make_fixture(lengths):
    chunks, mixes, vocals = [], [], []
    vocal_parts = []
    pos = 0
    for i, dur in enumerate(lengths):
        n = int(round(dur * SR))
        cid = f"c{i}"
        ranges = [[pos, pos + n]]
        chunks.append({"id": cid, "start_s": pos / SR, "end_s": (pos + n) / SR,
                       "ranges": ranges, "max_cut": False, "split": "dev",
                       "label": "unlabeled", "tier": None, "reference": ""})
        m = np.full(n, 0.11 + 0.05 * i, dtype=np.float32)
        v = np.full(n, -0.23 - 0.03 * i, dtype=np.float32)
        mixes.append(m)
        vocal_parts.append(v)
        pos += n
    vocal_audio = np.concatenate(vocal_parts)
    mmap = {c["id"]: m for c, m in zip(chunks, mixes)}
    vmap = {c["id"]: v for c, v in zip(chunks, vocal_parts)}
    return chunks, mmap, vocal_audio, vmap


def run_spec(spec, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm=None, language="ar", lang_lock=False):
    fake = wm or FakeWM()
    cwm = DecodeCacheWhisper(fake, enabled=True)
    rows = run_arm_stream(
        spec, chunks, wm=cwm, base_policy=base, task="transcribe", language=language,
        lang_lock=lang_lock, overlap_s=0.0, collapse_enabled=True, model_name="large-v3",
        mix_audio_fn=lambda c: mmap[c["id"]], vocal_audio=vocal_audio,
        mix_vad_s=mix_v, vocal_vad_s=voc_v)
    return rows, fake, cwm


class VocalArmsTests(unittest.TestCase):
    def test_arm_spec_grids_and_frozen_policy_immutability(self):
        base = get_whisper_policy("B7")
        before = copy.deepcopy(base.confidence_profiles)
        cfg = {
            "arms": {
                "A": True,
                "B": {"enabled": True, "min_speech_s": [0.5, 0.0]},
                "C": True,
                "D": {"enabled": True, "v_min": [1.0, 1.5], "r_min": [0.15, 0.2], "floors": [-1.35, -1.25]},
                "E": {"enabled": True, "cross_f1": [0.5]},
            },
        }
        specs = build_arm_specs(base, cfg)
        # A + 2 B + C + 8 D + 8 E
        self.assertEqual(len(specs), 20)
        self.assertEqual(base.confidence_profiles, before)
        d_specs = [s for s in specs if s["kind"] == "vocal_fallback"]
        self.assertEqual(len(d_specs), 8)
        for s in d_specs:
            self.assertEqual(s["fallback_policy"].confidence_profiles["large-v3"]["logprob_floor"], s["params"]["floor"])
        only_ad = filter_arms(specs, "A,D")
        self.assertTrue(any(s["id"] == "A" for s in only_ad))
        self.assertTrue(all(s["id"] == "A" or s["kind"] == "vocal_fallback" for s in only_ad))

    def test_decode_cache_caches_by_audio_and_kwargs(self):
        fake = FakeWM()
        fake.mix_text = {b"aaaa": "hello"}
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        fake.mix_text = {a.tobytes(): "hello world"}
        cwm = DecodeCacheWhisper(fake, enabled=True)
        s1, _ = cwm.transcribe(a, language="ar", task="transcribe")
        s2, _ = cwm.transcribe(a.copy(), language="ar", task="transcribe")
        self.assertEqual("".join(x.text for x in s1), "hello world")
        self.assertEqual("".join(x.text for x in s2), "hello world")
        cwm.transcribe(a, language="ar", task="translate")
        cwm.detect_language(audio=a)
        cwm.detect_language(audio=a)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.detect_calls, 1)
        self.assertEqual(cwm.stats["transcribe_hits"], 1)
        self.assertEqual(cwm.stats["transcribe_misses"], 2)
        self.assertEqual(cwm.stats["detect_hits"], 1)
        self.assertEqual(cwm.stats["detect_misses"], 1)

    def test_arm_c_uses_vocal_vad_gate_but_keeps_mix_asr(self):
        base = get_whisper_policy("B7")
        chunks, mmap, vocal_audio, vmap = make_fixture([2.0, 2.0])
        c0, c1 = chunks[0], chunks[1]
        m0, m1 = mmap[c0["id"]], mmap[c1["id"]]
        wm = FakeWM()
        wm.mix_text = {m0.tobytes(): "quiet recovered words", m1.tobytes(): "second line"}
        spec_a = {"id": "A", "kind": "control", "params": {}, "mix_policy": base}
        spec_c = {"id": "C", "kind": "vocal_gate", "params": {}, "mix_policy": base}
        mix_v, voc_v = [0.0, 5.0], [1.5, 5.0]
        rows_a, _, _ = run_spec(spec_a, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm)
        rows_c, _, _ = run_spec(spec_c, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm)
        self.assertEqual(rows_a[0]["status"], "empty")     # mix VAD 0 fails 1.0 s precheck
        self.assertEqual(rows_c[0]["status"], "emitted")  # vocal VAD 1.5 passes; Whisper sees mix
        self.assertEqual(rows_c[0]["text"], "quiet recovered words")
        self.assertEqual(rows_c[0]["mix_vad_s"], 0.0)
        self.assertEqual(rows_c[0]["vocal_vad_s"], 1.5)
        self.assertFalse(rows_c[0]["fallback_decoded"])

    def test_arm_d_vad_and_ratio_gates_and_floor_policy(self):
        base = get_whisper_policy("B7")
        chunks, mmap, vocal_audio, _vmap = make_fixture([2.0, 2.0, 8.0])
        vtexts = ["real recovered phrase", "low vad should not decode", "low ratio should not decode"]
        wm = FakeWM()
        voc_text_map = {}
        for c, txt in zip(chunks, vtexts):
            s, e = c["ranges"][0]
            voc_text_map[vocal_audio[s:e].tobytes()] = txt
        wm.vocal_text = voc_text_map
        spec_d = {
            "id": "D", "kind": "vocal_fallback",
            "params": {"v_min": 1.0, "r_min": 0.2},
            "mix_policy": base,
            "fallback_policy": get_whisper_policy("B7"),  # replaced below with floor variant via helper
        }
        from evaluate_vocal_arms import with_policy_changes
        spec_d["fallback_policy"] = with_policy_changes(base, min_speech_s=0.0, logprob_floor=-1.25)
        mix_v, voc_v = [0.0, 0.0, 0.0], [1.5, 0.5, 1.2]
        rows, _, _ = run_spec(spec_d, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm)
        self.assertTrue(rows[0]["fallback_candidate"] and rows[0]["fallback_selected"])
        self.assertEqual(rows[0]["status"], "emitted")
        self.assertEqual(rows[0]["text"], "real recovered phrase")
        self.assertFalse(rows[1]["fallback_candidate"])  # vocal VAD .5 < v_min 1.0
        self.assertEqual(rows[1]["status"], "empty")
        self.assertFalse(rows[2]["fallback_candidate"])  # ratio 1.2/8 = .15 < .2

    def test_arm_e_cross_view_accepts_and_rejects_and_language_updates_once(self):
        base = get_whisper_policy("B7")
        chunks, mmap, vocal_audio, vmap = make_fixture([2.0, 2.0])
        voc_a = vocal_audio[chunks[0]["ranges"][0][0]:chunks[0]["ranges"][0][1]]
        m1 = mmap[chunks[1]["id"]]
        wm = FakeWM()
        wm.vocal_text = {voc_a.tobytes(): "alpha beta gamma"}
        wm.mix_open_text = {m1.tobytes(): "completely unrelated words"}  # c1 mix open text set below per test
        # Use two runs to isolate accept vs reject; c0 is fallback for both.
        # Test accept on c0 with a cross-open match on mix c0 audio? mix open uses mix audio of c0 (empty mix_text).
        m0 = mmap[chunks[0]["id"]]
        wm.mix_open_text = {m0.tobytes(): "alpha beta gamma"}
        from evaluate_vocal_arms import build_mix_open_policy, with_policy_changes
        spec_e = {
            "id": "E", "kind": "cross_view",
            "params": {"v_min": 1.0, "r_min": 0.2, "cross_f1": 0.5},
            "mix_policy": base,
            "fallback_policy": with_policy_changes(base, min_speech_s=0.0, logprob_floor=-1.35),
            "mix_open_policy": build_mix_open_policy(base),
        }
        # c0 mix skipped precheck; fallback runs with fr info (locks ar? info language is fr) -> lang_arg=fr;
        # cross open returns de info but must NOT change lang_arg; c1 mix must run with language="fr".
        mix_v, voc_v = [0.0, 5.0], [1.5, 5.0]
        rows, fake, _ = run_spec(spec_e, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm,
                                 language="auto", lang_lock=True)
        self.assertEqual(rows[0]["status"], "emitted")
        self.assertTrue(rows[0]["fallback_selected"])
        self.assertEqual(rows[1]["text"], "")  # c1 mix_text was empty in this map -> retry empty
        c1_calls = [kw for b, kw in fake.calls if b == m1.tobytes() and kw.get("task") == "transcribe"]
        self.assertTrue(c1_calls)
        self.assertEqual(c1_calls[0]["language"], "fr")

        # Now cross reject case: make c0 mix-open disagree strongly.
        wm2 = FakeWM()
        wm2.vocal_text = {voc_a.tobytes(): "alpha beta gamma"}
        wm2.mix_open_text = {m0.tobytes(): "totally different unrelated sentence"}
        rows2, _, _ = run_spec(spec_e, base, chunks, mmap, vocal_audio, mix_v, voc_v, wm2)
        self.assertTrue(rows2[0]["cross_rejected"])
        self.assertFalse(rows2[0]["fallback_selected"])
        self.assertEqual(rows2[0]["status"], "empty")

    def test_unlocked_auto_detect_language_once_per_chunk_even_with_helpers(self):
        base = get_whisper_policy("B7")
        chunks, mmap, vocal_audio, _vmap = make_fixture([2.0, 2.0, 2.0])
        wm = FakeWM()
        spec_e = {
            "id": "E", "kind": "cross_view",
            "params": {"v_min": 1.0, "r_min": 0.1, "cross_f1": 0.5},
            "mix_policy": base,
            "fallback_policy": base,
            "mix_open_policy": base,
        }
        from evaluate_vocal_arms import build_mix_open_policy, with_policy_changes
        spec_e["fallback_policy"] = with_policy_changes(base, min_speech_s=0.0, logprob_floor=-1.35)
        spec_e["mix_open_policy"] = build_mix_open_policy(base)
        # Force all mixes skipped precheck -> fallback runs for all 3; cross helpers also run.
        rows, _fake, cwm = run_spec(spec_e, base, chunks, mmap, vocal_audio,
                                    [0.0, 0.0, 0.0], [1.5, 1.5, 1.5], wm,
                                    language="auto", lang_lock=False)
        self.assertEqual(len(rows), 3)
        self.assertEqual(cwm.stats["detect_calls"], 3)
        self.assertEqual(wm.detect_calls, 3)

    def test_pairwise_summary_pairs_by_position_across_multiple_runs(self):
        ref = [
            {"index": 0, "in_target_split": True, "label": "speech", "status": "emitted", "text": "a b"},
            {"index": 0, "in_target_split": True, "label": "speech", "status": "empty", "text": ""},
        ]
        arm = [
            {"index": 0, "in_target_split": True, "label": "speech", "status": "empty", "text": ""},
            {"index": 0, "in_target_split": True, "label": "speech", "status": "emitted", "text": "c d"},
        ]
        p = pairwise_summary(ref, arm, n_boot=100)
        self.assertEqual((p["miss_recovered"], p["miss_newly_lost"]), (1, 1))
        self.assertEqual(p["text_changed_rows"], 2)

    def test_run_evaluation_dry_run_and_mocked_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            chunks, mmap, vocal_audio, _vmap = make_fixture([2.0, 2.0])
            chunks[0].update({"label": "speech", "tier": "tier1", "reference": "quiet recovered words"})
            chunks[1].update({"label": "non_speech", "tier": "tier1"})
            wm = FakeWM()
            wm.mix_text = {mmap[chunks[0]["id"]].tobytes(): "quiet recovered words"}

            rmeta = {
                "capture_dir": str(root), "capture_total_s": 4.0, "chunks": len(chunks),
                "span_s": 4.0, "capture_hours": 4.0 / 3600.0,
                "splits": {"dev": 2}, "label_counts": {"speech": 1, "non_speech": 1},
            }
            fake_idx = {"capture": {"sha256_pcm": "abc", "covered_samples": len(vocal_audio)},
                        "cache": {"sha256": "vocalsha"}}
            cfg = {
                "policy": "B7", "task": "transcribe", "language": "ar", "models": ["large-v3"],
                "device": "cuda", "arms": {"A": True, "C": True, "D": False, "E": False},
                "runs": [{"name": "r0", "capture_dir": str(root), "vocal_index": str(root / "idx.json")}],
            }
            rmap = {tuple(tuple(x) for x in c["ranges"]): mmap[c["id"]] for c in chunks}
            rpatches = [
                patch.object(eva, "load_vocal_cache", return_value=(fake_idx, vocal_audio, root / "v.wav")),
                patch.object(eva, "prepare_run_chunks", return_value=(chunks, rmeta)),
                patch.object(eva, "enforce_benchmark_allowed", return_value={}),
                patch.object(eva, "_load_model", return_value=wm),
                patch.object(eva, "ensure_vad_arrays", return_value=([2.0, 2.0], [2.0, 2.0])),
                patch.object(eva, "read_absolute_ranges",
                             side_effect=lambda cd, ranges: rmap[tuple(tuple(x) for x in ranges)]),
                patch("cache_vocal_stems.hash_capture_pcm", return_value=("abc", len(vocal_audio))),
            ]
            for p in rpatches:
                p.start()
            try:
                dry = eva.run_evaluation(cfg, out_dir, root, arms_filter="A,C", dry_run=True, log=lambda _s: None)
                self.assertTrue(dry["gpu_loaded"] is False)
                self.assertTrue((out_dir / "dry_run.json").is_file())
                s = eva.run_evaluation(cfg, out_dir, root, arms_filter="A,C", log=lambda _s: None)
                self.assertIn("A", s["models_detail"]["large-v3"]["aggregate"])
                self.assertTrue((out_dir / "report.md").is_file())
                a_path = eva.result_path(out_dir, "large-v3", "r0", "A")
                before = json.loads(a_path.read_text(encoding="utf-8"))
                self.assertEqual(before["summary"]["emitted"], 1)
                # Resume leaves completed output byte-identical.
                mt = a_path.stat().st_mtime_ns
                eva.run_evaluation(cfg, out_dir, root, arms_filter="A,C", resume=True, log=lambda _s: None)
                self.assertEqual(a_path.stat().st_mtime_ns, mt)
            finally:
                for p in reversed(rpatches):
                    p.stop()


if __name__ == "__main__":
    unittest.main()
