import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay_pipeline as rp  # noqa: E402


class ReplayPipelineTests(unittest.TestCase):
    def test_merge_raw_chunks_respects_merge_and_idle_flush(self):
        cfg = {"merge_min": 2.0, "idle_flush": 0.9, "hold_cap": 9.0}
        raw = [
            {"range": [0, 16000], "max_cut": False, "emit_s": 1.0, "rms": 0.1},
            {"range": [16000, 32000], "max_cut": True, "emit_s": 1.5, "rms": 0.2},
            {"range": [64000, 80000], "max_cut": False, "emit_s": 6.0, "rms": 0.05},
        ]
        merged = rp.merge_raw_chunks(raw, cfg)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["ranges"], [(0, 16000), (16000, 32000)])
        self.assertTrue(merged[0]["max_cut"])
        self.assertAlmostEqual(merged[0]["dur_s"], 2.0)
        self.assertEqual(merged[1]["ranges"], [(64000, 80000)])
        self.assertAlmostEqual(merged[1]["dur_s"], 1.0)

        # A >= idle_flush gap flushes a held short chunk alone before the next arrives.
        raw2 = [
            {"range": [0, 8000], "max_cut": False, "emit_s": 1.0, "rms": 0.1},
            {"range": [32000, 40000], "max_cut": False, "emit_s": 2.0, "rms": 0.1},
        ]
        merged2 = rp.merge_raw_chunks(raw2, cfg)
        self.assertEqual(len(merged2), 2)
        self.assertEqual(merged2[0]["ranges"], [(0, 8000)])
        self.assertEqual(merged2[1]["ranges"], [(32000, 40000)])

    def test_attach_flag_tags_and_select_chunks(self):
        chunks = [
            {"start_s": 0.0, "end_s": 9.0, "rms": 0.1, "flag_tags": set()},
            {"start_s": 10.0, "end_s": 19.0, "rms": 0.001, "flag_tags": set()},
            {"start_s": 30.0, "end_s": 39.0, "rms": 0.1, "flag_tags": set()},
        ]
        rp.attach_flag_tags(chunks, [(19.5, ("duplicate_skipped",))])
        self.assertNotIn("duplicate_skipped", chunks[0]["flag_tags"])
        self.assertIn("duplicate_skipped", chunks[1]["flag_tags"])
        picked = rp.select_chunks(chunks, max_clips=2, seed=1)
        self.assertLessEqual(len(picked), 2)
        self.assertEqual(len({id(c) for c in picked}), len(picked))

    def test_token_scores_ignore_stopwords(self):
        sc = rp.token_scores("the cat sat", "cat sat dog")
        self.assertEqual(sc["recall"], 1.0)
        self.assertAlmostEqual(sc["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(sc["f1"], 0.8, places=3)

    def test_summarize_results_labels_and_splits(self):
        clips = [
            {"id": "a", "split": "dev", "label": "non_speech", "reference": ""},
            {"id": "b", "split": "dev", "label": "speech", "reference": "hello world"},
            {"id": "c", "split": "holdout", "label": "speech", "reference": "hello world"},
            {"id": "d", "split": "holdout", "label": "disputed", "reference": ""},
        ]
        manifest = {"clips": clips}
        results = [
            {"clip_id": "a", "text": "", "ref_f1": None, "ref_recall": None, "elapsed_s": 0.2},
            {"clip_id": "b", "text": "hello world", "ref_f1": 1.0, "ref_recall": 1.0, "elapsed_s": 0.2},
            {"clip_id": "c", "text": "", "ref_f1": 0.0, "ref_recall": 0.0, "elapsed_s": 0.2},
            {"clip_id": "d", "text": "whatever", "ref_f1": None, "ref_recall": None, "elapsed_s": 0.2},
        ]
        s = rp.summarize_results(manifest, results)
        self.assertEqual(s["non_speech_total"], 1)
        self.assertEqual(s["non_speech_false_dub"], 0)
        self.assertEqual(s["speech_total"], 2)
        self.assertEqual(s["speech_empty"], 1)
        self.assertEqual(s["dev"]["non_speech_false_dub"], 0)
        self.assertEqual(s["dev"]["speech_empty"], 0)
        self.assertEqual(s["holdout"]["speech_empty"], 1)
        self.assertEqual(s["holdout"]["disputed"], 1)

    def test_extract_absolute_ranges_across_wav_segments(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            a = np.arange(16000, dtype=np.float32) / 40000.0
            b = (np.arange(8000, dtype=np.float32) + 100.0) / 40000.0
            rp.write_wav16(sd / "s0.wav", a)
            rp.write_wav16(sd / "s1.wav", b)
            (sd / "session.json").write_text(json.dumps(
                {"started_epoch": 1.0, "sample_rate": 16000, "state": "finished"}), encoding="utf-8")
            (sd / "segments.jsonl").write_text("\n".join([
                json.dumps({"file": "s0.wav", "start_epoch": 1.0, "frames": 16000, "sr": 16000}),
                json.dumps({"file": "s1.wav", "start_epoch": 2.0, "frames": 8000, "sr": 16000}),
            ]) + "\n", encoding="utf-8")
            out = rp.read_absolute_ranges(sd, [(15000, 18000)])
            self.assertEqual(len(out), 3000)
            self.assertAlmostEqual(float(out[0]), float(a[15000]), places=3)
            self.assertAlmostEqual(float(out[-1]), float(b[1999]), places=3)

    def test_assign_label_vad_and_consensus_rules(self):
        models = ["large-v3", "medium", "small"]
        lab, ref, why, ev = rp.assign_label(0.0, 9.0, {m: "garbage words" for m in models}, models)
        self.assertEqual(lab, "non_speech")
        self.assertEqual(ref, "")
        # small diverges, but large-v3 + medium agree => speech
        out = {"large-v3": "cat sat on the mat", "medium": "cat sat on the mat today",
               "small": "totally unrelated banana"}
        lab, ref, why, ev = rp.assign_label(8.0, 9.0, out, models)
        self.assertEqual(lab, "speech")
        self.assertEqual(ref, out["large-v3"])
        # only reference nonempty => disputed
        out2 = {"large-v3": "cat sat on the mat", "medium": "", "small": ""}
        lab2, ref2, why2, _ = rp.assign_label(8.0, 9.0, out2, models)
        self.assertEqual(lab2, "disputed")
        self.assertEqual(ref2, "")

    def test_wav16_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.wav"
            x = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
            rp.write_wav16(p, x)
            y = rp.read_wav16(p)
            self.assertEqual(len(y), len(x))
            self.assertLess(float(np.max(np.abs(x - y))), 1e-3)


    def test_run_sequence_transcribe_language_and_shared_guards(self):
        from types import SimpleNamespace
        chunks = [
            {"start_s": 0.0, "end_s": 9.0, "max_cut": True, "ranges": [(0, 144000)]},
            {"start_s": 9.0, "end_s": 18.0, "max_cut": False, "ranges": [(144000, 288000)]},
            {"start_s": 18.0, "end_s": 27.0, "max_cut": False, "ranges": [(288000, 432000)]},
        ]
        texts = ["مرحبا بالعالم هذا اختبار", "بالعالم هذا اختبار خبر جديد", "موسيقى " * 4]
        calls = []

        class FakeWM:
            def transcribe(self, audio, **kw):
                calls.append({"task": kw.get("task"), "language": kw.get("language")})
                txt = texts[len(calls) - 1]
                seg = SimpleNamespace(text=txt, no_speech_prob=0.1, avg_logprob=-0.2)
                info = SimpleNamespace(language="ar", language_probability=0.99)
                return iter([seg]), info

        import transcribe_policy as tp
        orig_load, orig_collect, orig_merge, orig_read = (
            rp._load_model, rp.collect_raw_chunks, rp.merge_raw_chunks, rp.read_absolute_ranges)
        orig_vad = tp.vad_speech_seconds
        rp._load_model = lambda *a, **k: FakeWM()
        rp.collect_raw_chunks = lambda sd, max_seconds=None: ({}, [], {"total_s": 27.0})
        rp.merge_raw_chunks = lambda raw: chunks
        rp.read_absolute_ranges = lambda sd, ranges: np.zeros(144000, dtype=np.float32)
        tp.vad_speech_seconds = lambda a: len(a) / 16000.0  # isolate text guards from Silero on silence
        try:
            payload = rp.run_sequence(Path("."), policy_id="B7", model="large-v3", device="cpu",
                                      task="transcribe", language=None)
        finally:
            rp._load_model, rp.collect_raw_chunks, rp.merge_raw_chunks, rp.read_absolute_ranges = (
                orig_load, orig_collect, orig_merge, orig_read)
            tp.vad_speech_seconds = orig_vad

        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c["task"] == "transcribe" and c["language"] is None for c in calls))
        s = payload["summary"]
        self.assertEqual(s["task"], "transcribe")
        self.assertIsNone(s["language"])
        rows = payload["chunks"]
        self.assertEqual([r["status"] for r in rows], ["emitted", "emitted", "emitted"])
        self.assertEqual(rows[1]["removed_overlap"], "بالعالم هذا اختبار")
        self.assertEqual(rows[1]["text"], "خبر جديد")
        self.assertEqual(rows[2]["text"], "موسيقى")
        self.assertEqual(rows[2]["collapsed"], 3)

    def test_mt_prompt_body_matches_production(self):
        body = rp.mt_request_body("abc", "English", 0.7)
        self.assertEqual(
            body["messages"][0]["content"],
            "Translate the following text into English. Note that you should only output the translated "
            "result without any additional explanation:\n\nabc")
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["top_p"], 0.6)
        self.assertEqual(body["top_k"], 20)
        self.assertEqual(body["max_tokens"], 64)
        self.assertFalse(body["stream"])

    def test_run_sequence_mt_map_and_http_parity(self):
        import tempfile
        from types import SimpleNamespace
        import transcribe_policy as tp
        chunks = [
            {"start_s": 0.0, "end_s": 9.0, "max_cut": True, "ranges": [(0, 144000)]},
            {"start_s": 9.0, "end_s": 18.0, "max_cut": False, "ranges": [(144000, 288000)]},
            {"start_s": 18.0, "end_s": 27.0, "max_cut": False, "ranges": [(288000, 432000)]},
        ]

        def run_with(sources, **kw):
            seq = list(sources)

            class FakeWM:
                def transcribe(self, audio, **opts):
                    txt = seq.pop(0)
                    seg = SimpleNamespace(text=txt, no_speech_prob=0.1, avg_logprob=-0.2)
                    return iter([seg]), SimpleNamespace(language="ar", language_probability=0.99)

            orig_load, orig_collect, orig_merge, orig_read = (
                rp._load_model, rp.collect_raw_chunks, rp.merge_raw_chunks, rp.read_absolute_ranges)
            orig_vad = tp.vad_speech_seconds
            rp._load_model = lambda *a, **k: FakeWM()
            rp.collect_raw_chunks = lambda sd, max_seconds=None: ({}, [], {"total_s": 27.0})
            rp.merge_raw_chunks = lambda raw: chunks
            rp.read_absolute_ranges = lambda sd, ranges: np.zeros(144000, dtype=np.float32)
            tp.vad_speech_seconds = lambda a: len(a) / 16000.0
            try:
                return rp.run_sequence(Path("."), policy_id="B7", model="large-v3", device="cpu",
                                       task="transcribe", language="ar", overlap_s=0.0, **kw)
            finally:
                rp._load_model, rp.collect_raw_chunks, rp.merge_raw_chunks, rp.read_absolute_ranges = (
                    orig_load, orig_collect, orig_merge, orig_read)
                tp.vad_speech_seconds = orig_vad

        s1, s2 = "النص الأول الطويل هنا", "النص الثاني الطويل هنا"
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "mt.json"
            mp.write_text(json.dumps({s1: "First text."}), encoding="utf-8")
            p = run_with([s1, s2, s2], mt_mode="map", mt_map_path=mp)
            rows = p["chunks"]
            self.assertEqual([r["status"] for r in rows], ["emitted", "mt_empty", "mt_empty"])
            self.assertEqual(rows[0]["mt_text"], "First text.")
            self.assertEqual(p["summary"]["emitted"], 1)
            self.assertEqual(p["summary"]["counts"]["mt_missing"], 2)
            self.assertEqual(p["summary"]["counts"].get("duplicate_skipped", 0), 0)

        import requests as real_requests
        calls = []
        guard_calls = []

        class FakeResp:
            def __init__(self, code, text=""):
                self.status_code = code
                self.text = text

            def json(self):
                return {"choices": [{"message": {"content": "Translated OK"}}]}

        class FakeSession:
            def post(self, url, json=None, timeout=None, headers=None):
                calls.append({"url": url, "json": json, "timeout": timeout, "headers": headers})
                return FakeResp(500, "boom") if len(calls) == 1 else FakeResp(200)

        orig_session = real_requests.Session
        orig_guard = rp.enforce_benchmark_allowed
        real_requests.Session = FakeSession
        rp.enforce_benchmark_allowed = lambda **kw: guard_calls.append(kw) or {}
        try:
            p2 = run_with([s1, s1, s1], mt_mode="http", mt_url="http://127.0.0.1:19999", mt_temperature=0.7)
        finally:
            real_requests.Session = orig_session
            rp.enforce_benchmark_allowed = orig_guard
        rows2 = p2["chunks"]
        self.assertEqual([r["status"] for r in rows2], ["mt_error", "emitted", "duplicate"])
        self.assertEqual(rows2[1]["mt_text"], "Translated OK")
        self.assertTrue(any(g.get("needs_gpu") is True for g in guard_calls))
        self.assertEqual(calls[0]["timeout"], 20.0)
        self.assertEqual(calls[0]["json"]["temperature"], 0.7)
        self.assertEqual(len(calls), 2)

if __name__ == "__main__":
    unittest.main()
