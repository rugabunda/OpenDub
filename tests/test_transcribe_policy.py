import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transcribe_policy import (  # noqa: E402
    BASELINE_POLICIES, WhisperPolicy, get_whisper_policy, resolve_confidence_limits,
    transcribe_with_policy,
)


class FakeWhisper:
    def __init__(self, passes):
        self.passes = list(passes)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(dict(kwargs))
        segs, info = self.passes.pop(0)
        return iter(segs), info


def seg(text, ns=0.0, lp=0.0):
    return SimpleNamespace(text=text, no_speech_prob=ns, avg_logprob=lp)


class TranscribePolicyTests(unittest.TestCase):
    def test_active_policy_is_b8(self):
        self.assertEqual(get_whisper_policy().policy_id, "B8")
        self.assertEqual(set(BASELINE_POLICIES), {"B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"})
        with self.assertRaises(KeyError):
            get_whisper_policy("nope")
        self.assertEqual(resolve_confidence_limits("medium", get_whisper_policy("B1"))["logprob_floor"], -1.07)
        self.assertEqual(resolve_confidence_limits("medium", get_whisper_policy("B2"))["logprob_floor"], -1.26)
        self.assertEqual(resolve_confidence_limits("medium", get_whisper_policy("B3"))["logprob_floor"], -1.26)
        self.assertEqual(resolve_confidence_limits("medium", get_whisper_policy("B4"))["logprob_floor"], -1.40)
        self.assertEqual(BASELINE_POLICIES["B1"].confidence_profiles["small"]["logprob_floor"], -1.35)
        self.assertEqual(BASELINE_POLICIES["B2"].confidence_profiles["small"]["logprob_floor"], -1.52)
        self.assertEqual(BASELINE_POLICIES["B3"].min_speech_s, 1.0)
        self.assertEqual(BASELINE_POLICIES["B4"].min_speech_s, 1.0)
        self.assertEqual(BASELINE_POLICIES["B5"].min_speech_s, 1.0)
        self.assertEqual(BASELINE_POLICIES["B2"].min_speech_s, 0.0)
        self.assertEqual(BASELINE_POLICIES["B4"].duplicate_substring_coverage_cut, 0.0)
        self.assertEqual(BASELINE_POLICIES["B5"].duplicate_substring_coverage_cut, 0.5)
        self.assertEqual(resolve_confidence_limits("medium", get_whisper_policy("B5"))["logprob_floor"], -1.40)
        self.assertFalse(BASELINE_POLICIES["B5"].repetition_refinement)
        self.assertTrue(BASELINE_POLICIES["B6"].repetition_refinement)
        self.assertEqual(BASELINE_POLICIES["B6"].duplicate_substring_coverage_cut, 0.5)
        self.assertTrue(BASELINE_POLICIES["B7"].repetition_refinement)
        self.assertEqual(BASELINE_POLICIES["B7"].duplicate_memory_size, 8)
        self.assertEqual(BASELINE_POLICIES["B7"].duplicate_memory_age_s, 900.0)
        self.assertEqual(BASELINE_POLICIES["B6"].duplicate_memory_size, 0)
        self.assertFalse(BASELINE_POLICIES["B7"].source_label_guard)
        self.assertTrue(BASELINE_POLICIES["B8"].source_label_guard)
        self.assertEqual(BASELINE_POLICIES["B8"].duplicate_memory_age_s, 900.0)
        self.assertTrue(BASELINE_POLICIES["B8"].repetition_refinement)

    def test_b3_low_speech_precheck_skips_before_transcribe(self):
        wm = FakeWhisper([])
        res = transcribe_with_policy(wm, [0.0] * 16000, task="translate", language="ar",
                                     model_name="medium", policy=get_whisper_policy("B3"),
                                     speech_s=0.2)
        self.assertTrue(res.skipped_low_speech)
        self.assertEqual(res.text, "")
        self.assertEqual(res.vad_speech_s, 0.2)
        self.assertEqual(wm.calls, [])
        seen = []

        def fake_vad(audio):
            seen.append(audio)
            return 0.1

        res2 = transcribe_with_policy(wm, [0.0] * 16000, task="translate", language="ar",
                                      model_name="medium", policy=get_whisper_policy("B3"),
                                      speech_duration_fn=fake_vad)
        self.assertTrue(res2.skipped_low_speech)
        self.assertEqual(len(seen), 1)
        self.assertEqual(wm.calls, [])

        wm2 = FakeWhisper([([seg("real speech")], None)])
        res3 = transcribe_with_policy(wm2, [0.0] * 16000, task="translate", language="ar",
                                      model_name="medium", policy=get_whisper_policy("B3"),
                                      speech_s=2.0)
        self.assertFalse(res3.skipped_low_speech)
        self.assertEqual(res3.text, "real speech")
        self.assertEqual(len(wm2.calls), 1)

    def test_b0_legacy_calls_and_retry(self):
        wm = FakeWhisper([([], None), ([seg("Hello world")], None)])
        res = transcribe_with_policy(wm, [0.0] * 48000, task="translate", language="ar",
                                     model_name="medium", policy=get_whisper_policy("B0"))
        self.assertEqual(res.text, "Hello world")
        self.assertEqual(res.policy_id, "B0")
        self.assertTrue(res.retry_used)
        self.assertTrue(res.retry_accepted)
        self.assertEqual(wm.calls[0], {"task": "translate", "language": "ar",
                                       "condition_on_previous_text": False})
        self.assertEqual(wm.calls[1], {"task": "translate", "language": "ar",
                                       "condition_on_previous_text": False,
                                       "no_speech_threshold": 1.0, "temperature": 0.0})

    def test_b0_legacy_keeps_low_confidence_and_rejects_one_char_retry(self):
        wm = FakeWhisper([([seg("noisy text", ns=0.99, lp=-2.5)], None)])
        res = transcribe_with_policy(wm, [0.0] * 16000, task="translate", language="ar",
                                     model_name="medium", policy=get_whisper_policy("B0"))
        self.assertEqual(res.text, "noisy text")
        self.assertNotIn("vad_filter", wm.calls[0])
        wm2 = FakeWhisper([([], None), ([seg("B")], None)])
        res2 = transcribe_with_policy(wm2, [0.0] * 16000, task="translate", language="ar",
                                      model_name="medium", policy=get_whisper_policy("B0"))
        self.assertEqual(res2.text, "")
        self.assertFalse(res2.retry_accepted)
        self.assertEqual(res2.retry_rejected_reason, "too_short")

    def test_b1_uses_vad_and_per_model_confidence(self):
        small_seg = seg("quiet small speech", ns=0.42, lp=-1.246)
        wm = FakeWhisper([([small_seg], None)])
        res = transcribe_with_policy(wm, [0.0] * 48000, task="translate", language="ar",
                                     model_name="small", policy=get_whisper_policy("B1"))
        self.assertEqual(res.text, "quiet small speech")
        self.assertFalse(res.retry_used)
        self.assertTrue(wm.calls[0]["vad_filter"])
        self.assertEqual(res.dropped_segments, 0)

        wm2 = FakeWhisper([([small_seg], None), ([small_seg], None)])
        logs = []
        res2 = transcribe_with_policy(wm2, [0.0] * 48000, task="translate", language="ar",
                                      model_name="medium", policy=get_whisper_policy("B1"),
                                      log=logs.append)
        self.assertEqual(res2.text, "")
        self.assertTrue(res2.retry_used)
        self.assertFalse(res2.retry_accepted)
        self.assertEqual(res2.retry_rejected_reason, "empty")
        self.assertEqual(res2.dropped_segments, 1)
        self.assertEqual(res2.retry_dropped_segments, 1)
        self.assertIn("whisper low-confidence segment(s) dropped (1)", logs)
        self.assertIn("whisper retry low-confidence segment(s) dropped (1)", logs)
        self.assertTrue(any("retry rejected (low_confidence) | quiet small speech" in x for x in logs), logs)
        self.assertTrue(wm2.calls[1]["vad_filter"])
        self.assertEqual(wm2.calls[1]["no_speech_threshold"], 1.0)
        self.assertEqual(wm2.calls[1]["temperature"], 0.0)

    def test_b1_retry_recovered_and_duration_guard(self):
        wm = FakeWhisper([([], None), ([seg("recovered words here")], None)])
        logs = []
        res = transcribe_with_policy(wm, [0.0] * 48000, task="translate", language="ar",
                                     model_name="small", policy=get_whisper_policy("B1"),
                                     log=logs.append)
        self.assertEqual(res.text, "recovered words here")
        self.assertTrue(res.retry_accepted)
        self.assertIn("whisper no-speech gate hit on a 3.0s chunk — recovered on retry", logs)

        wm2 = FakeWhisper([([], None), ([seg("No")], None)])
        logs2 = []
        res2 = transcribe_with_policy(wm2, [0.0] * 56000, task="translate", language="ar",
                                      model_name="small", policy=get_whisper_policy("B1"),
                                      log=logs2.append)
        self.assertEqual(res2.text, "")
        self.assertFalse(res2.retry_accepted)
        self.assertEqual(res2.retry_rejected_reason, "too_short")
        self.assertTrue(any("retry rejected (too_short) | No" in x for x in logs2), logs2)

    def test_on_first_info_updates_retry_language(self):
        info = SimpleNamespace(language="fr", language_probability=0.99)
        wm = FakeWhisper([([], info), ([seg("bonjour tout le monde")], None)])
        seen = []

        def on_info(i):
            seen.append(i)
            return "fr"

        res = transcribe_with_policy(wm, [0.0] * 48000, task="translate", language=None,
                                     model_name="small", policy=get_whisper_policy("B1"),
                                     on_first_info=on_info)
        self.assertEqual(seen, [info])
        self.assertEqual(res.retry_language, "fr")
        self.assertEqual(wm.calls[1]["language"], "fr")
        self.assertEqual(res.text, "bonjour tout le monde")

    def test_explicit_confidence_profiles_override_builtins(self):
        custom = WhisperPolicy(
            policy_id="TEST",
            vad_filter=True,
            retry_vad_filter=True,
            confidence_gate=True,
            confidence_profiles={"small": {"no_speech_cut": 0.95, "logprob_cut": -0.8, "logprob_floor": -2.0}},
            retry_mode="duration_scaled",
        )
        limits = resolve_confidence_limits("small-medium", custom)
        self.assertEqual(limits, {"no_speech_cut": 0.95, "logprob_cut": -0.8, "logprob_floor": -2.0})
        b1_limits = resolve_confidence_limits("small", get_whisper_policy("B1"))
        self.assertEqual(b1_limits["logprob_floor"], -1.35)
        self.assertIsNone(resolve_confidence_limits("small", get_whisper_policy("B0")))

    def test_deterministic_policy_sets_first_pass_temperature(self):
        base = get_whisper_policy("B4")
        wm_base = FakeWhisper([([seg("hello world")], None)])
        transcribe_with_policy(wm_base, [0.0] * 48000, task="translate", language="ar",
                               model_name="medium", policy=base, speech_s=2.0)
        self.assertNotIn("temperature", wm_base.calls[0])
        det = replace(base, decode_temperature=0.0)
        wm_det = FakeWhisper([([seg("hello world")], None)])
        transcribe_with_policy(wm_det, [0.0] * 48000, task="translate", language="ar",
                               model_name="medium", policy=det, speech_s=2.0)
        self.assertEqual(wm_det.calls[0]["temperature"], 0.0)
        self.assertEqual(det.policy_id, base.policy_id)


if __name__ == "__main__":
    unittest.main()
