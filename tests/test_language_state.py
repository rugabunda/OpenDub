import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from language_state import LanguageState  # noqa: E402


class _FakeWM:
    def __init__(self, dets):
        self.dets = list(dets)
        self.calls = 0

    def detect_language(self, audio=None):
        self.calls += 1
        return self.dets.pop(0)


class LanguageStateTests(unittest.TestCase):
    def test_unlocked_auto_matches_live_hysteresis_sequence(self):
        st = LanguageState("auto")
        wm = _FakeWM([("ar", 0.93, 0.0), ("fr", 0.96, 0.0), ("de", 0.91, 0.0), ("de", 0.91, 0.0)])
        logs = []
        used = []
        for _ in range(4):
            u, lock_now = st.prepare_chunk(wm, [0.0] * 48000, 3.0, lang_lock_cfg=False, log=logs.append)
            used.append(u)
            self.assertFalse(lock_now)
        self.assertEqual(used, ["ar", "fr", "fr", "de"])
        self.assertTrue(any("source language switched: ar → fr" in l for l in logs))
        self.assertTrue(any("source language switched: fr → de" in l for l in logs))

    def test_short_chunks_do_not_switch_on_strong_prob_alone(self):
        st = LanguageState("auto")
        wm = _FakeWM([("ar", 0.93, 0.0), ("fr", 0.99, 0.0)])
        st.prepare_chunk(wm, None, 3.0, lang_lock_cfg=False)
        u, _ = st.prepare_chunk(wm, None, 1.4, lang_lock_cfg=False)  # <2.0 s -> neither strong nor pair
        self.assertEqual(u, "ar")
        self.assertIsNone(st.switch_candidate)

    def test_locked_auto_uses_first_info_and_never_calls_detect_language(self):
        st = LanguageState("auto")
        wm = _FakeWM([("fr", 0.99, 0.0)])
        u1, lock1 = st.prepare_chunk(wm, None, 3.0, lang_lock_cfg=True)
        self.assertEqual((u1, lock1), (None, True))
        self.assertEqual(wm.calls, 0)
        logs = []
        r = st.on_first_info(SimpleNamespace(language="ar", language_probability=0.95), 3.0, True, logs.append)
        self.assertEqual(r, "ar")
        self.assertTrue(any("locked for this session" in l for l in logs))
        # A later high-confidence French info callback must not switch locked language.
        r2 = st.on_first_info(SimpleNamespace(language="fr", language_probability=0.99), 3.0, True)
        self.assertEqual(r2, "ar")
        u2, _ = st.prepare_chunk(wm, None, 3.0, lang_lock_cfg=True)
        self.assertEqual(u2, "ar")
        self.assertEqual(wm.calls, 0)
        self.assertIsNotNone(st.callback())

    def test_unlocked_candidate_logs_suppressed_by_default_but_switches_log(self):
        st = LanguageState("auto")   # verbose default False = previous behavior
        logs = []
        wm = _FakeWM([("ar", 0.95, 0.0), ("en", 0.86, 0.0), ("en", 0.92, 0.0), ("en", 0.93, 0.0)])
        used = []
        for _ in range(4):
            u, _ = st.prepare_chunk(wm, None, 4.0, lang_lock_cfg=False, log=logs.append)
            used.append(u)
        self.assertEqual(used, ["ar", "ar", "ar", "en"])
        self.assertFalse(any("auto language candidate" in l for l in logs))
        self.assertTrue(any("auto language detected: ar" in l for l in logs))
        self.assertTrue(any("source language switched: ar → en" in l for l in logs))

    def test_unlocked_candidate_reports_before_switching_without_spam(self):
        st = LanguageState("auto", verbose=True)
        logs = []
        wm = _FakeWM([
            ("ar", 0.95, 0.0),   # initial detection
            ("en", 0.86, 0.0),   # low candidate, keeps ar and reports once
            ("en", 0.87, 0.0),   # same candidate tier -> no repeat log
            ("en", 0.92, 0.0),   # pending pair candidate, reports once
            ("en", 0.93, 0.0),   # second agreeing chunk -> switches and logs
        ])
        used = []
        for _ in range(5):
            u, _ = st.prepare_chunk(wm, None, 4.0, lang_lock_cfg=False, log=logs.append)
            used.append(u)
        self.assertEqual(used, ["ar", "ar", "ar", "ar", "en"])
        low = [l for l in logs if "auto language candidate: en" in l and "confidence 0.86" in l]
        self.assertEqual(len(low), 1)
        self.assertEqual(sum(1 for l in logs if "auto language candidate: en" in l), 2)
        self.assertTrue(any("source language switched: ar → en" in l for l in logs))
        self.assertTrue(any("one more agreeing chunk may switch" in l for l in logs))

    def test_bypass_uses_faster_two_chunk_switch_without_changing_normal_mode(self):
        # Normal mode: 0.82/0.83 stays English (below 0.90 pair floor).
        normal = LanguageState("auto")
        wm = _FakeWM([("en", 0.96, 0.0), ("ar", 0.82, 0.0), ("ar", 0.83, 0.0)])
        normal.prepare_chunk(wm, None, 4.0, lang_lock_cfg=False)
        normal.prepare_chunk(wm, None, 4.0, lang_lock_cfg=False)
        u, _ = normal.prepare_chunk(wm, None, 4.0, lang_lock_cfg=False)
        self.assertEqual(u, "en")
        # Bypass active: two agreeing chunks >=0.80 over >=2 s switch.
        st = LanguageState("auto")
        logs = []
        wm2 = _FakeWM([("en", 0.96, 0.0), ("ar", 0.82, 0.0), ("ar", 0.83, 0.0)])
        st.prepare_chunk(wm2, None, 4.0, lang_lock_cfg=False, log=logs.append, bypass=True)
        u1, _ = st.prepare_chunk(wm2, None, 4.0, lang_lock_cfg=False, log=logs.append, bypass=True)
        self.assertEqual(u1, "en")
        u2, _ = st.prepare_chunk(wm2, None, 4.0, lang_lock_cfg=False, log=logs.append, bypass=True)
        self.assertEqual(u2, "ar")
        self.assertTrue(any("source language switched: en" in l for l in logs))

    def test_uncertain_first_info_keeps_auto_and_fixed_language_never_switches(self):
        st = LanguageState("auto")
        logs = []
        st.on_first_info(SimpleNamespace(language="fr", language_probability=0.50), 3.0, True, logs.append)
        self.assertIsNone(st.lang_arg)
        self.assertTrue(any("uncertain" in l for l in logs))
        fixed = LanguageState("ar")
        self.assertEqual(fixed.prepare_chunk(None, None, 5.0)[0], "ar")
        self.assertEqual(fixed.on_first_info(SimpleNamespace(language="fr", language_probability=0.99)), "ar")
        self.assertIsNone(fixed.callback())


if __name__ == "__main__":
    unittest.main()
