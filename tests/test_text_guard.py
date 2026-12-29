import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from text_guard import (  # noqa: E402
    accepted_transcript, collapse_repeats, duplicate_source, is_near_duplicate, retry_transcript_ok,
    source_label_kind, strip_overlap_prefix, whisper_confidence_limits,
)


class TextGuardTests(unittest.TestCase):
    def test_sentence_loop_collapses(self):
        self.assertEqual(collapse_repeats("The cat sat. The cat sat. The cat sat."),
                         ("The cat sat.", 2))
        self.assertEqual(collapse_repeats("A. B. A. B."), ("A. B.", 1))

    def test_phrase_loop_without_punctuation_collapses(self):
        text = "we are going to the store we are going to the store"
        self.assertEqual(collapse_repeats(text), ("we are going to the store", 1))

    def test_trailing_partial_phrase_repeat_dropped(self):
        text = "hello there my friend hello there my friend hello there"
        self.assertEqual(collapse_repeats(text), ("hello there my friend", 2))

    def test_short_emphasis_preserved(self):
        self.assertEqual(collapse_repeats("no no"), ("no no", 0))
        self.assertEqual(collapse_repeats("no no no"), ("no no no", 0))

    def test_trailing_single_word_loop_collapses(self):
        text = ("between Moscow and the Atlassian League Moscow rushed to the announcement about "
                "strengthening its defense presence in the region with western reports about the "
                "arrival of the new new new new new")
        cleaned, removed = collapse_repeats(text)
        self.assertTrue(cleaned.endswith("arrival of the new"), cleaned)
        self.assertNotIn("new new", cleaned)
        self.assertEqual(removed, 4)
        self.assertEqual(collapse_repeats("Wait wait wait wait."), ("Wait.", 3))
        self.assertEqual(collapse_repeats("no no no no no"), ("no", 4))

    def test_refined_short_block_loops(self):
        text = ("Between oil and natural gas, an economic identity is drawn "
                "And between cars and cars and cars and cars")
        self.assertEqual(collapse_repeats(text, refined=True),
                         ("Between oil and natural gas, an economic identity is drawn "
                          "And between cars and cars", 2))
        text2 = "direct contact with the Iranians to meet to meet to meet to meet to meet to meet"
        self.assertEqual(collapse_repeats(text2, refined=True),
                         ("direct contact with the Iranians to meet", 5))
        # Short block only 3 reps (no trailing partial) stays natural emphasis.
        self.assertEqual(collapse_repeats("Come on, come on, come on. God bless you.", refined=True),
                         ("Come on, come on, come on. God bless you.", 0))
        self.assertEqual(collapse_repeats("Go away, go away, go away!"),
                         ("Go away!", 2))

    def test_refined_preserves_natural_poem_and_discards_degenerate(self):
        poem = ("The youth will not tire of wanting to be independent. "
                "We don't want to, we don't want to, all of us, love and humanization.")
        self.assertEqual(collapse_repeats(poem, refined=True), (poem, 0))
        long_twice = ("This is happening through unknown sources, so we can't trust anyone, "
                      "we can't trust anyone, we were in the past.")
        self.assertEqual(collapse_repeats(long_twice, refined=True), (long_twice, 0))
        # Three repeats of a longer phrase still collapse.
        long_three = ("Iran has not been able to do anything about the situation in Syria. " * 3)
        cleaned, n = collapse_repeats(long_three, refined=True)
        self.assertEqual(cleaned, "Iran has not been able to do anything about the situation in Syria.")
        self.assertEqual(n, 2)
        # Degenerate 110-repeat fragment is discarded, not emitted as "a long,".
        cleaned, n = collapse_repeats("a " + "long, "*110, refined=True)
        self.assertEqual(cleaned, "")
        self.assertGreaterEqual(n, 8)
        # The chant line is preserved.
        chant = "Al-Jalal, Al-Jamal, Al-Salaam, Al-Baha'a, Al-Ruba"
        self.assertEqual(collapse_repeats(chant, refined=True), (chant, 0))

    def test_duplicate_source_memory_window(self):
        recent = ["someunrelatedrecenttext"]
        orphan = "thankyouforwatching"
        memory = [(orphan, 1000.0)]
        self.assertIsNone(duplicate_source(orphan, recent, memory=memory, now=1000.0, memory_age_s=0.0))
        self.assertEqual(duplicate_source("thankyouforwatching", recent, memory=memory,
                                          now=1600.0, memory_age_s=900.0), "memory")
        self.assertEqual(duplicate_source("thankyouforwatching", recent, memory=memory,
                                          now=1900.0, memory_age_s=900.0), "memory")
        self.assertIsNone(duplicate_source("thankyouforwatching", recent, memory=memory,
                                           now=1910.0, memory_age_s=900.0))
        self.assertEqual(duplicate_source("thankyouforwatching", [orphan],
                                          memory=memory, now=5000.0, memory_age_s=900.0), "recent")

    def test_overlap_prefix_words(self):
        rest, removed = strip_overlap_prefix("the cat sat on the mat", "on the mat silently")
        self.assertEqual((rest, removed), ("silently", "on the mat"))

    def test_overlap_prefix_cjk(self):
        rest, removed = strip_overlap_prefix("今天天气很好", "天气很好我们出去")
        self.assertEqual((rest, removed), ("我们出去", "天气很好"))

    def test_empty_inputs(self):
        self.assertEqual(strip_overlap_prefix("", "hello"), ("hello", ""))
        self.assertEqual(collapse_repeats(""), ("", 0))

    def test_retry_duration_guard(self):
        ok, why = retry_transcript_ok("Yes", 9.3)
        self.assertFalse(ok)
        self.assertEqual(why, "too_short")
        ok, why = retry_transcript_ok("or hiding that he used force, even if it was not clear, he had transferred the messages", 9.3)
        self.assertTrue(ok, why)
        self.assertFalse(retry_transcript_ok("", 9.3)[0])

    def test_confidence_filter_drops_non_speech_segments(self):
        hallucination = SimpleNamespace(text="Thank you for watching", no_speech_prob=0.9, avg_logprob=-0.97)
        self.assertEqual(accepted_transcript([hallucination]), ("", 1))
        very_low = SimpleNamespace(text="Thank you very much.", no_speech_prob=0.78, avg_logprob=-1.10)
        self.assertEqual(accepted_transcript([very_low]), ("", 1))
        genuine = SimpleNamespace(text="Saudi Arabia under pressure", no_speech_prob=0.56, avg_logprob=-0.90)
        self.assertEqual(accepted_transcript([genuine]), ("Saudi Arabia under pressure", 0))
        borderline_real = SimpleNamespace(text="quiet but real speech", no_speech_prob=0.62, avg_logprob=-1.0)
        self.assertEqual(accepted_transcript([borderline_real]), ("quiet but real speech", 0))
        quiet_real = SimpleNamespace(text="and you will be a stupid Israel", no_speech_prob=0.72, avg_logprob=-0.936)
        self.assertEqual(accepted_transcript([quiet_real]), ("and you will be a stupid Israel", 0))
        mixed = [genuine, hallucination]
        self.assertEqual(accepted_transcript(mixed), ("Saudi Arabia under pressure", 1))
        self.assertEqual(accepted_transcript([SimpleNamespace(text="no metrics")]),
                         ("no metrics", 0))

    def test_per_model_confidence_limits(self):
        from text_guard import WHISPER_CONFIDENCE_PROFILES
        self.assertEqual(set(WHISPER_CONFIDENCE_PROFILES), {"small", "medium", "large-v3"})
        self.assertEqual(whisper_confidence_limits("small")["logprob_floor"], -1.65)
        self.assertEqual(whisper_confidence_limits("large-v3")["logprob_floor"], -1.35)
        self.assertEqual(whisper_confidence_limits("medium")["logprob_floor"], -1.40)
        self.assertEqual(whisper_confidence_limits("unknown-model"), whisper_confidence_limits("medium"))
        self.assertEqual(whisper_confidence_limits("small"),
                         {"no_speech_cut": 0.90, "logprob_cut": -0.9, "logprob_floor": -1.65})
        small_genuine = SimpleNamespace(text="small quiet genuine speech", no_speech_prob=0.42, avg_logprob=-1.246)
        self.assertEqual(accepted_transcript([small_genuine]), ("", 1))
        limits = whisper_confidence_limits("small")
        self.assertEqual(accepted_transcript([small_genuine], **limits), ("small quiet genuine speech", 0))
        small_halluc = SimpleNamespace(text="example situation", no_speech_prob=0.506, avg_logprob=-1.658)
        self.assertEqual(accepted_transcript([small_halluc], **limits), ("", 1))
        medium_halluc = SimpleNamespace(text="thank you for your attention", no_speech_prob=0.95, avg_logprob=-1.45)
        self.assertEqual(accepted_transcript([medium_halluc], **whisper_confidence_limits("medium")), ("", 1))
        large_halluc = SimpleNamespace(text="happy to be part of this event", no_speech_prob=0.95, avg_logprob=-1.40)
        self.assertEqual(accepted_transcript([large_halluc], **whisper_confidence_limits("large-v3")), ("", 1))
        # B4 gives quiet genuine speech extra headroom around the previous B3 boundary.
        quiet = SimpleNamespace(text="The construction of these buildings", no_speech_prob=0.81, avg_logprob=-1.20)
        self.assertEqual(accepted_transcript([quiet], **whisper_confidence_limits("medium")),
                         ("The construction of these buildings", 0))

    def test_near_duplicate_outro_variants(self):
        a = "".join(ch for ch in "Thank you for watching this video. Don't forget to subscribe to my channel and share this video with your friends.".lower() if ch.isalnum())
        b = "".join(ch for ch in "Thank you for watching this video, don't forget to subscribe to my channel and share this video with your friends.".lower() if ch.isalnum())
        self.assertTrue(is_near_duplicate(a, b))
        self.assertTrue(is_near_duplicate("thankyouforwatching", "thankyouforwatchingthevideopleasesubscribe"))
        self.assertTrue(is_near_duplicate("thankyouforwatching", "thankyouforwatching"))
        self.assertFalse(is_near_duplicate("thankyouforwatching", "israeliforcesdestroyedtwoholestoday"))
        self.assertFalse(is_near_duplicate("yes", "no"))

    def test_modest_extension_substring_guard(self):
        prev = "".join(ch for ch in "I don't know what to do.".lower() if ch.isalnum())
        longer = "".join(ch for ch in "I don't know what to do with my hair.".lower() if ch.isalnum())
        # Legacy B4 behavior suppresses the genuine continuation via substring.
        self.assertTrue(is_near_duplicate(longer, prev))
        # B5: modest extension (coverage 17/27=0.63) falls back to fuzzy ratio .773 < .80.
        self.assertFalse(is_near_duplicate(longer, prev, substring_coverage_cut=0.5))
        # Short expr extended by one harmless word (coverage .70, ratio .826 >= .80) still duplicate.
        prev2 = "".join(ch for ch in "Thank you for watching.".lower() if ch.isalnum())
        longer2 = "".join(ch for ch in "Thank you for watching the video.".lower() if ch.isalnum())
        self.assertTrue(is_near_duplicate(longer2, prev2, substring_coverage_cut=0.5))
        # Longer hallucination extension keeps low coverage (.42) and is still duplicate.
        self.assertTrue(is_near_duplicate("thankyouforwatchingthevideopleasesubscribe",
                                          "thankyouforwatching", substring_coverage_cut=0.5))
        # New-shorter-contained-in-prev still duplicate.
        short3 = "".join(ch for ch in "Thank you for watching!".lower() if ch.isalnum())
        prev3 = "".join(ch for ch in "Thank you for watching and see you next time".lower() if ch.isalnum())
        self.assertTrue(is_near_duplicate(short3, prev3, substring_coverage_cut=0.5))


    def test_text_guard_state_arabic_collapse_and_b7_memory(self):
        from text_guard import TextGuardState
        from transcribe_policy import get_whisper_policy
        pol = get_whisper_policy("B7")
        st = TextGuardState(pol, overlap_samples=16000, collapse_enabled=True)
        audio = [0.0] * 48000

        # Two repeats of one word are intentional emphasis (kept, like 'no no'); >=4 collapse.
        d0 = st.evaluate("موسيقى موسيقى", combined_audio=audio, seg_is_max_cut=False, now=50.0)
        self.assertEqual(d0.text, "موسيقى موسيقى")
        st2x = TextGuardState(pol, overlap_samples=16000, collapse_enabled=True)
        d1 = st2x.evaluate("موسيقى " * 4, combined_audio=audio, seg_is_max_cut=True, now=100.0)
        self.assertEqual(d1.status, "accepted")
        self.assertEqual(d1.text, "موسيقى")  # live collapse runs before MT on Arabic source
        self.assertEqual(d1.n_rep, 3)
        self.assertTrue(st2x.overlap_state.active)
        st2x.note_emitted(d1.norm)

        # Overlap prefix strip on Arabic words from the committed tail.
        tail, prev = st2x.take_overlap()
        self.assertIsNotNone(tail)
        self.assertEqual(prev, "موسيقى")
        st.recent.clear()  # isolate overlap behavior from duplicate guard in this assertion
        st2 = TextGuardState(pol, overlap_samples=16000)
        st2.overlap_state.commit([0.0] * 48000, "مرحبا بالعالم هذا")
        st2.take_overlap()
        d2 = st2.evaluate("مرحبا بالعالم هذا خبر جديد", combined_audio=audio,
                          seg_is_max_cut=False, now=110.0)
        self.assertEqual(d2.status, "accepted")
        self.assertEqual(d2.text, "خبر جديد")
        self.assertEqual(d2.removed_overlap, "مرحبا بالعالم هذا")

        # B7 memory survives clear_gap (matching live worker) and expires on injected clock.
        st3 = TextGuardState(pol, overlap_samples=0)
        s = "اشتركوا في القناة الآن"
        a = st3.evaluate(s, combined_audio=audio, seg_is_max_cut=False, now=1000.0)
        st3.note_emitted(a.norm)
        b = st3.evaluate(s, combined_audio=audio, seg_is_max_cut=False, now=1005.0)
        self.assertEqual((b.status, b.dup_source), ("duplicate", "recent"))
        st3.clear_gap()
        c = st3.evaluate(s, combined_audio=audio, seg_is_max_cut=False, now=1500.0)
        self.assertEqual((c.status, c.dup_source), ("duplicate", "memory"))
        d = st3.evaluate(s, combined_audio=audio, seg_is_max_cut=False, now=2000.0)
        self.assertEqual(d.status, "accepted")

    def test_text_guard_state_loop_discard_and_collapse_toggle(self):
        from text_guard import TextGuardState
        from transcribe_policy import get_whisper_policy
        pol = get_whisper_policy("B7")
        st = TextGuardState(pol, collapse_enabled=True)
        d = st.evaluate("a " + "long, " * 110, combined_audio=[0.0] * 48000,
                        seg_is_max_cut=False, now=1.0, dur_s=3.0)
        self.assertEqual(d.status, "loop_discarded")
        self.assertEqual(d.text, "")
        self.assertTrue(any("discarded" in line for line in d.logs))
        st.collapse_enabled = False
        d2 = st.evaluate("مرحبا مرحبا", combined_audio=[0.0] * 48000,
                         seg_is_max_cut=False, now=2.0, dur_s=2.0)
        self.assertEqual(d2.text, "مرحبا مرحبا")
        self.assertEqual(d2.n_rep, 0)

    def test_source_label_kind_full_string_only(self):
        self.assertEqual(source_label_kind("موسيقى"), "music")
        self.assertEqual(source_label_kind("موسيقى!"), "music")
        self.assertEqual(source_label_kind("موسيقى موسيقى"), "music")
        self.assertEqual(source_label_kind("ترجمة نانسي قنقر"), "credit")
        self.assertEqual(source_label_kind("اشتركوا في القناة"), "cta")
        for sentence in (
            "الموسيقى هادئة", "أحب الموسيقى", "هذه موسيقى جميلة",
            "ترجمة نانسي قنقر ممتازة", "اشتركوا في القناة الآن",
            "الموسيقى موسيقى", "the music stopped", "Music",
        ):
            self.assertEqual(source_label_kind(sentence), "", sentence)

    def test_source_label_guard_b8_skips_only_exact_labels(self):
        from text_guard import TextGuardState
        from transcribe_policy import get_whisper_policy
        b8 = get_whisper_policy("B8")
        b7 = get_whisper_policy("B7")
        self.assertTrue(b8.source_label_guard)
        self.assertFalse(b7.source_label_guard)
        audio = [0.0] * 48000
        st = TextGuardState(b8, overlap_samples=0, collapse_enabled=True)
        for i, (text, kind) in enumerate((
            ("موسيقى", "music"),
            ("موسيقى! موسيقى", "music"),
            ("ترجمة نانسي قنقر", "credit"),
            ("اشتركوا في القناة", "cta"),
        )):
            d = st.evaluate(text, combined_audio=audio, seg_is_max_cut=True,
                            now=float(i), dur_s=9.0)
            self.assertEqual((d.status, d.label_kind), ("non_speech_label", kind), text)
            self.assertEqual(d.dup_source, "")
            self.assertTrue(any("non-speech source label skipped" in line for line in d.logs))
        self.assertEqual(st.recent, [])
        # Ordinary sentences mentioning these words are accepted and emitted.
        d = st.evaluate("الموسيقى هادئة والجميع يستمع", combined_audio=audio,
                        seg_is_max_cut=False, now=10.0, dur_s=9.0)
        self.assertEqual(d.status, "accepted")
        self.assertEqual(d.text, "الموسيقى هادئة والجميع يستمع")
        # Frozen B7 leaves labels accepted (guard is opt-in via new policy).
        st7 = TextGuardState(b7, overlap_samples=0, collapse_enabled=True)
        d7 = st7.evaluate("موسيقى", combined_audio=audio, seg_is_max_cut=False,
                          now=1.0, dur_s=9.0)
        self.assertEqual(d7.status, "accepted")
        # Overlap prefix is stripped before the full-string label check.
        st_ov = TextGuardState(b8, overlap_samples=0, collapse_enabled=True)
        d_ov = st_ov.evaluate("الموسيقى موسيقى", combined_audio=audio,
                              seg_is_max_cut=False, now=2.0, dur_s=9.0,
                              overlap_prev_text="أحب الموسيقى", overlap_len=0.3)
        self.assertEqual((d_ov.status, d_ov.label_kind), ("non_speech_label", "music"))
        self.assertEqual(d_ov.removed_overlap, "الموسيقى")

if __name__ == "__main__":
    unittest.main()
