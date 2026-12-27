import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from text_guard import (  # noqa: E402
    collapse_repeats, is_boilerplate_hallucination, is_near_duplicate, retry_transcript_ok,
    strip_overlap_prefix,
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

    def test_overlap_prefix_words(self):
        rest, removed = strip_overlap_prefix("the cat sat on the mat", "on the mat silently")
        self.assertEqual((rest, removed), ("silently", "on the mat"))

    def test_overlap_prefix_cjk(self):
        rest, removed = strip_overlap_prefix("今天天气很好", "天气很好我们出去")
        self.assertEqual((rest, removed), ("我们出去", "天气很好"))

    def test_empty_inputs(self):
        self.assertEqual(strip_overlap_prefix("", "hello"), ("hello", ""))
        self.assertEqual(collapse_repeats(""), ("", 0))

    def test_retry_rejects_boilerplate_and_tiny_text(self):
        self.assertTrue(is_boilerplate_hallucination("Thank you for watching the video, please subscribe!"))
        ok, why = retry_transcript_ok("Thank you for watching the video. Don't forget to subscribe to my channel.", 9.3)
        self.assertFalse(ok)
        self.assertEqual(why, "boilerplate_outro")
        ok, why = retry_transcript_ok("Yes", 9.3)
        self.assertFalse(ok)
        self.assertEqual(why, "too_short")
        ok, why = retry_transcript_ok("or hiding that he used force, even if it was not clear, he had transferred the messages", 9.3)
        self.assertTrue(ok, why)

    def test_near_duplicate_outro_variants(self):
        a = "".join(ch for ch in "Thank you for watching this video. Don't forget to subscribe to my channel and share this video with your friends.".lower() if ch.isalnum())
        b = "".join(ch for ch in "Thank you for watching this video, don't forget to subscribe to my channel and share this video with your friends.".lower() if ch.isalnum())
        self.assertTrue(is_near_duplicate(a, b))
        self.assertTrue(is_near_duplicate("thankyouforwatching", "thankyouforwatchingthevideopleasesubscribe"))
        self.assertTrue(is_near_duplicate("thankyouforwatching", "thankyouforwatching"))
        self.assertFalse(is_near_duplicate("thankyouforwatching", "israeliforcesdestroyedtwoholestoday"))
        self.assertFalse(is_near_duplicate("yes", "no"))


if __name__ == "__main__":
    unittest.main()
