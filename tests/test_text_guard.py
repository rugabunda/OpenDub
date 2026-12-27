import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from text_guard import collapse_repeats, strip_overlap_prefix  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
