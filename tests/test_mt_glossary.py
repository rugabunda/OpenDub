import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mt_glossary import (  # noqa: E402
    glossary_prompt_prefix, load_glossary, matching_glossary, normalize_term, parse_glossary,
)


class MtGlossaryTests(unittest.TestCase):
    def test_parse_formats_and_comments(self):
        text = "# terms\n\nمسيرات = drones\nالعناوين => headlines\nموار -> Mawar\nسوريا → Syria\nbad line\nempty = \n"
        self.assertEqual(parse_glossary(text), [
            ("مسيرات", "drones"), ("العناوين", "headlines"),
            ("موار", "Mawar"), ("سوريا", "Syria"),
        ])
        self.assertEqual(parse_glossary(""), [])
        self.assertEqual(parse_glossary("مسيرات = drones\nمسيرات=drones"), [("مسيرات", "drones")])

    def test_normalization_and_prefix_matching(self):
        src = "تصاعد التوتر بعد تعرض سفينة روسية لهجوم بمسيرات في خليج فنلندا"
        entries = [("مسيرات", "drones"), ("العنوين", "headlines")]
        self.assertEqual(matching_glossary(src, entries), [("مسيرات", "drones")])
        self.assertEqual(normalize_term("  العَنْوَين   "), normalize_term("العنوين"))
        pref = glossary_prompt_prefix(src, entries)
        self.assertEqual(pref, "Terminology preferences (use these translations when applicable): مسيرات → drones\n\n")
        self.assertEqual(glossary_prompt_prefix("نص غير ذي صلة", entries), "")

    def test_caps_and_file_loading(self):
        entries = [(f"term{i}", f"word{i}") for i in range(20)]
        hits = matching_glossary(" ".join(k for k, _ in entries), entries, max_entries=5)
        self.assertEqual(len(hits), 5)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "g.txt"
            p.write_text("مسيرات = drones\n", encoding="utf-8")
            self.assertEqual(load_glossary(p), [("مسيرات", "drones")])
            self.assertEqual(load_glossary(Path(td) / "missing.txt"), [])


if __name__ == "__main__":
    unittest.main()
