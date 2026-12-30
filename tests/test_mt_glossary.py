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

    def test_clitic_boundaries_and_false_stem_controls(self):
        entries = [("مسيرات", "drones"), ("العنوين", "headlines")]
        for src in ("بمسيرات", "والمسيرات", "بالمسيرات", "وبمسيرات", "للمسيرات",
                    "فالمسيرات", "مسيرات،"):
            self.assertEqual(matching_glossary(src, entries), [("مسيرات", "drones")], src)
        for src in ("خمسيرات", "مسيراته", "المسيراتية", "مسيراتنا", "سرمسيرات"):
            self.assertEqual(matching_glossary(src, entries), [], src)
        # A term that carries its own definite article still matches exactly.
        self.assertEqual(matching_glossary("بالعناوين", entries), [])
        self.assertEqual(matching_glossary("العنوين", entries), [("العنوين", "headlines")])
        self.assertEqual(matching_glossary("بالعنوين", entries), [("العنوين", "headlines")])

    def test_longest_source_first_and_overlap_suppression(self):
        entries = [
            ("مسيرات", "drones"),
            ("مسيرات هجومية", "attack drones"),
            ("هجوم", "attack"),
        ]
        src = "تعرضت سفينة لهجوم بمسيرات هجومية قرب الميناء"
        self.assertEqual(matching_glossary(src, entries), [
            ("مسيرات هجومية", "attack drones"),
            ("هجوم", "attack"),
        ])
        # Non-overlapping shorter terms still match alongside the longer one.
        src2 = "مسيرات هجومية في سماء المنطقة ومسيرات أخرى تشن هجوم واسع"
        self.assertEqual(matching_glossary(src2, entries), [
            ("مسيرات هجومية", "attack drones"),
            ("مسيرات", "drones"),
            ("هجوم", "attack"),
        ])


if __name__ == "__main__":
    unittest.main()
