import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ui_i18n  # noqa: E402


class InfoTipsTests(unittest.TestCase):
    def test_all_info_tips_translated_in_every_language(self):
        langs = [code for code, _ in ui_i18n.UI_LANGS if code != "en"]
        missing = []
        for lang in langs:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            for key, (title, body) in ui_i18n.INFO_TIPS.items():
                for field, text in (("title", title), ("body", body)):
                    if not table.get(text):
                        missing.append((lang, key, field))
        self.assertEqual(missing, [])

    def test_record_output_label_translated(self):
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            self.assertTrue(ui_i18n.UI_STRINGS.get(lang, {}).get("Record output"), lang)

    def test_english_mt_label_and_target_hint_translated(self):
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Hy-MT3 for English"), lang)
            self.assertTrue(table.get(ui_i18n.TARGET_HINT_EN), lang)
        self.assertIn("englishmt", ui_i18n.INFO_TIPS)

    def test_clear_button_and_demucs_toggle_strings(self):
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            self.assertTrue(ui_i18n.UI_STRINGS.get(lang, {}).get("Clear"), lang)
        bg_tip = ui_i18n.INFO_TIPS["bg"][1]
        self.assertIn("Use GPU", bg_tip)
        self.assertIn("Setup / Models", bg_tip)
        self.assertIn("onnxruntime-gpu", bg_tip)

    def test_shared_info_tips_and_single_source(self):
        self.assertGreaterEqual(len(ui_i18n.INFO_TIPS), 30)
        for key in ("wmodel", "overlap", "rampup", "warmup", "logfile", "updates", "voice"):
            self.assertIn(key, ui_i18n.INFO_TIPS)
        self.assertIn("1.5× faster on GPU", ui_i18n.INFO_TIPS["wmodel"][1])
        self.assertIn("0.2 s saved per 9 s chunk", ui_i18n.INFO_TIPS["wmodel"][1])
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertNotIn("INFO_TIPS = {", src)
        self.assertIn("INFO_TIPS", src)


if __name__ == "__main__":
    unittest.main()
