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
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Record off"), lang)
            self.assertTrue(table.get("Record output"), lang)
            self.assertTrue(table.get("What you Hear"), lang)
        self.assertIn("recordmode", ui_i18n.INFO_TIPS)
        title, body = ui_i18n.INFO_TIPS["recordmode"]
        self.assertEqual(title, "Record output")
        self.assertIn("Record off", body)
        self.assertIn("What you Hear", body)
        self.assertIn("WASAPI loopback", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            self.assertTrue(ui_i18n.UI_STRINGS.get(lang, {}).get(body), lang)

    def test_english_mt_label_and_target_hint_translated(self):
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Hy-MT3 for English"), lang)
            self.assertTrue(table.get(ui_i18n.TARGET_HINT_EN), lang)
        self.assertIn("englishmt", ui_i18n.INFO_TIPS)

    def test_same_language_bypass_label_and_tip_translated(self):
        self.assertIn("samebypass", ui_i18n.INFO_TIPS)
        label, body = ui_i18n.INFO_TIPS["samebypass"]
        self.assertEqual(label, "Bypass on target language")
        self.assertIn("Demucs", body)
        self.assertIn("transcript", body.lower())
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Bypass on target language"), lang)
            self.assertTrue(table.get("Off"), lang)
            self.assertTrue(table.get(body), lang)

    def test_pass_through_music_label_and_tip_translated(self):
        self.assertIn("musicpass", ui_i18n.INFO_TIPS)
        label, body = ui_i18n.INFO_TIPS["musicpass"]
        self.assertEqual(label, "Pass through music")
        self.assertIn("Bg", body)
        self.assertIn("adjusting it for a better mix", body)
        self.assertIn("1.5 s exponential fade", body)
        self.assertIn("~2.3 MB", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Pass through music"), lang)
            self.assertTrue(table.get(body), lang)

    def test_after_music_info_tip_translated(self):
        self.assertIn("aftermusic", ui_i18n.INFO_TIPS)
        title, body = ui_i18n.INFO_TIPS["aftermusic"]
        self.assertEqual(title, "Post Silence")
        self.assertIn("Requires Ramp up", body)
        self.assertIn("5 s or more", body)
        self.assertIn("short fresh chunks", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Post Silence"), lang)
            self.assertTrue(table.get(body), lang)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('*INFO_TIPS["aftermusic"]', src)

    def test_bg_harmochrono_info_tip_translated(self):
        self.assertIn("bg_harmochrono", ui_i18n.INFO_TIPS)
        title, body = ui_i18n.INFO_TIPS["bg_harmochrono"]
        self.assertEqual(title, "Keep background music/noise (HarmoChrono removes voices — App mode)")
        self.assertIn("HarmoChrono", title)
        self.assertIn("53 ms", body)
        self.assertIn("CC-BY-NC-SA-4.0", body)
        self.assertIn("Setup / Models", body)
        self.assertIn("Demucs", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get(title), lang)
            self.assertTrue(table.get(body), lang)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('INFO_TIPS["bg_harmochrono"]', src)
        self.assertIn("BG_HARMOCRONO_LABEL", src)
        self.assertNotIn("v_harmochrono_bed", src)

    def test_music_ramp_info_tip_translated(self):
        self.assertIn("musicramp", ui_i18n.INFO_TIPS)
        title, body = ui_i18n.INFO_TIPS["musicramp"]
        self.assertEqual(title, "Ramp up music")
        self.assertIn("overpower", body)
        self.assertIn("Start % is a share of Bg", body)
        self.assertIn("100% of live Bg", body)
        self.assertIn("Hold (s)", body)
        self.assertIn("Ramp (s)", body)
        self.assertIn("default 2 s", body)
        self.assertIn("0.1–8 s", body)
        self.assertIn("Bg", body)
        self.assertIn("softens those edges", body)
        self.assertIn("Disabled when the HarmoChrono backend is selected", body)
        self.assertIn("available only with Demucs", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Ramp up music"), lang)
            self.assertTrue(table.get("Ramp (s):"), lang)
            self.assertTrue(table.get(body), lang)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('*INFO_TIPS["musicramp"]', src)

    def test_raw_bypass_info_tip_translated(self):
        self.assertIn("rawbypass", ui_i18n.INFO_TIPS)
        label, body = ui_i18n.INFO_TIPS["rawbypass"]
        self.assertEqual(label, "Bypass")
        self.assertIn("App mode only", body)
        self.assertIn("Vol %", body)
        self.assertIn("stay loaded", body)
        self.assertIn("dubbing keeps running in the background while muted", body)
        self.assertIn("muted in place", body)
        self.assertIn("queued dub audio is kept", body)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertTrue(table.get("Bypass"), lang)
            self.assertTrue(table.get(body), lang)
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn('*INFO_TIPS["rawbypass"]', src)

    def test_clear_button_and_demucs_toggle_strings(self):
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            self.assertTrue(ui_i18n.UI_STRINGS.get(lang, {}).get("Clear"), lang)
            self.assertTrue(ui_i18n.UI_STRINGS.get(lang, {}).get("Verbose"), lang)
        bg_title, bg_tip = ui_i18n.INFO_TIPS["bg"]
        self.assertIn("Demucs", bg_title)
        self.assertIn("~5 GB", bg_tip)
        self.assertIn("RAM", bg_tip)
        self.assertIn("8.4 GB", bg_tip)
        self.assertIn("removes ALL vocals", bg_tip)
        self.assertIn("sung vocals/lyrics", bg_tip)
        self.assertIn("low-RAM", bg_tip)
        self.assertIn("Use GPU", bg_tip)
        self.assertIn("Setup / Models", bg_tip)
        self.assertIn("onnxruntime-gpu", bg_tip)
        for lang in [code for code, _ in ui_i18n.UI_LANGS if code != "en"]:
            table = ui_i18n.UI_STRINGS.get(lang, {})
            self.assertIn("Demucs", table.get(bg_title, ""), f"{lang} bg label missing Demucs")
            self.assertTrue(table.get(bg_tip), f"{lang} bg RAM/VRAM tip missing")
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertIn("Demucs removes voices", src)
        self.assertIn("Background voice remover:", src)
        self.assertIn("HarmoChrono (default)", src)
        self.assertIn("BG_HARMOCRONO_LABEL", src)

    def test_shared_info_tips_and_single_source(self):
        self.assertGreaterEqual(len(ui_i18n.INFO_TIPS), 30)
        for key in ("wmodel", "overlap", "rampup", "warmup", "logfile", "updates", "voice"):
            self.assertIn(key, ui_i18n.INFO_TIPS)
        self.assertIn("1.5× faster on GPU", ui_i18n.INFO_TIPS["wmodel"][1])
        self.assertIn("0.2 s saved per 9 s chunk", ui_i18n.INFO_TIPS["wmodel"][1])
        src = (ROOT / "opendub.pyw").read_text(encoding="utf-8")
        self.assertNotIn("INFO_TIPS = {", src)
        self.assertIn("INFO_TIPS", src)
        self.assertIn("mt_moe_cache_mib", src)
        self.assertIn("https://github.com/rugabunda/OpenDub/issues", src)


if __name__ == "__main__":
    unittest.main()
