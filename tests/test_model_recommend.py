import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_recommend import default_lang_lock, describe_recommendation, recommend_models  # noqa: E402


class ModelRecommendTests(unittest.TestCase):
    def test_constrained_vm_no_nvidia_8gb_ram(self):
        rec = recommend_models(vram_mb=None, ram_mb=8192, compute_cap=None)
        self.assertEqual(rec["whisper"], "small")
        self.assertEqual(rec["tts_quant"], "IQ4_XS")
        self.assertEqual(rec["mt_model"], "Q4_K_M")
        self.assertFalse(rec["include_optional"])
        self.assertIn("Whisper small", describe_recommendation(rec))

    def test_8gb_gpu_uses_low_vram_tts_and_core_only(self):
        rec = recommend_models(vram_mb=8 * 1024, ram_mb=16384, compute_cap="8.6")
        self.assertEqual(rec["whisper"], "small")
        self.assertEqual(rec["tts_quant"], "IQ4_XS")
        self.assertEqual(rec["mt_model"], "Q4_K_M")
        self.assertFalse(rec["include_optional"])

    def test_blackwell_avoids_iq4_xs(self):
        rec = recommend_models(vram_mb=8 * 1024, ram_mb=16384, compute_cap="12.0")
        self.assertEqual(rec["tts_quant"], "Q4_K_M")
        self.assertTrue(rec["blackwell"])

    def test_12gb_gpu_recommends_q8_tts_and_mt(self):
        rec = recommend_models(vram_mb=12288, ram_mb=32768, compute_cap="8.6")
        self.assertEqual(rec["whisper"], "medium")
        self.assertEqual(rec["tts_quant"], "Q8_0")
        self.assertEqual(rec["mt_model"], "Q8_0")
        self.assertTrue(rec["include_optional"])
        self.assertIn("core", describe_recommendation(rec) + " core")  # sanity

    def test_16gb_plus_uses_large_v3(self):
        rec = recommend_models(vram_mb=16384, ram_mb=32768, compute_cap="8.6")
        self.assertEqual(rec["whisper"], "large-v3")
        self.assertEqual(rec["tts_quant"], "Q8_0")
        self.assertEqual(rec["mt_model"], "Q8_0")

    def test_large_mt_models_are_optional_not_auto_selected(self):
        rec = recommend_models(vram_mb=24 * 1024, ram_mb=65536, compute_cap="8.6")
        self.assertEqual(rec["mt_model"], "Q8_0")

    def test_default_lang_lock_off_everywhere(self):
        self.assertFalse(default_lang_lock(12288))
        self.assertFalse(default_lang_lock(8192))
        self.assertFalse(default_lang_lock(None))
        self.assertFalse(default_lang_lock(0))


if __name__ == "__main__":
    unittest.main()
