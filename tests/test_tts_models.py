import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tts_models import (  # noqa: E402
    DEFAULT_TTS_QUANT, TTS_MODELS, iq4_xs_needs_warning, is_blackwell,
    tts_model_meta, tts_quant_key,
)


class TTSModelsTests(unittest.TestCase):
    def test_catalog_entries_and_sizes(self):
        self.assertEqual(DEFAULT_TTS_QUANT, "Q8_0")
        self.assertEqual(set(TTS_MODELS), {"Q8_0", "IQ4_XS", "Q4_K_M"})
        self.assertEqual(TTS_MODELS["IQ4_XS"]["size"], 929019616)
        self.assertEqual(TTS_MODELS["Q4_K_M"]["size"], 1035966176)
        self.assertEqual(TTS_MODELS["Q8_0"]["file"], "Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf")
        self.assertIn("mradermacher/", TTS_MODELS["IQ4_XS"]["repo"])

    def test_quant_normalization(self):
        self.assertEqual(tts_quant_key("iq4-xs"), "IQ4_XS")
        self.assertEqual(tts_quant_key("q4_k_m"), "Q4_K_M")
        self.assertEqual(tts_quant_key("bogus"), "Q8_0")
        self.assertEqual(tts_quant_key(None), "Q8_0")
        self.assertEqual(tts_model_meta("IQ4_XS")["label"], "Qwen3-TTS-1.7B IQ4_XS")

    def test_blackwell_warning(self):
        self.assertTrue(is_blackwell("12.0"))
        self.assertTrue(is_blackwell("sm_120"))
        self.assertFalse(is_blackwell("8.6"))
        self.assertFalse(is_blackwell(None))
        self.assertTrue(iq4_xs_needs_warning("IQ4_XS", 12.0))
        self.assertFalse(iq4_xs_needs_warning("Q4_K_M", 12.0))
        self.assertFalse(iq4_xs_needs_warning("IQ4_XS", 8.6))

    def test_config_normalization_for_tts_quant(self):
        from config_store import normalize_config
        defaults = {"threshold": 0.003, "silence": 2.0, "maxseg": 9.0, "minseg": 0.8,
                    "chunk_overlap": 0.3, "mt_model": "Q8_0", "tts_quant": "Q8_0"}
        self.assertEqual(normalize_config({"tts_quant": "iq4-xs"}, defaults)["tts_quant"], "IQ4_XS")
        self.assertEqual(normalize_config({"tts_quant": "bogus"}, defaults)["tts_quant"], "Q8_0")
        self.assertEqual(normalize_config({}, defaults)["tts_quant"], "Q8_0")


if __name__ == "__main__":
    unittest.main()
