import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mt_models import (  # noqa: E402
    DEFAULT_MT_MODEL, MT_MODELS, format_size, mt_model_key, mt_model_meta,
)


class MTModelsTests(unittest.TestCase):
    def test_catalog_official_quants(self):
        self.assertEqual(DEFAULT_MT_MODEL, "Q8_0")
        self.assertEqual(set(MT_MODELS), {"Q8_0", "Q4_K_M"})
        self.assertEqual(MT_MODELS["Q8_0"]["file"], "Hy-MT3-1.8B-Q8_0.gguf")
        self.assertEqual(MT_MODELS["Q4_K_M"]["file"], "Hy-MT3-1.8B-Q4_K_M.gguf")
        self.assertEqual(MT_MODELS["Q8_0"]["size"], 1908528448)
        self.assertEqual(MT_MODELS["Q4_K_M"]["size"], 1348432160)
        for meta in MT_MODELS.values():
            self.assertTrue(meta["url"].endswith("/" + meta["file"]))
            self.assertTrue(meta["dl"] and meta["vram"] and meta["note"])

    def test_key_normalization_and_meta(self):
        self.assertEqual(mt_model_key(None), "Q8_0")
        self.assertEqual(mt_model_key("Q4_K_M"), "Q4_K_M")
        self.assertEqual(mt_model_key("q4_k_m"), "Q4_K_M")
        self.assertEqual(mt_model_key("bogus"), "Q8_0")
        meta = mt_model_meta("Q4_K_M")
        self.assertEqual(meta["label"], "Hy-MT3-1.8B Q4_K_M")
        meta["label"] = "changed"
        self.assertEqual(mt_model_meta("Q4_K_M")["label"], "Hy-MT3-1.8B Q4_K_M")

    def test_format_size(self):
        self.assertEqual(format_size(1024 ** 3), "1.00 GiB")
        self.assertEqual(format_size(512 * 1024 ** 2), "512 MiB")


if __name__ == "__main__":
    unittest.main()
