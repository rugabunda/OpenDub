import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mt_models import (  # noqa: E402
    DEFAULT_MT_MODEL, GPU_DEMUCS_PEAK_MIB, MT_MODELS, demucs_gpu_fits_stack, format_size,
    live_stack_peak_mib, moe_cache_mib, moe_full_gpu_fits, moe_full_gpu_required_mib,
    mt_extra_args, mt_model_display_key, mt_model_key, mt_model_meta,
)


class MTModelsTests(unittest.TestCase):
    def test_catalog_official_quants(self):
        self.assertEqual(DEFAULT_MT_MODEL, "Q8_0")
        self.assertEqual(set(MT_MODELS), {"Q8_0", "Q4_K_M", "7B_Q4_K_M", "30B_A3B_Q4_K_M"})
        self.assertEqual(MT_MODELS["Q8_0"]["file"], "Hy-MT3-1.8B-Q8_0.gguf")
        self.assertEqual(MT_MODELS["Q4_K_M"]["file"], "Hy-MT3-1.8B-Q4_K_M.gguf")
        self.assertEqual(MT_MODELS["Q8_0"]["size"], 1908528448)
        self.assertEqual(MT_MODELS["Q4_K_M"]["size"], 1348432160)
        self.assertEqual(MT_MODELS["7B_Q4_K_M"]["file"], "Hy-MT3-7B-Q4_K_M.gguf")
        self.assertEqual(MT_MODELS["7B_Q4_K_M"]["size"], 5145531232)
        self.assertEqual(MT_MODELS["30B_A3B_Q4_K_M"]["file"], "Hy-MT3-30B-A3B-Q4_K_M.gguf")
        self.assertEqual(MT_MODELS["30B_A3B_Q4_K_M"]["size"], 19502694048)
        self.assertEqual(MT_MODELS["30B_A3B_Q4_K_M"]["kind"], "moe")
        for meta in MT_MODELS.values():
            self.assertTrue(meta["url"].endswith("/" + meta["file"]))
            self.assertTrue(meta["dl"] and meta["vram"] and meta["note"])

    def test_key_normalization_and_meta(self):
        self.assertEqual(mt_model_key(None), "Q8_0")
        self.assertEqual(mt_model_key("Q4_K_M"), "Q4_K_M")
        self.assertEqual(mt_model_key("q4_k_m"), "Q4_K_M")
        self.assertEqual(mt_model_key("7b"), "7B_Q4_K_M")
        self.assertEqual(mt_model_key("hy-mt3-7b-q4_k-m"), "7B_Q4_K_M")
        self.assertEqual(mt_model_key("30b_a3b_q4_k_m"), "30B_A3B_Q4_K_M")
        self.assertEqual(mt_model_key("bogus"), "Q8_0")
        meta = mt_model_meta("Q4_K_M")
        self.assertEqual(meta["label"], "Hy-MT3-1.8B Q4_K_M")
        meta["label"] = "changed"
        self.assertEqual(mt_model_meta("Q4_K_M")["label"], "Hy-MT3-1.8B Q4_K_M")
        self.assertEqual(mt_model_display_key("Q8_0"), "1.8B_Q8_0")
        self.assertEqual(mt_model_display_key("Q4_K_M"), "1.8B_Q4_K_M")
        self.assertEqual(mt_model_display_key("7B_Q4_K_M"), "7B_Q4_K_M")
        self.assertEqual(mt_model_display_key("30B_A3B_Q4_K_M"), "30B_A3B_Q4_K_M")
        self.assertEqual(mt_model_display_key(None), "1.8B_Q8_0")

    def test_live_stack_reserve_lookup(self):
        self.assertEqual(live_stack_peak_mib("large-v3", "Q8_0"), 8286)
        self.assertEqual(live_stack_peak_mib("medium", "Q8_0"), 6662)
        self.assertEqual(live_stack_peak_mib("small", "IQ4_XS"), 4858)
        self.assertEqual(live_stack_peak_mib("large-v3", "q4_k_m"), 7710)
        self.assertEqual(live_stack_peak_mib("unknown", "bogus"), 8286)

    def test_moe_cache_budget_scaling(self):
        # 12 GB keeps the measured live budget formula; larger cards use user-chosen defaults.
        self.assertEqual(moe_cache_mib(12288, 8286), 640)
        self.assertEqual(moe_cache_mib(12288, 6662), 2304)
        self.assertEqual(moe_cache_mib(16384, 8286), 4096)
        self.assertEqual(moe_cache_mib(24576, 8286), 8192)
        self.assertEqual(moe_cache_mib(32768, 8286), 10240)
        self.assertEqual(moe_cache_mib(65536, 8286), 10240)
        self.assertEqual(moe_cache_mib(8192, 8286), 0)
        self.assertEqual(moe_cache_mib(None, 8286), 0)
        self.assertEqual(moe_cache_mib(0, 8286), 0)
        # GPU Demucs (~8.4 GB peak) is reserved; 12 GB small/IQ4 budget becomes 0, 24 GB is reduced.
        self.assertEqual(GPU_DEMUCS_PEAK_MIB, 8394)
        self.assertEqual(moe_cache_mib(12288, 4858, demucs_gpu=True), 0)
        self.assertEqual(moe_cache_mib(24576, 8286, demucs_gpu=True), 3840)
        self.assertEqual(moe_cache_mib(24576, 4858, demucs_gpu=True), 7168)
        self.assertEqual(moe_cache_mib(32768, 8286, demucs_gpu=True), 10240)

    def test_demucs_gpu_fits_stack_with_30b(self):
        self.assertFalse(demucs_gpu_fits_stack(12288, 4858, "30B_A3B_Q4_K_M"))
        self.assertFalse(demucs_gpu_fits_stack(16384, 4858, "30B_A3B_Q4_K_M"))
        self.assertTrue(demucs_gpu_fits_stack(24576, 4858, "30B_A3B_Q4_K_M"))
        self.assertTrue(demucs_gpu_fits_stack(24576, 8286, "30B_A3B_Q4_K_M"))
        # Full GPU 30B + GPU Demucs does not fit on 32 GB; dense translators keep old behavior.
        self.assertFalse(demucs_gpu_fits_stack(32768, 8286, "30B_A3B_Q4_K_M", full_gpu=True))
        self.assertTrue(demucs_gpu_fits_stack(49152, 8286, "30B_A3B_Q4_K_M", full_gpu=True))
        self.assertTrue(demucs_gpu_fits_stack(12288, 8286, "Q8_0"))
        self.assertEqual(
            mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5", total_vram_mb=24576,
                          reserve_mb=8286, demucs_gpu=True),
            ["-ngl", "99", "-cmoe", "-lm", "none", "--moe-cache-cpu-share", "0.6",
             "--moe-cache-mib", "3840"])

    def test_moe_full_gpu_fit_and_args(self):
        self.assertEqual(moe_full_gpu_required_mib("30B_A3B_Q4_K_M", 8286), 19624 + 8286)
        self.assertFalse(moe_full_gpu_fits(24576, 8286))
        self.assertFalse(moe_full_gpu_fits(24576, 4858))     # even minimal reserve can't fit safely on 24 GB
        self.assertTrue(moe_full_gpu_fits(32768, 8286))
        self.assertTrue(moe_full_gpu_fits(49152, 8286))
        self.assertFalse(moe_full_gpu_fits(None, 8286))
        self.assertEqual(
            mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5", total_vram_mb=32768,
                          reserve_mb=8286, full_gpu=True),
            ["-ngl", "99"])
        # Insufficient VRAM ignores full_gpu and falls back to hybrid args.
        self.assertEqual(
            mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5", total_vram_mb=24576,
                          reserve_mb=8286, full_gpu=True),
            ["-ngl", "99", "-cmoe", "-lm", "none", "--moe-cache-cpu-share", "0.6",
             "--moe-cache-mib", "8192"])
        self.assertEqual(
            mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5", total_vram_mb=12288,
                          reserve_mb=8286, full_gpu=True),
            ["-ngl", "99", "-cmoe", "-lm", "none", "--moe-cache-cpu-share", "0.6",
             "--moe-cache-mib", "640"])

    def test_mt_extra_args_cuda_moe_and_dense(self):
        args = mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5",
                             total_vram_mb=12288, reserve_mb=8286)
        self.assertEqual(args, ["-ngl", "99", "-cmoe", "-lm", "none",
                                "--moe-cache-cpu-share", "0.6", "--moe-cache-mib", "640"])
        # Unknown VRAM: no expert cache (safe base only), not a crash.
        self.assertEqual(mt_extra_args("30B_A3B_Q4_K_M", build="cuda-12.4",
                                       total_vram_mb=None, reserve_mb=8286),
                         ["-ngl", "99", "-cmoe", "-lm", "none"])
        # Non-CUDA runtimes keep standard full-GPU args.
        self.assertEqual(mt_extra_args("30B_A3B_Q4_K_M", build="vulkan",
                                       total_vram_mb=12288, reserve_mb=8286), ["-ngl", "99"])
        self.assertEqual(mt_extra_args("7B_Q4_K_M", build="cuda-13.5",
                                       total_vram_mb=12288, reserve_mb=8286), ["-ngl", "99"])
        self.assertEqual(mt_extra_args("Q8_0", build="cpu"), ["-ngl", "99"])

    def test_format_size(self):
        self.assertEqual(format_size(1024 ** 3), "1.00 GiB")
        self.assertEqual(format_size(512 * 1024 ** 2), "512 MiB")


    def test_moe_cache_manual_override(self):
        from mt_models import normalize_moe_cache_override
        self.assertIsNone(normalize_moe_cache_override(None))
        self.assertIsNone(normalize_moe_cache_override("auto"))
        self.assertIsNone(normalize_moe_cache_override("bad"))
        self.assertEqual(normalize_moe_cache_override(0), 0)
        self.assertEqual(normalize_moe_cache_override(300), 300)   # exact user-chosen MiB, no rounding
        self.assertEqual(normalize_moe_cache_override(999999), 16384)
        self.assertEqual(normalize_moe_cache_override(-50), 0)
        # Explicit 0 disables GPU expert cache even on CUDA MoE; auto formula unchanged when None.
        self.assertEqual(moe_cache_mib(12288, 8286, override_mib=0), 0)
        self.assertEqual(moe_cache_mib(None, 8286, override_mib=384), 384)
        self.assertEqual(moe_cache_mib(12288, 8286, override_mib=None), 640)
        self.assertEqual(
            mt_extra_args("30B_A3B_Q4_K_M", build="cuda-13.5",
                          total_vram_mb=12288, reserve_mb=8286, cache_override_mib=256),
            ["-ngl", "99", "-cmoe", "-lm", "none",
             "--moe-cache-cpu-share", "0.6", "--moe-cache-mib", "256"])
        self.assertEqual(
            mt_extra_args("Q8_0", build="cuda-13.5", cache_override_mib=256), ["-ngl", "99"])

    def test_mt_server_args_honors_manual_cache_override(self):
        from test_server_cancel import mod as op_mod
        old_build = op_mod.detect_llama_build
        old_spec = op_mod.mt_model_spec
        op_mod.detect_llama_build = lambda: "cuda-13.5"
        op_mod.mt_model_spec = lambda key: {"kind": "moe", "label": "30B", "path": Path("m.gguf")}
        try:
            srv = op_mod.MTTServer()
            srv.model_key = "30B_A3B_Q4_K_M"
            srv.model_path = Path("m.gguf")
            srv.total_vram_mb = 12288
            srv.reserve_mb = 8286
            srv.cache_override_mib = 256
            args = srv._args(Path("."))
            self.assertEqual(args[args.index("--moe-cache-mib") + 1], "256")
            self.assertIn("(manual)", srv.launch_detail)
            srv.cache_override_mib = 0
            args0 = srv._args(Path("."))
            self.assertNotIn("--moe-cache-mib", args0)
            self.assertIn("no GPU cache", srv.launch_detail)
            srv.cache_override_mib = None
            args_auto = srv._args(Path("."))
            self.assertEqual(args_auto[args_auto.index("--moe-cache-mib") + 1], "640")
            self.assertNotIn("(manual)", srv.launch_detail)
            # Full-GPU mode only activates when VRAM fits; otherwise hybrid fallback.
            srv.total_vram_mb = 32768
            srv.full_gpu = True
            self.assertNotIn("-cmoe", srv._args(Path(".")))
            self.assertIn("Full GPU", srv.launch_detail)
            srv.total_vram_mb = 24576
            self.assertIn("-cmoe", srv._args(Path(".")))
        finally:
            op_mod.detect_llama_build = old_build
            op_mod.mt_model_spec = old_spec

    def test_mt_launch_plan_builder(self):
        from mt_launch_plan import build_plan
        p = build_plan("30B_A3B_Q4_K_M", "large-v3", "Q8_0", total_vram_mb=12288)
        self.assertEqual(p["cache_mib"], 640)
        self.assertEqual(p["cache_mode"], "auto")
        self.assertIn("--moe-cache-mib", p["extra_args"])
        p0 = build_plan("30B_A3B_Q4_K_M", "large-v3", "Q8_0", total_vram_mb=12288, override_mib=0)
        self.assertEqual(p0["cache_mode"], "manual")
        self.assertNotIn("--moe-cache-mib", p0["extra_args"])
        pd = build_plan("Q8_0", total_vram_mb=12288)
        self.assertIsNone(pd["cache_mib"])
        self.assertEqual(pd["extra_args"], ["-ngl", "99"])

if __name__ == "__main__":
    unittest.main()
