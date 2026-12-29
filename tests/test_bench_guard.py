import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bench_guard import (  # noqa: E402
    LiveSessionActiveError, check_benchmark_allowed, is_lock_held, query_opendub_pids,
)


class BenchGuardTests(unittest.TestCase):
    def test_live_opendub_process_blocks_gpu(self):
        procs = [{"pid": 42952, "name": "pythonw.exe",
                  "cmdline": r'"D:\venv\pythonw.exe" "D:\app\opendub.pyw"'}]
        with self.assertRaises(LiveSessionActiveError):
            check_benchmark_allowed(needs_gpu=True, allow_live_cpu=True,
                                    processes=procs, lock_held=False)

    def test_held_instance_lock_blocks_gpu_without_process_list(self):
        with self.assertRaises(LiveSessionActiveError):
            check_benchmark_allowed(needs_gpu=True, processes=[], lock_held=True)

    def test_cpu_heavy_guard_and_explicit_opt_in(self):
        procs = [{"pid": 100, "name": "python.exe", "cmdline": "python opendub.pyw"}]
        with self.assertRaises(LiveSessionActiveError):
            check_benchmark_allowed(needs_gpu=False, cpu_threads=8, processes=procs, lock_held=False)
        rep = check_benchmark_allowed(needs_gpu=False, cpu_threads=8, allow_live_cpu=True,
                                      processes=procs, lock_held=False)
        self.assertTrue(rep["live_detected"])
        rep2 = check_benchmark_allowed(needs_gpu=False, cpu_threads=2, processes=procs, lock_held=False)
        self.assertEqual(rep2["opendub_pids"], [100])

    def test_gpu_free_memory_threshold_uses_injected_nvml_data(self):
        gpu = {"memory_used_mib": 8000, "memory_free_mib": 4288, "memory_total_mib": 12288}
        rep = check_benchmark_allowed(needs_gpu=True, processes=[], lock_held=False,
                                      gpu_info=gpu, min_free_vram_mib=3500)
        self.assertFalse(rep["live_detected"])
        with self.assertRaises(RuntimeError):
            check_benchmark_allowed(needs_gpu=True, processes=[], lock_held=False,
                                    gpu_info=gpu, min_free_vram_mib=5000)

    def test_non_python_opendub_mentions_ignored(self):
        procs = [
            {"pid": 11, "name": "Code.exe", "cmdline": "Code opendub.pyw"},
            {"pid": 12, "name": "powershell.exe", "cmdline": "Get-Content opendub.pyw"},
            {"pid": 13, "name": "pythonw.exe", "cmdline": "pythonw.exe other_app.py"},
        ]
        self.assertEqual(query_opendub_pids(procs), [])

    def test_real_file_lock_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opendub.lock"
            self.assertFalse(is_lock_held(p))  # nonexistent
            p.write_bytes(b"x")
            self.assertFalse(is_lock_held(p))  # exists, unlocked


if __name__ == "__main__":
    unittest.main()
