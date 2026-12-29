import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ort_dll_paths  # noqa: E402


class OrtDllPathsTests(unittest.TestCase):
    def test_discovers_env_path_nvidia_dirs_without_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda = root / "cuda"
            cuda64 = cuda / "bin" / "x64"
            cuda64.mkdir(parents=True)
            (cuda64 / "cudart64_13.dll").write_bytes(b"x")
            cuda_bin = cuda / "bin"
            (cuda_bin / "cudart64_13.dll").write_bytes(b"x")
            path_cuda = root / "pathcuda"
            path_cuda.mkdir()
            (path_cuda / "cublas64_13.dll").write_bytes(b"x")
            site = root / "site"
            cudnn_bin = site / "nvidia" / "cudnn" / "bin"
            cudnn_bin.mkdir(parents=True)
            (cudnn_bin / "cudnn64_9.dll").write_bytes(b"x")
            nested_bin = site / "nvidia" / "cublas" / "bin" / "x64"
            nested_bin.mkdir(parents=True)
            (nested_bin / "cublasLt64_13.dll").write_bytes(b"x")
            app = root / "app"
            llama_bin = app / "llama-cpp" / "bin"
            llama_bin.mkdir(parents=True)
            (llama_bin / "cudart64_13.dll").write_bytes(b"x")
            dirs = ort_dll_paths.discover_cuda_dll_dirs(
                env={"CUDA_PATH": str(cuda), "PATH": os.pathsep.join([str(path_cuda), str(root / "missing")])},
                path_entries=[str(path_cuda), str(root / "missing")],
                sys_path=[str(site), str(root / "other")],
                app_root=str(app),
            )
            self.assertIn(str(cuda64.resolve()), dirs)
            self.assertIn(str(cuda_bin.resolve()), dirs)
            self.assertIn(str(path_cuda.resolve()), dirs)
            self.assertIn(str(cudnn_bin.resolve()), dirs)
            self.assertIn(str(nested_bin.resolve()), dirs)
            self.assertIn(str(llama_bin.resolve()), dirs)
            self.assertEqual(len(dirs), len(set(dirs)))

    def test_activate_gpu_overlay_prepends_only_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            purelib = Path(td) / "site"
            purelib.mkdir()
            self.assertFalse(ort_dll_paths.activate_gpu_overlay(purelib=str(purelib)))
            overlay = purelib / ort_dll_paths.ORT_GPU_DIR_NAME
            (overlay / "onnxruntime").mkdir(parents=True)
            old_path = list(sys.path)
            try:
                self.assertTrue(ort_dll_paths.activate_gpu_overlay(purelib=str(purelib)))
                self.assertEqual(sys.path[0], str(overlay))
                self.assertTrue(ort_dll_paths.activate_gpu_overlay(purelib=str(purelib)))
                self.assertEqual(sys.path.count(str(overlay)), 1)
            finally:
                sys.path[:] = old_path

    def test_prepare_registers_dll_directories_once(self):
        old_done, old_handles = ort_dll_paths._DONE, list(ort_dll_paths._HANDLES)
        old_add = getattr(os, "add_dll_directory", None)
        registered = []
        ort_dll_paths._DONE = False
        ort_dll_paths._HANDLES.clear()
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory = lambda d: registered.append(str(d)) or f"h:{d}"
            with tempfile.TemporaryDirectory() as td:
                site = Path(td) / "site"
                cudnn_bin = site / "nvidia" / "cudnn" / "bin"
                cudnn_bin.mkdir(parents=True)
                (cudnn_bin / "cudnn64_9.dll").write_bytes(b"x")
                h1 = ort_dll_paths.prepare_cuda_dll_paths(env={}, path_entries=[], sys_path=[str(site)],
                                                          app_root=str(Path(td) / "noapp"))
                h2 = ort_dll_paths.prepare_cuda_dll_paths(env={}, path_entries=[], sys_path=[str(site)],
                                                          app_root=str(Path(td) / "noapp"))
                self.assertEqual(h1, h2)  # cached; no second registration
                if os.name == "nt":
                    self.assertIn(str(cudnn_bin.resolve()), registered)
        finally:
            if old_add is not None:
                os.add_dll_directory = old_add
            ort_dll_paths._DONE = old_done
            ort_dll_paths._HANDLES[:] = old_handles


if __name__ == "__main__":
    unittest.main()
