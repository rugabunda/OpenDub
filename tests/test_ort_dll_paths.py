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
            cublas_bin = site / "nvidia" / "cublas" / "bin"
            cublas_bin.mkdir(parents=True)
            (cublas_bin / "cublasLt64_13.dll").write_bytes(b"x")
            dirs = ort_dll_paths.discover_cuda_dll_dirs(
                env={"CUDA_PATH": str(cuda), "PATH": os.pathsep.join([str(path_cuda), str(root / "missing")])},
                path_entries=[str(path_cuda), str(root / "missing")],
                sys_path=[str(site), str(root / "other")],
            )
            self.assertIn(str(cuda64.resolve()), dirs)
            self.assertIn(str(cuda_bin.resolve()), dirs)
            self.assertIn(str(path_cuda.resolve()), dirs)
            self.assertIn(str(cudnn_bin.resolve()), dirs)
            self.assertIn(str(cublas_bin.resolve()), dirs)
            self.assertEqual(len(dirs), len(set(dirs)))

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
                h1 = ort_dll_paths.prepare_cuda_dll_paths(env={}, path_entries=[], sys_path=[str(site)])
                h2 = ort_dll_paths.prepare_cuda_dll_paths(env={}, path_entries=[], sys_path=[str(site)])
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
