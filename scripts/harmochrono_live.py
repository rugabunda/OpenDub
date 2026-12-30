"""Optional live 48 kHz stereo background separation using HarmoChrono.

HarmoChrono (`harmochrono` package, `sep_base_48k`) splits the selected app's 48 kHz stereo
stream into vocals + accompaniment in 10 ms hops. In OpenDub's App mode the accompaniment is
used as the background bed under the continuous dub; original app audio is still used for
music-only passthrough. Pretrained weights are CC-BY-NC-SA-4.0 (local/non-commercial test
only); the package is optional and loaded lazily.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

HOP = 480                 # 10 ms at 48 kHz
SAMPLE_RATE = 48000
PRESET = "sep_base_48k"


class HarmoChronoStream:
    """Feed arbitrary 48 kHz stereo blocks; return aligned accompaniment 48 kHz stereo blocks."""

    def __init__(self, separator):
        self.sep = separator
        self._carry = np.zeros((0, 2), dtype=np.float32)
        try:
            self.sep.reset()
        except Exception:
            pass

    def reset(self):
        self._carry = np.zeros((0, 2), dtype=np.float32)
        try:
            self.sep.reset()
        except Exception:
            pass

    def process(self, stereo48):
        """Return (accompaniment [n,2], vocals [n,2]) in float32 at 48 kHz."""
        x = np.asarray(stereo48, dtype=np.float32)
        if x.ndim == 1:
            x = np.repeat(x[:, None], 2, axis=1)
        if x.ndim != 2 or x.shape[1] == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        x = x[:, :2]
        if len(self._carry):
            x = np.concatenate((self._carry, x), axis=0)
        n_frames = len(x) // HOP
        if n_frames <= 0:
            self._carry = x.copy()
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
        use = x[: n_frames * HOP]
        self._carry = x[n_frames * HOP :].copy()
        accs = []
        vocs = []
        for i in range(n_frames):
            frame = use[i * HOP : (i + 1) * HOP]
            vocals, accompaniment = self.sep.step_10ms(frame)
            accs.append(np.asarray(accompaniment, dtype=np.float32))
            vocs.append(np.asarray(vocals, dtype=np.float32))
        return np.concatenate(accs, axis=0), np.concatenate(vocs, axis=0)


def should_process_harmochrono(enabled, keep_background, app_mode, layer_active, layer_idle):
    """Run HarmoChrono only when its accompaniment bed can actually be played.

    During original-music passthrough (or bypass/fade-out) the passthrough worker must stay
    lightweight; running 10 ms GPU steps in the audio thread there caused periodic crackle.
    """
    return bool(enabled and keep_background and app_mode and not layer_active and layer_idle)


def prepare_ort_gpu_overlay(log=None):
    """Prefer the app-local onnxruntime-gpu overlay (CUDA 13 + cuDNN 9) before importing ORT."""
    try:
        from ort_dll_paths import activate_gpu_overlay, prepare_cuda_dll_paths
        if not activate_gpu_overlay():
            return False
        prepare_cuda_dll_paths()
        try:
            import onnxruntime as ort
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                preload()
        except Exception as e:
            if callable(log):
                log(f"harmochrono: ORT CUDA preload warning: {str(e)[:140]}")
        return True
    except Exception as e:
        if callable(log):
            log(f"harmochrono: CUDA overlay unavailable: {str(e)[:140]}")
        return False


def load_harmochrono_separator(cache_dir, log=print):
    """Load sep_base_48k; prefer CUDA FP16 + CUDA Graph, fall back to CPU INT8.

    Returns (separator, description). Raises when neither backend loads.
    """
    from harmochrono.separation import MusicSeparator

    cache = str(cache_dir) if cache_dir else None
    gpu_err = ""
    try:
        t0 = time.time()
        sep = MusicSeparator.from_pretrained(
            PRESET, variant="fp16", device="cuda", cuda_graph=True, threads=1, cache_dir=cache)
        prov = getattr(sep, "active_provider", "") or ""
        if "CUDA" not in prov and "Tensorrt" not in prov:
            raise RuntimeError(f"CUDAExecutionProvider unavailable (got {prov or 'none'})")
        desc = (f"GPU FP16 + CUDA Graph in {time.time() - t0:.1f}s"
                if getattr(sep, "cuda_graph_enabled", False)
                else f"GPU FP16 in {time.time() - t0:.1f}s")
        return sep, desc
    except Exception as e:
        gpu_err = str(e).replace("\n", " ").strip()[:160]
        if callable(log):
            log(f"harmochrono: GPU FP16 unavailable ({gpu_err}) — falling back to CPU INT8")
    t0 = time.time()
    sep = MusicSeparator.from_pretrained(
        PRESET, variant="int8", device="cpu", threads=4, cache_dir=cache)
    return sep, f"CPU INT8 4 threads in {time.time() - t0:.1f}s"


def rms_db(x) -> float:
    """RMS level in dBFS for a float array, or -120.0 for silence/empty."""
    try:
        a = np.asarray(x, dtype=np.float32)
        if a.size == 0:
            return -120.0
        v = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
        return round(20.0 * np.log10(max(v, 1e-6)), 1)
    except Exception:
        return -120.0
