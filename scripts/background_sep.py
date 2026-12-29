"""Background bed for OpenDub: remove voices, keep the music / ambient noise.

Model: HT-Demucs FT **vocals specialist** exported to ONNX
(`htdemucs_ft_vocals_fp16weights.onnx`, 158 MB, MIT — facebookresearch/demucs HT-Demucs by Meta,
ONNX export/packaging by StemSplit, https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx).

Per chunk the specialist predicts the vocals stem; the instrumental bed is `mix - vocals`, which keeps
drums, bass, other instruments and background noise while suppressing speech/singing. Runs CPU-only
(8 ONNX Runtime threads): measured ~1.3-1.5 s per 7.8 s window on the dev box (RTF ~0.17-0.19), so it
does not touch the GPU Whisper/TTS/MT already share.

The ONNX graph has a fixed input shape — 7.8 s @ 44.1 kHz stereo (343,980 samples). `BedStreamer`
overlap-adds successive 7.8 s windows with a 5.85 s hop (25 % overlap, linear triangular window) into a
continuous 16 kHz mono bed: the first segment of 5.85 s is ready after 7.8 s of audio + one model run,
then one segment per 5.85 s of audio.
"""
from __future__ import annotations

import numpy as np

SR16 = 16000
MODEL_SR = 44100
SEGMENT_SAMPLES = 343980            # 7.8 s @ 44.1 kHz — fixed "mix" input of the ONNX graph
VOCALS_ROW = 3                      # output row in SOURCES = ("drums", "bass", "other", "vocals")
SEG_16K = 124800                    # 7.8 s @ 16 kHz
HOP_16K = 93600                     # 5.85 s @ 16 kHz
OVERLAP_16K = SEG_16K - HOP_16K     # 1.95 s


class BackgroundSeparator:
    """HT-Demucs vocals specialist (ONNX Runtime) -> instrumental bed for a 7.8 s 16 kHz mono window.

    device: "cpu" (default — RTF ~0.17-0.19 with 8 threads, leaves the GPU to Whisper/TTS/MT) or "cuda"
    (needs onnxruntime-gpu + CUDA and ~8 GB free VRAM — ~12x faster, 0.10 s per window; falls back to CPU
    when CUDA is unavailable). `self.device` reports what actually runs.
    """

    def __init__(self, model_path, threads: int = 8, device: str = "cpu"):
        try:
            from ort_dll_paths import activate_gpu_overlay
            activate_gpu_overlay()
        except Exception:
            pass
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        want_cuda = str(device or "cpu").strip().lower() in ("cuda", "gpu")
        if want_cuda:
            # Register CUDA/CUDA-13 bin dirs + nvidia cuDNN/cuBLAS pip DLL dirs, then let ORT
            # preload its CUDA/cuDNN DLLs before querying providers/creating the CUDA session.
            try:
                from ort_dll_paths import prepare_cuda_dll_paths
                prepare_cuda_dll_paths()
            except Exception:
                pass
            try:
                preload = getattr(ort, "preload_dlls", None)
                if callable(preload):
                    preload()
            except Exception:
                pass
        avail = set(ort.get_available_providers())
        self._sess = None
        if want_cuda and "CUDAExecutionProvider" in avail:
            try:
                self._sess = ort.InferenceSession(
                    str(model_path), sess_options=so,
                    providers=[("CUDAExecutionProvider",
                                {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}),
                               "CPUExecutionProvider"])
                if "CUDAExecutionProvider" not in self._sess.get_providers():
                    self._sess = None      # silently fell back inside ORT -> build an explicit CPU session
            except Exception:
                self._sess = None
        if self._sess is None:
            self._sess = ort.InferenceSession(str(model_path), sess_options=so,
                                              providers=["CPUExecutionProvider"])
        self.device = "cuda" if "CUDAExecutionProvider" in self._sess.get_providers() else "cpu"
        # warm up (allocates arenas / loads kernels once so the first real window is not slower)
        self._sess.run(["stems"], {"mix": np.zeros((1, 2, SEGMENT_SAMPLES), dtype=np.float32)})

    def _stems_16k(self, x16: np.ndarray):
        """Run the ONNX session once on one 7.8 s window -> (vocals_16k, inst_16k) before slicing."""
        from scipy.signal import resample_poly
        x16 = np.asarray(x16, dtype=np.float32)
        x44 = resample_poly(x16, 441, 160).astype(np.float32)       # 124800 -> 343980 samples, 16k -> 44.1k
        if len(x44) < SEGMENT_SAMPLES:
            x44 = np.pad(x44, (0, SEGMENT_SAMPLES - len(x44)))
        elif len(x44) > SEGMENT_SAMPLES:
            x44 = x44[:SEGMENT_SAMPLES]
        mix = np.stack([x44, x44])[None]                            # (1, 2, N) stereo (mono duplicated)
        stems = self._sess.run(["stems"], {"mix": mix})[0][0]       # (4, 2, N)
        voc44 = stems[VOCALS_ROW]                                   # (2, N)
        inst44 = mix[0] - voc44                                     # instrumental = mix - vocals estimate
        voc16 = resample_poly(voc44.mean(axis=0), 160, 441).astype(np.float32)
        inst16 = resample_poly(inst44.mean(axis=0), 160, 441).astype(np.float32)
        return voc16, inst16

    def separate(self, x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One ONNX inference -> `(vocals_16k, instrumental_16k)` (both `len(x16)` samples).

        Useful for ASR experiments that need the vocals stem as well as the bed without
        running Demucs a second time.
        """
        n = len(x16)
        voc16, inst16 = self._stems_16k(x16)
        out_v = np.zeros(n, dtype=np.float32)
        out_i = np.zeros(n, dtype=np.float32)
        m = min(n, len(voc16), len(inst16))
        out_v[:m] = voc16[:m]
        out_i[:m] = inst16[:m]
        return out_v, out_i

    def instrumental(self, x16: np.ndarray) -> np.ndarray:
        """x16: mono float32 16 kHz, SEG_16K samples -> same-length mono float32 16 kHz instrumental bed."""
        return self.separate(x16)[1]


class BedStreamer:
    """Continuous overlapping bed: feed 16 kHz mono samples, get finished bed segments (HOP_16K each).

    Overlap-add with the same triangular window scheme as demucs-onnx's chunked inference:
    window i covers input samples [i*HOP, i*HOP + SEG); after it is separated, input range
    [i*HOP, (i+1)*HOP) is final — its first OVERLAP samples blend with the previous window's
    fade-out tail, the rest is the current window's unweighted middle.
    """

    def __init__(self, sep: BackgroundSeparator):
        self.sep = sep
        fade = np.linspace(0.0, 1.0, OVERLAP_16K, dtype=np.float32)
        w = np.ones(SEG_16K, dtype=np.float32)
        w[:OVERLAP_16K] = fade
        w[-OVERLAP_16K:] = fade[::-1]
        self._win = w
        self.reset()

    def reset(self):
        self._buf = np.zeros(0, dtype=np.float32)
        self._carry = np.zeros(OVERLAP_16K, dtype=np.float32)
        self._wcarry = np.zeros(OVERLAP_16K, dtype=np.float32)

    def feed(self, samples) -> list:
        """Append 16 kHz mono samples; returns the list of completed bed segments (float32, HOP_16K)."""
        out = []
        if samples is None or len(samples) == 0:
            return out
        x = np.asarray(samples, dtype=np.float32)
        self._buf = np.concatenate([self._buf, x]) if len(self._buf) else x.copy()
        while len(self._buf) >= SEG_16K:
            window = self._buf[:SEG_16K]
            bed = self.sep.instrumental(window)
            weighted = bed * self._win
            seg = np.empty(HOP_16K, dtype=np.float32)
            seg[:OVERLAP_16K] = ((self._carry + weighted[:OVERLAP_16K])
                                 / np.maximum(self._wcarry + self._win[:OVERLAP_16K], 1e-8))
            seg[OVERLAP_16K:] = weighted[OVERLAP_16K:HOP_16K]
            self._carry = weighted[HOP_16K:SEG_16K].copy()
            self._wcarry = self._win[HOP_16K:SEG_16K].copy()
            self._buf = self._buf[HOP_16K:].copy()
            out.append(seg)
        return out
class StemStreamer:
    """Continuous OLA streamer producing aligned `(bed_seg, vocal_seg)` pairs from one ONNX pass.

    Same 7.8 s windows / 5.85 s hop / triangular window weights as `BedStreamer`, using
    `sep.separate(window)` once per window instead of `sep.instrumental(window)`. Output pair `i`
    covers input samples `[i*HOP_16K, (i+1)*HOP_16K)` with exact sample alignment for both stems.
    Offline helper for vocal-stem ASR studies; live `BedStreamer` behavior is unchanged.
    """

    def __init__(self, sep):
        self.sep = sep
        fade = np.linspace(0.0, 1.0, OVERLAP_16K, dtype=np.float32)
        w = np.ones(SEG_16K, dtype=np.float32)
        w[:OVERLAP_16K] = fade
        w[-OVERLAP_16K:] = fade[::-1]
        self._win = w
        self.reset()

    def reset(self):
        self._buf = np.zeros(0, dtype=np.float32)
        self._bcarry = np.zeros(OVERLAP_16K, dtype=np.float32)
        self._vcarry = np.zeros(OVERLAP_16K, dtype=np.float32)
        self._wcarry = np.zeros(OVERLAP_16K, dtype=np.float32)

    def feed(self, samples) -> list:
        out = []
        if samples is None or len(samples) == 0:
            return out
        x = np.asarray(samples, dtype=np.float32)
        self._buf = np.concatenate([self._buf, x]) if len(self._buf) else x.copy()
        while len(self._buf) >= SEG_16K:
            window = self._buf[:SEG_16K]
            voc, bed = self.sep.separate(window)   # one ONNX run; both stems
            wb = bed * self._win
            wv = voc * self._win
            seg_b = np.empty(HOP_16K, dtype=np.float32)
            seg_v = np.empty(HOP_16K, dtype=np.float32)
            denom = np.maximum(self._wcarry + self._win[:OVERLAP_16K], 1e-8)
            seg_b[:OVERLAP_16K] = (self._bcarry + wb[:OVERLAP_16K]) / denom
            seg_b[OVERLAP_16K:] = wb[OVERLAP_16K:HOP_16K]
            seg_v[:OVERLAP_16K] = (self._vcarry + wv[:OVERLAP_16K]) / denom
            seg_v[OVERLAP_16K:] = wv[OVERLAP_16K:HOP_16K]
            self._bcarry = wb[HOP_16K:].copy()
            self._vcarry = wv[HOP_16K:].copy()
            self._wcarry = self._win[HOP_16K:].copy()
            self._buf = self._buf[HOP_16K:].copy()
            out.append((seg_b, seg_v))
        return out
