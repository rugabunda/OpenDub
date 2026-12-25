"""speaker_gender.py — tiny offline speaker-gender classifier for OpenDub.

Model: syntropicsignal-ai/gender-voice-classifier (MIT, 0.64 MB, 166K-param Bi-LSTM ONNX,
gender_classifier_200k.onnx). Input: 40 MFCCs from a 16 kHz mono 3 s clip that are normalized per
coefficient (mean/std), tensor (1, 40, T); output: one logit, sigmoid(logit) = P(female).

The pretrained MFCC front end is librosa.feature.mfcc(y, sr=16000, n_mfcc=40, n_fft=512,
hop_length=160, n_mels=80) followed by per-feature mean/std normalization. librosa is NOT required:
mfcc40() reimplements exactly that computation with numpy/scipy only (Hann STFT with center padding,
Slaney mel filterbank with Slaney area norm, power to dB with ref=1 / amin=1e-10 / top_db=80,
orthonormal DCT-II), so only onnxruntime + numpy/scipy are needed at inference time.
"""
from __future__ import annotations

import numpy as np

SR = 16000
CLIP_S = 3.0
N_MFCC = 40
N_FFT = 512
HOP = 160
N_MELS = 80

_MEL_F_SP = 200.0 / 3.0
_MEL_MIN_LOG_HZ = 1000.0
_MEL_MIN_LOG_MEL = _MEL_MIN_LOG_HZ / _MEL_F_SP
_MEL_LOGSTEP = np.log(6.4) / 27.0


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = f / _MEL_F_SP
    log_t = f >= _MEL_MIN_LOG_HZ
    if np.any(log_t):
        mel = np.where(log_t, _MEL_MIN_LOG_MEL + np.log(np.maximum(f, 1e-12) / _MEL_MIN_LOG_HZ) / _MEL_LOGSTEP, mel)
    return mel


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = _MEL_F_SP * m
    log_t = m >= _MEL_MIN_LOG_MEL
    if np.any(log_t):
        f = np.where(log_t, _MEL_MIN_LOG_HZ * np.exp(_MEL_LOGSTEP * (m - _MEL_MIN_LOG_MEL)), f)
    return f


_MEL_CACHE = {}


def _mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """librosa.filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr/2, htk=False, norm='slaney')."""
    key = (sr, n_fft, n_mels)
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]
    fmin, fmax = 0.0, sr / 2.0
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    fdiff = np.diff(hz)
    fftfreqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    ramps = np.subtract.outer(hz, fftfreqs)
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (hz[2:] - hz[:-2]))[:, None]     # Slaney area normalization
    _MEL_CACHE[key] = weights
    return weights


def mfcc40(y, sr: int = SR, n_mfcc: int = N_MFCC, n_fft: int = N_FFT, hop_length: int = HOP,
           n_mels: int = N_MELS) -> np.ndarray:
    """librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, n_fft=512, hop_length=160, n_mels=80) in numpy/scipy."""
    from scipy.fft import dct
    from scipy.signal import get_window

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        y = np.zeros(n_fft, dtype=np.float32)
    # stft: center=True with 'constant' zero padding (librosa >= 0.10 default pad_mode)
    yp = np.pad(y, (n_fft // 2, n_fft // 2), mode="constant")
    n_frames = 1 + (len(yp) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    frames = yp[idx]
    window = get_window("hann", n_fft, fftbins=True).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).T                       # (1 + n_fft/2, T)
    mel = _mel_filterbank(sr, n_fft, n_mels).astype(np.float32) @ power  # (n_mels, T)
    db = 10.0 * np.log10(np.maximum(1e-10, mel))
    db = np.maximum(db, db.max() - 80.0)                             # top_db=80, ref=1.0
    mfcc = dct(db, type=2, axis=0, norm="ortho")[:n_mfcc].astype(np.float32)
    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True) + 1e-8
    return (mfcc - mean) / std


def _best_clip(audio: np.ndarray, sr: int = SR, seconds: float = CLIP_S) -> np.ndarray:
    """Pick the most energetic `seconds`-long window (pad with zeros if the audio is shorter)."""
    want = int(sr * seconds)
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if y.size < want:
        return np.pad(y, (0, want - y.size))
    if y.size == want:
        return y
    hop = sr // 4
    best, best_e = 0, -1.0
    for s in range(0, y.size - want + 1, hop):
        e = float(np.mean(y[s:s + want] ** 2))
        if e > best_e:
            best, best_e = s, e
    return y[best:best + want]


class GenderClassifier:
    """Thin ONNX wrapper. classify(audio)->('female'|'male', p_female) or (None, None) on failure."""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self._sess = None
        self._failed = False

    def _session(self):
        if self._sess is not None or self._failed:
            return self._sess
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(self.model_path, sess_options=opts,
                                              providers=["CPUExecutionProvider"])
        except Exception:
            self._failed = True
        return self._sess

    def available(self) -> bool:
        return self._session() is not None

    def classify(self, audio, sr: int = SR):
        sess = self._session()
        if sess is None:
            return None, None
        try:
            y = np.asarray(audio, dtype=np.float32).reshape(-1)
            if sr != SR and sr > 0:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(int(sr), SR)
                y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
            clip = _best_clip(y)
            feats = mfcc40(clip)[None, :, :].astype(np.float32)
            logit = float(sess.run(["logits"], {"mfcc": feats})[0][0, 0])
            p_female = 1.0 / (1.0 + np.exp(-logit))
            return ("female" if p_female > 0.5 else "male"), float(p_female)
        except Exception:
            return None, None
