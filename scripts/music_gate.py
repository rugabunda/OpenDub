"""FireRedVAD AED music/speech pre-gate for live same-stream passthrough.

Live policy (opt-in; default off):
  - Run the official FireRedVAD AED ONNX on rolling 1.5 s windows every 0.25 s of 16 kHz mono audio.
  - Window speech: >= 30% of frames have speech >= 0.40.
  - Window music entry: >= 60% of frames have music >= 0.50 and speech <= 3% (singing allowed).
  - Enter bypass after 5 consecutive music windows (~1.25 s sustained music).
  - While bypassed, stay while music stays >= 50% of the window (even with singing/vocals or
    false speech spikes inside music). Short music drops/silence keep the layer active too;
    once music drops below 50%, sustained speech (6 consecutive speech windows, ~1.5 s) exits to
    dubbing, so brief false speech dips cannot drop/re-add the layer. There is no timeout exit on
    silence/music gaps. "normal" and "dub" both mean normal dubbing (no bypass).
  - With `early_speech_exit` (used when HarmoChrono supplies a continuous accompaniment bed),
    bypass also exits after 6 consecutive speech windows (~1.5 s) even while music keeps playing,
    so the original vocal layer hands back to the accompaniment bed under dubbing.

This module is pure CPU inference (tiny 2.3 MB ONNX model) and does not touch audio routing;
DubEngine owns the passthrough event, TTS skip, and playback gating.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME_LEN = 400          # 25 ms
FRAME_SHIFT = 160        # 10 ms
FFT_SIZE = 512
NUM_BINS = 80
PREEMPH = 0.97
EPS = float(np.finfo(np.float32).eps)

DEFAULT_WINDOW_S = 1.5
DEFAULT_HOP_S = 0.25
SPEECH_GUIDE_WINDOW_S = 0.6   # shorter speech-timing window (stage 1): lower onset latency
SPEECH_GUIDE_HOP_S = 0.10
SPEECH_FRAME_THR = 0.40
SINGING_FRAME_THR = 0.45
MUSIC_FRAME_THR = 0.50
SPEECH_WINDOW_FRAC = 0.30
MUSIC_WINDOW_FRAC = 0.60
MUSIC_MAX_SPEECH_FRAC = 0.03
MUSIC_HOLD_FRAC = 0.50
BYPASS_ENTER_WINDOWS = 5
BYPASS_SPEECH_EXIT_WINDOWS = 6
MUSIC_DUCK_GAIN = 0.25
MUSIC_DUCK_ATTACK_S = 0.2
MUSIC_DUCK_RELEASE_S = 0.6


def relative_start_gain(target_gain: float, start_percent: float) -> float:
    """Ramp-up hold level as a percentage of the live target (Bg) level.

    Start % is relative to the configured Bg target, never absolute output:
    target 0.40 with Start 10% -> 0.04 hold; Start 100% -> 0.40. Always in [0, target].
    """
    t = max(0.0, float(target_gain))
    pct = max(0.0, min(100.0, float(start_percent)))
    return max(0.0, min(t, t * pct / 100.0))


def _mel_scale(freq: float) -> float:
    return 1127.0 * math.log(1.0 + freq / 700.0)


def _build_mel_matrix() -> np.ndarray:
    """Kaldi fbank triangular mel weights [80, 256] (same as kaldi-native-fbank defaults)."""
    num_fft_bins = FFT_SIZE // 2
    fft_bin_width = SAMPLE_RATE / FFT_SIZE
    mel_low = _mel_scale(20.0)
    mel_high = _mel_scale(SAMPLE_RATE / 2.0)
    delta = (mel_high - mel_low) / (NUM_BINS + 1)
    mat = np.zeros((NUM_BINS, num_fft_bins), dtype=np.float32)
    for b in range(NUM_BINS):
        left = mel_low + b * delta
        center = mel_low + (b + 1) * delta
        right = mel_low + (b + 2) * delta
        for i in range(num_fft_bins):
            freq = fft_bin_width * i
            mel = _mel_scale(freq)
            if left < mel < right:
                if mel <= center:
                    w = (mel - left) / (center - left)
                else:
                    w = (right - mel) / (right - center)
                mat[b, i] = w
    return mat


_MEL = _build_mel_matrix()
_I = np.arange(FRAME_LEN, dtype=np.float64)
_WINDOW = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * _I / (FRAME_LEN - 1)), 0.85).astype(np.float32)


def load_cmvn_ark(path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Kaldi binary double-matrix CMVN file (2 x (dim+1)) -> (means, istd)."""
    b = Path(path).read_bytes()
    rows = int(np.frombuffer(b, dtype="<i4", count=1, offset=6)[0])
    cols = int(np.frombuffer(b, dtype="<i4", count=1, offset=11)[0])
    stats = np.frombuffer(b, dtype="<f8", count=rows * cols, offset=15).reshape(rows, cols)
    dim = cols - 1
    count = float(stats[0, dim])
    if count < 1.0:
        raise ValueError("cmvn count must be >= 1")
    means = stats[0, :dim] / count
    var = stats[1, :dim] / count - means * means
    istd = 1.0 / np.sqrt(np.maximum(var, 1e-20))
    return means.astype(np.float32), istd.astype(np.float32)


def kaldi_fbank_int16(audio_int16: np.ndarray, means: np.ndarray, istd: np.ndarray) -> np.ndarray:
    """Vectorized Kaldi-compatible 80-bin log-fbank + CMVN from int16-scaled samples.

    Matches kaldi-native-fbank defaults with dither=0, snip_edges=true, Povey window,
    pre-emphasis 0.97, DC removal, power spectrum, log(max(e, eps)).
    """
    x = np.asarray(audio_int16, dtype=np.float32).reshape(-1)
    n = len(x)
    if n < FRAME_LEN:
        return np.zeros((0, NUM_BINS), dtype=np.float32)
    nframes = 1 + (n - FRAME_LEN) // FRAME_SHIFT
    v = np.lib.stride_tricks.sliding_window_view(x, FRAME_LEN)[::FRAME_SHIFT].copy()
    v -= v.mean(axis=1, keepdims=True)
    orig = v.copy()
    v[:, 0] = orig[:, 0] - np.float32(PREEMPH) * orig[:, 0]
    v[:, 1:] = orig[:, 1:] - np.float32(PREEMPH) * orig[:, :-1]
    v *= _WINDOW
    spec = np.fft.rfft(v, n=FFT_SIZE, axis=1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)[:, :FFT_SIZE // 2]
    mel = power @ _MEL.T
    np.maximum(mel, EPS, out=mel)
    feat = np.log(mel, out=mel)
    feat = (feat - means) * istd
    return feat.astype(np.float32)


class ExponentialGainRamp:
    """Exponential (constant ratio per sample) gain ramp from the start of a transition.

    Used for the layered original-audio passthrough in App mode. Ramp to 0 still writes the
    decaying tail for the full duration; after that apply() returns None (idle/silent).
    """

    def __init__(self, duration_s: float = 0.5, floor: float = 1e-4):
        self.duration_s = max(0.01, float(duration_s))
        self.floor = max(1e-8, float(floor))
        self.reset()

    def reset(self):
        self.current = 0.0
        self.target = 0.0
        self.remain = 0
        self._start = self.floor
        self._rate = 1.0

    def ramp_to(self, target_gain: float, sample_rate: int, duration_s: float | None = None):
        """Start a fresh exponential ramp from the current gain to target_gain."""
        self.target = max(0.0, float(target_gain))
        dur = self.duration_s if duration_s is None else max(0.01, float(duration_s))
        self.remain = max(1, int(round(int(sample_rate) * dur)))
        self._start = max(self.current, self.floor)
        end = max(self.target, self.floor)
        self._rate = (end / self._start) ** (1.0 / self.remain)

    def set_immediate(self, gain: float):
        """Jump to a new steady gain (e.g. live Bg volume slider moving while active)."""
        g = max(0.0, float(gain))
        self.current = g
        self.target = g
        self.remain = 0
        self._start = max(g, self.floor)

    def apply(self, samples: np.ndarray):
        """Scale samples [n, channels] by the ramp; return None when fully idle/silent."""
        x = np.asarray(samples, dtype=np.float32)
        n = len(x)
        if n == 0:
            return None
        if self.remain <= 0:
            if self.target <= 0.0:
                self.current = 0.0
                return None
            self.current = self.target
            return (x * np.float32(self.target)).astype(np.float32)
        m = min(n, self.remain)
        gains = self._start * (self._rate ** np.arange(1, m + 1, dtype=np.float64))
        self._start = float(gains[-1])
        self.remain -= m
        self.current = float(gains[-1])
        if self.remain <= 0:
            self.current = self.target
            if m < n:
                gains = np.concatenate([gains, np.full(n - m, self.target, dtype=np.float64)])
        elif m < n:
            gains = np.concatenate([gains, np.full(n - m, float(gains[-1]), dtype=np.float64)])
        if gains.ndim == 1:
            gains = gains[:, None]
        return (x * gains.astype(np.float32)).astype(np.float32)


class RampedLayerGain:
    """Gain envelope for the layered original-music passthrough.

    Normal transitions: 0.5 s exponential fade-in/out to/from the live target gain.
    With ramp_enabled (music layer only):
      activation -> very brief exponential fade-in (fade_in_s) to start_gain (capped at target),
                    hold at start_gain for hold_s,
                    exponential curved ramp over ramp_up_s to the current target gain (100% of Bg),
                    then track live target changes immediately.
    Live Bg changes during hold update the hold level immediately (capped); changes during the
    ramp recompute the ramp target over the remaining ramp time; leaving the layer always uses
    a 0.5 s exponential fade-out from the current gain.
    """

    def __init__(self, fade_out_s: float = 0.5, fade_in_s: float = 0.08, ramp_up_s: float = 1.0,
                 floor: float = 1e-4):
        self.fade_out_s = max(0.01, float(fade_out_s))
        self.fade_in_s = max(0.01, float(fade_in_s))
        self.ramp_up_s = max(0.01, float(ramp_up_s))
        self.ramp = ExponentialGainRamp(self.fade_out_s, floor=floor)
        self.reset()

    def reset(self):
        self.ramp.reset()
        self.active_prev = False
        self.stage = "idle"
        self.hold_remaining = 0
        self._ramp_target = 0.0

    def _start_ramp(self, target: float, sr: int, duration_s: float):
        self._ramp_target = max(0.0, float(target))
        self.ramp.ramp_to(self._ramp_target, sr, duration_s=duration_s)

    @staticmethod
    def _cat(parts):
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=0)

    def process(self, samples, sr: int, active: bool, target_gain: float, ramp_enabled: bool,
                start_gain: float = 0.0, hold_s: float = 0.0):
        """Apply the envelope to samples [n, channels]; return scaled samples or None when idle."""
        x = np.asarray(samples, dtype=np.float32)
        n = len(x)
        if n == 0:
            return None
        target = max(0.0, float(target_gain))
        start = min(max(0.0, float(start_gain)), target)
        if active != self.active_prev:
            if active:
                if ramp_enabled:
                    self.stage = "fadein"
                    self._start_ramp(start, sr, self.fade_in_s)
                    self.hold_remaining = max(0, int(round(max(0.0, float(hold_s)) * sr)))
                else:
                    self.stage = "steady"
                    self._start_ramp(target, sr, self.fade_out_s)
            elif self.stage != "idle":
                self.stage = "fadeout"
                self._start_ramp(0.0, sr, self.fade_out_s)
            self.active_prev = bool(active)

        if self.stage == "idle":
            return None
        parts = []
        pos = 0
        while pos < n:
            st = self.stage
            remaining = n - pos
            if st == "idle":
                break
            if st == "fadein":
                if self.ramp.remain <= 0:
                    self.stage = "hold"
                    self.ramp.set_immediate(start)
                    continue
                m = min(remaining, self.ramp.remain)
                parts.append(self.ramp.apply(x[pos:pos + m]))
                pos += m
                if self.ramp.remain <= 0:
                    self.stage = "hold"
                    self.ramp.set_immediate(start)
            elif st == "hold":
                if self.hold_remaining <= 0:
                    self.stage = "rampup"
                    self._start_ramp(target, sr, self.ramp_up_s)
                    continue
                if abs(self.ramp.current - start) > 1e-7 or self.ramp.remain > 0:
                    self.ramp.set_immediate(start)
                m = min(remaining, self.hold_remaining)
                parts.append(self.ramp.apply(x[pos:pos + m]))
                pos += m
                self.hold_remaining -= m
                if self.hold_remaining <= 0:
                    self.stage = "rampup"
                    self._start_ramp(target, sr, self.ramp_up_s)
            elif st == "rampup":
                if self.ramp.remain <= 0:
                    self.stage = "steady"
                    self.ramp.set_immediate(target)
                    continue
                if abs(target - self._ramp_target) > 1e-7:
                    remaining_s = max(1, self.ramp.remain) / float(sr)
                    self._start_ramp(target, sr, remaining_s)
                m = min(remaining, self.ramp.remain)
                parts.append(self.ramp.apply(x[pos:pos + m]))
                pos += m
                if self.ramp.remain <= 0:
                    self.stage = "steady"
                    self.ramp.set_immediate(target)
            elif st == "steady":
                if abs(target - self.ramp.target) > 1e-7 or abs(self.ramp.current - target) > 1e-7:
                    self.ramp.set_immediate(target)
                parts.append(self.ramp.apply(x[pos:pos + remaining]))
                pos = n
            elif st == "fadeout":
                if self.ramp.remain <= 0:
                    self.stage = "idle"
                    break
                m = min(remaining, self.ramp.remain)
                parts.append(self.ramp.apply(x[pos:pos + m]))
                pos += m
                if self.ramp.remain <= 0:
                    self.stage = "idle"
                    self.ramp.reset()
                    break
            else:
                break
        return self._cat(parts)


class DuckGain:
    """Smooth multiplier for ducking the passthrough layer while dubbing plays over music.

    Post-multiplies the RampedLayerGain output, so Start % / Hold / Ramp (s) / Bg tracking stay
    independent. Ducks to duck_gain over attack_s when enabled; releases to 1.0 over release_s.
    """

    def __init__(self, duck_gain: float = MUSIC_DUCK_GAIN, attack_s: float = MUSIC_DUCK_ATTACK_S,
                 release_s: float = MUSIC_DUCK_RELEASE_S, floor: float = 1e-4):
        self.duck_gain = max(0.0, min(1.0, float(duck_gain)))
        self.attack_s = max(0.01, float(attack_s))
        self.release_s = max(0.01, float(release_s))
        self.ramp = ExponentialGainRamp(duration_s=self.release_s, floor=floor)
        self.reset()

    def reset(self):
        self.ramp.set_immediate(1.0)
        self.ducking = False

    def process(self, samples, sr: int, duck: bool):
        """Scale samples by the smooth duck envelope (1.0 <-> duck_gain)."""
        x = np.asarray(samples, dtype=np.float32)
        if len(x) == 0:
            return x
        duck = bool(duck)
        if duck != self.ducking:
            self.ducking = duck
            self.ramp.ramp_to(self.duck_gain if duck else 1.0, int(sr),
                              duration_s=self.attack_s if duck else self.release_s)
        y = self.ramp.apply(x)
        if y is None:
            return x * np.float32(self.duck_gain if duck else 1.0)
        return y


class MusicGateDecision:
    """Window-level hysteresis state machine (pure Python, easy to test)."""

    def __init__(
        self,
        speech_window_frac: float = SPEECH_WINDOW_FRAC,
        music_window_frac: float = MUSIC_WINDOW_FRAC,
        max_speech_frac: float = MUSIC_MAX_SPEECH_FRAC,
        hold_music_frac: float = MUSIC_HOLD_FRAC,
        enter_windows: int = BYPASS_ENTER_WINDOWS,
        speech_exit_windows: int = BYPASS_SPEECH_EXIT_WINDOWS,
        early_speech_exit: bool = False,
    ):
        self.speech_window_frac = float(speech_window_frac)
        self.music_window_frac = float(music_window_frac)
        self.max_speech_frac = float(max_speech_frac)
        self.hold_music_frac = float(hold_music_frac)
        self.enter_windows = int(enter_windows)
        self.speech_exit_windows = int(speech_exit_windows)
        self.early_speech_exit = bool(early_speech_exit)
        self.reset()

    def reset(self):
        self.state = "normal"
        self._music_streak = 0
        self._speech_streak = 0

    def update(self, speech_frac: float, singing_frac: float, music_frac: float) -> dict:
        """Consume one window's frame fractions; return new state + metrics."""
        prev = self.state
        is_speech = speech_frac >= self.speech_window_frac
        is_music = music_frac >= self.music_window_frac and speech_frac <= self.max_speech_frac
        if self.state == "bypass":
            if self.early_speech_exit and is_speech:
                # HarmoChrono mode has a continuous accompaniment bed: sustained speech hands
                # back from the original layer even if music stays loud underneath.
                self._speech_streak += 1
                if self._speech_streak >= self.speech_exit_windows:
                    self.state = "dub"
                    self._speech_streak = 0
            elif music_frac >= self.hold_music_frac:
                # Music remains active: stay bypassed through vocals/singing and isolated
                # speech-head spikes inside music (FireRed fires on some music windows).
                self._speech_streak = 0
            elif is_speech:
                self._speech_streak += 1
                if self._speech_streak >= self.speech_exit_windows:
                    self.state = "dub"
                    self._speech_streak = 0
            else:
                # Music gaps/silence: keep the original-audio layer active; no timeout exit.
                self._speech_streak = 0
        else:
            self._speech_streak = 0
            if is_speech:
                self.state = "dub"
                self._music_streak = 0
            elif is_music:
                self._music_streak += 1
                if self._music_streak >= self.enter_windows:
                    self.state = "bypass"
                    self._music_streak = 0
            else:
                self._music_streak = 0
                if self.state == "dub":
                    self.state = "normal"
        return {
            "state": self.state,
            "prev_state": prev,
            "changed": self.state != prev,
            "speech_frac": round(float(speech_frac), 4),
            "singing_frac": round(float(singing_frac), 4),
            "music_frac": round(float(music_frac), 4),
            "is_speech": bool(is_speech),
            "is_music": bool(is_music),
        }


class FramePublisher:
    """Selects only the newly arrived 10 ms frame predictions from each rolling window."""

    def __init__(self):
        self.published_end = 0

    def reset(self):
        self.published_end = 0

    def select(self, window_start: int, nframes: int):
        j0 = max(0, int(math.ceil((self.published_end - int(window_start)) / float(FRAME_SHIFT))))
        if j0 >= int(nframes):
            return None
        self.published_end = int(window_start) + int(nframes) * FRAME_SHIFT
        return j0


class WindowMusicGate:
    """FireRedVAD AED analyzer for a single 1.5 s window (16 kHz normalized mono float input)."""

    def __init__(self, model_path, cmvn_path, threads: int = 1, decision: MusicGateDecision | None = None):
        import onnxruntime as ort
        model_path = Path(model_path)
        cmvn_path = Path(cmvn_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"FireRedVAD model missing: {model_path}")
        if not cmvn_path.is_file():
            raise FileNotFoundError(f"FireRedVAD CMVN missing: {cmvn_path}")
        self.means, self.istd = load_cmvn_ark(cmvn_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self.decision = decision or MusicGateDecision()

    @property
    def state(self) -> str:
        return self.decision.state

    def reset(self):
        self.decision.reset()

    def infer_window(self, samples):
        """Return FireRed per-10 ms frame probabilities (frames x 3) or None when too short."""
        x = np.asarray(samples).reshape(-1)
        if x.dtype == np.int16:
            ii = x
        else:
            ii = np.clip(np.round(x.astype(np.float32) * 32768.0), -32768, 32767).astype(np.int16)
        feat = kaldi_fbank_int16(ii, self.means, self.istd)
        if feat.shape[0] < 5:
            return None
        return self._sess.run(None, {self._input: feat[None].astype(np.float32)})[0][0]

    def result_from_probs(self, probs) -> dict:
        speech_frac = float((probs[:, 0] >= SPEECH_FRAME_THR).mean())
        singing_frac = float((probs[:, 1] >= SINGING_FRAME_THR).mean())
        music_frac = float((probs[:, 2] >= MUSIC_FRAME_THR).mean())
        return self.decision.update(speech_frac, singing_frac, music_frac)

    def evaluate_window(self, samples) -> dict:
        """Analyze one window of 16 kHz mono audio (normalized float [-1,1] or int16) and advance state."""
        probs = self.infer_window(samples)
        if probs is None:
            d = self.decision
            return {
                "state": d.state, "prev_state": d.state, "changed": False,
                "speech_frac": 0.0, "singing_frac": 0.0, "music_frac": 0.0,
                "is_speech": False, "is_music": False,
            }
        return self.result_from_probs(probs)


class MusicGateStream:
    """Feeds arbitrary blocked 16 kHz mono samples and emits one decision every hop after W seconds.

    When the gate has frame-level inference (`infer_window` + `result_from_probs`), each new
    10 ms-frame prediction is forwarded to `frame_cb(abs_start_sample, probs_block)` using the
    optional `abs_end` absolute capture-sample index for the fed block.
    """

    def __init__(self, gate: WindowMusicGate, window_s: float = DEFAULT_WINDOW_S, hop_s: float = DEFAULT_HOP_S,
                 analyze_decision: bool = True):
        self.gate = gate
        self.analyze_decision = bool(analyze_decision)
        self.win_n = int(round(window_s * SAMPLE_RATE))
        self.hop_n = int(round(hop_s * SAMPLE_RATE))
        self._frames = FramePublisher()
        self.reset()

    def reset(self):
        if self.analyze_decision:
            self.gate.reset()
        self._hist = np.zeros(0, dtype=np.float32)
        self._hist_base = 0
        self._recv = 0
        self._next_eval_at = self.win_n
        self._frames.reset()

    def feed(self, samples, frame_cb=None, abs_end=None) -> list[dict]:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return []
        recv_before = self._recv
        chunk_abs_start = (int(abs_end) - len(x)) if abs_end is not None else None
        self._recv += len(x)
        self._hist = np.concatenate([self._hist, x]) if len(self._hist) else x.copy()
        results = []
        can_frames = hasattr(self.gate, "infer_window") and hasattr(self.gate, "result_from_probs")
        while self._recv >= self._next_eval_at:
            end = self._next_eval_at
            start = end - self.win_n
            i0 = start - self._hist_base
            i1 = end - self._hist_base
            if i0 < 0 or i1 > len(self._hist):
                break
            win = self._hist[i0:i1]
            res = None
            if can_frames:
                probs = self.gate.infer_window(win)
                if probs is not None:
                    if self.analyze_decision:
                        res = self.gate.result_from_probs(probs)
                    else:
                        sf = float((probs[:, 0] >= SPEECH_FRAME_THR).mean())
                        sg = float((probs[:, 1] >= SINGING_FRAME_THR).mean())
                        mu = float((probs[:, 2] >= MUSIC_FRAME_THR).mean())
                        st = getattr(self.gate, "state", "off")
                        res = {"state": st, "prev_state": st, "changed": False,
                               "speech_frac": sf, "singing_frac": sg, "music_frac": mu,
                               "is_speech": sf >= SPEECH_WINDOW_FRAC,
                               "is_music": mu >= MUSIC_WINDOW_FRAC and sf <= MUSIC_MAX_SPEECH_FRAC}
                    if frame_cb is not None and getattr(probs, "ndim", 1) == 2:
                        try:
                            j0 = self._frames.select(start, int(probs.shape[0]))
                            if j0 is not None:
                                abs0 = None
                                if chunk_abs_start is not None:
                                    local = start + j0 * FRAME_SHIFT
                                    abs0 = chunk_abs_start + (local - recv_before)
                                frame_cb(abs0, probs[j0:])
                        except Exception:
                            pass
                elif self.analyze_decision:
                    res = self.gate.evaluate_window(win)
            else:
                res = self.gate.evaluate_window(win)
            if res is not None:
                results.append(res)
            self._next_eval_at += self.hop_n
        keep_from = max(0, self._next_eval_at - self.win_n)
        if keep_from > self._hist_base:
            drop = keep_from - self._hist_base
            if drop > 0:
                self._hist = self._hist[drop:]
                self._hist_base = keep_from
        return results
