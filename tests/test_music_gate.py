import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from music_gate import (  # noqa: E402
    ExponentialGainRamp, RampedLayerGain, DuckGain, MusicGateDecision, MusicGateStream,
    FramePublisher, kaldi_fbank_int16, DEFAULT_WINDOW_S, DEFAULT_HOP_S, MUSIC_MAX_SPEECH_FRAC,
    BYPASS_ENTER_WINDOWS, MUSIC_DUCK_GAIN,
)


class _FakeGate:
    def __init__(self):
        self.windows = []
        self.state = "normal"

    def reset(self):
        self.state = "normal"

    def evaluate_window(self, win):
        self.windows.append((len(win), float(win[0]) if len(win) else 0.0))
        return {"state": self.state, "prev_state": self.state, "changed": False}


class MusicRampRelativeStartTests(unittest.TestCase):
    def test_start_percent_is_relative_to_bg_target(self):
        from music_gate import relative_start_gain
        self.assertAlmostEqual(relative_start_gain(0.40, 10), 0.04)
        self.assertAlmostEqual(relative_start_gain(0.40, 100), 0.40)
        self.assertAlmostEqual(relative_start_gain(0.10, 5), 0.005)
        self.assertAlmostEqual(relative_start_gain(0.10, 100), 0.10)
        self.assertAlmostEqual(relative_start_gain(0.50, 150), 0.50)
        self.assertAlmostEqual(relative_start_gain(0.50, -5), 0.0)

    def test_ramp_up_from_relative_start_to_full_bg(self):
        from music_gate import RampedLayerGain, relative_start_gain
        g = RampedLayerGain(fade_out_s=0.5, fade_in_s=0.08, ramp_up_s=2.0)
        sr = 48000
        target = 0.40
        start = relative_start_gain(target, 10)
        x = np.ones((480, 2), dtype=np.float32) * 0.5
        y = g.process(x, sr, True, target, True, start, 0.5)
        self.assertIsNotNone(y)
        # Finish the 80 ms fade-in -> hold stage at relative start 0.04 (10% of 40%).
        for _ in range(100):
            if g.stage == "hold":
                break
            g.process(x, sr, True, target, True, start, 0.5)
        self.assertEqual(g.stage, "hold")
        self.assertAlmostEqual(g.ramp.current, 0.04, places=4)
        # Finish the 0.5 s hold -> ramp-up stage; level still ~0.04 at handoff.
        for _ in range(100):
            if g.stage != "hold":
                break
            g.process(x, sr, True, target, True, start, 0.5)
        self.assertEqual(g.stage, "rampup")
        self.assertAlmostEqual(g.ramp.current, 0.04, places=3)
        # Finish the 2 s ramp -> steady at 100% of Bg target (0.40).
        for _ in range(300):
            if g.stage == "steady":
                break
            g.process(x, sr, True, target, True, start, 0.5)
        self.assertEqual(g.stage, "steady")
        self.assertAlmostEqual(g.ramp.current, target, places=3)


class HarmoChronoGateTests(unittest.TestCase):
    def test_early_speech_exit_default_holds_through_music(self):
        d = MusicGateDecision()
        for _ in range(5):
            r = d.update(0.0, 0.0, 0.9)
        self.assertEqual(r["state"], "bypass")
        for _ in range(8):
            r = d.update(0.8, 0.0, 0.9)   # loud music + speech: Demucs policy holds layer
        self.assertEqual(r["state"], "bypass")

    def test_speech_exit_windows_10_bridges_short_music_drop(self):
        d = MusicGateDecision(early_speech_exit=False, speech_exit_windows=10)
        for _ in range(5):
            r = d.update(0.0, 0.5, 1.0)
        self.assertEqual(r["state"], "bypass")
        for _ in range(7):
            r = d.update(0.8, 0.0, 0.3)   # ~1.75 s music dip: 6-window default would exit, 10 holds
            self.assertEqual(r["state"], "bypass")
        r = d.update(0.8, 0.0, 0.3)
        r = d.update(0.8, 0.0, 0.3)
        r = d.update(0.8, 0.0, 0.3)       # 10th window (~2.5 s): exits to dub
        self.assertEqual(r["state"], "dub")

    def test_early_speech_exit_harmochrono_mode_hands_back_to_bed(self):
        d = MusicGateDecision(early_speech_exit=True)
        for _ in range(5):
            r = d.update(0.0, 0.0, 0.9)
        self.assertEqual(r["state"], "bypass")
        for _ in range(5):
            r = d.update(0.8, 0.0, 0.9)
            self.assertEqual(r["state"], "bypass")
        r = d.update(0.8, 0.0, 0.9)
        self.assertEqual(r["state"], "dub")

    def test_early_speech_exit_ignores_singing(self):
        d = MusicGateDecision(early_speech_exit=True)
        for _ in range(5):
            r = d.update(0.0, 0.9, 0.9)
        self.assertEqual(r["state"], "bypass")
        # singing alone (speech_frac below speech window threshold) keeps original layer
        for _ in range(8):
            r = d.update(0.0, 0.9, 0.9)
        self.assertEqual(r["state"], "bypass")


class MusicGateTests(unittest.TestCase):
    def test_music_hysteresis_and_sustained_speech_exit(self):
        d = MusicGateDecision()
        self.assertEqual(MUSIC_MAX_SPEECH_FRAC, 0.03)
        self.assertEqual(BYPASS_ENTER_WINDOWS, 5)
        for _ in range(4):
            self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "normal")
        r = d.update(0.0, 0.0, 1.0)
        self.assertEqual(r["state"], "bypass")
        self.assertTrue(r["changed"])
        # music/vocal holds bypass even with singing present
        self.assertEqual(d.update(0.0, 0.85, 0.95)["state"], "bypass")
        # isolated speech-head spikes inside active music do NOT exit bypass
        self.assertEqual(d.update(0.30, 0.0, 1.0)["state"], "bypass")
        self.assertEqual(d.update(0.30, 0.0, 0.95)["state"], "bypass")
        # once music drops below 0.50, sustained speech exits after 6 windows (~1.5 s)
        for _ in range(5):
            self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "bypass")
        self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "dub")
        # re-entry requires 5 consecutive music windows
        for _ in range(4):
            self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "dub")
        self.assertEqual(d.update(0.0, 0.0, 1.0)["state"], "bypass")
        # brief music dips/silence do NOT exit bypass (no timeout flapping)
        for _ in range(10):
            self.assertEqual(d.update(0.0, 0.0, 0.30)["state"], "bypass")
            self.assertEqual(d.update(0.0, 0.0, 0.0)["state"], "bypass")
        # a brief speech streak is not enough; a neutral/music window resets it
        self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "bypass")
        self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "bypass")
        self.assertEqual(d.update(0.0, 0.0, 0.0)["state"], "bypass")  # resets streak
        for _ in range(5):
            self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "bypass")
        self.assertEqual(d.update(0.30, 0.0, 0.30)["state"], "dub")

    def test_mixed_speech_windows_do_not_enter_bypass(self):
        d = MusicGateDecision()
        for _ in range(5):
            d.update(0.05, 0.0, 1.0)   # >3% speech -> not clear music
        self.assertEqual(d.state, "normal")
        for _ in range(5):
            d.update(0.50, 0.0, 0.0)   # speech
        self.assertEqual(d.state, "dub")
        d2 = MusicGateDecision()
        for _ in range(4):
            self.assertEqual(d2.update(0.03, 0.0, 0.8)["state"], "normal")
        self.assertEqual(d2.update(0.03, 0.0, 0.8)["state"], "bypass")

    def test_stream_cadence_and_arbitrary_block_sizes(self):
        gate = _FakeGate()
        stream = MusicGateStream(gate, window_s=DEFAULT_WINDOW_S, hop_s=DEFAULT_HOP_S)
        sr = 16000
        self.assertEqual(stream.feed(np.zeros(16000, dtype=np.float32)), [])  # 1.0s < 1.5s
        # remaining 1.6s in one block -> evaluations at 1.5,1.75,2.0,2.25,2.5s = 5
        r = stream.feed(np.full(int(1.6 * sr), 0.25, dtype=np.float32))
        self.assertEqual(len(r), 5)
        self.assertEqual([w[0] for w in gate.windows], [int(1.5 * sr)] * 5)
        self.assertAlmostEqual(gate.windows[-1][1], 0.25, places=6)
        self.assertEqual(len(stream.feed(np.zeros(2399, dtype=np.float32))), 0)
        self.assertEqual(len(stream.feed(np.zeros(1, dtype=np.float32))), 1)  # 2.75s boundary reached

    def test_exponential_gain_ramp_from_start(self):
        ramp = ExponentialGainRamp(0.5, floor=1e-4)
        sr = 100  # 0.5 s = 50 samples
        ramp.ramp_to(1.0, sr)
        y = ramp.apply(np.ones((25, 1), dtype=np.float32))
        self.assertIsNotNone(y)
        g1 = y[:, 0].astype(np.float64)
        # exponential from the first sample: constant ratio per sample, starts near floor
        ratios = g1[1:] / g1[:-1]
        np.testing.assert_allclose(ratios, ratios[0], rtol=1e-4)
        self.assertGreater(g1[0], ramp.floor)
        self.assertLess(g1[0], 0.01)
        y2 = ramp.apply(np.ones((25, 1), dtype=np.float32))
        self.assertAlmostEqual(float(y2[-1, 0]), 1.0, places=3)
        y3 = ramp.apply(np.ones((5, 1), dtype=np.float32))
        np.testing.assert_allclose(y3, 1.0, atol=1e-5)
        # exponential fade-out reaches the floor then becomes silent
        ramp.ramp_to(0.0, sr)
        y4 = ramp.apply(np.ones((50, 1), dtype=np.float32))
        g4 = y4[:, 0].astype(np.float64)
        ratios = g4[1:] / g4[:-1]
        np.testing.assert_allclose(ratios, ratios[0], rtol=1e-4)
        self.assertAlmostEqual(float(g4[-1]), ramp.floor, places=6)
        self.assertIsNone(ramp.apply(np.ones((5, 1), dtype=np.float32)))
        # live Bg changes jump immediately while active
        ramp.set_immediate(0.35)
        y5 = ramp.apply(np.ones((3, 1), dtype=np.float32))
        np.testing.assert_allclose(y5, 0.35, atol=1e-5)

    def test_ramped_layer_gain_fadein_hold_ramp_and_fadeout(self):
        env = RampedLayerGain(fade_out_s=0.5, fade_in_s=0.08, ramp_up_s=1.0)
        sr = 100  # 10 ms per sample: 8 fade-in, 100 hold (1 s), 100 ramp (1 s), 50 fade-out
        ones = lambda n: np.ones((n, 1), dtype=np.float32)
        # brief exponential fade-in to absolute start 15%
        y = env.process(ones(8), sr, True, 0.50, True, 0.15, 1.0)
        self.assertEqual(env.stage, "hold")
        self.assertAlmostEqual(float(y[-1, 0]), 0.15, places=4)
        g = y[:, 0].astype(np.float64)
        np.testing.assert_allclose(g[1:] / g[:-1], (g[1] / g[0]), rtol=1e-3)
        # hold at 15% for 1 s
        y = env.process(ones(100), sr, True, 0.50, True, 0.15, 1.0)
        np.testing.assert_allclose(y, 0.15, atol=1e-5)
        self.assertEqual(env.stage, "rampup")
        # 1 s exponential curved ramp to 100% of Bg (0.50)
        y = env.process(ones(100), sr, True, 0.50, True, 0.15, 1.0)
        g = y[:, 0].astype(np.float64)
        self.assertAlmostEqual(float(g[-1]), 0.50, places=4)
        self.assertEqual(env.stage, "steady")
        np.testing.assert_allclose(g[1:] / g[:-1], (g[1] / g[0]), rtol=1e-3)
        # live Bg change after ramp applies immediately
        y = env.process(ones(10), sr, True, 0.35, True, 0.15, 1.0)
        np.testing.assert_allclose(y, 0.35, atol=1e-5)
        # exit: 0.5 s exponential fade-out, then silent
        y = env.process(ones(50), sr, False, 0.0, True, 0.15, 1.0)
        self.assertAlmostEqual(float(y[-1, 0]), env.ramp.floor, places=6)
        self.assertIsNone(env.process(ones(5), sr, False, 0.0, True, 0.15, 1.0))

    def test_ramped_layer_gain_custom_ramp_seconds(self):
        env = RampedLayerGain(fade_out_s=0.5, fade_in_s=0.01, ramp_up_s=1.0)
        env.ramp_up_s = 2.0
        sr = 100  # 10 ms/sample: 1 fade-in, 0 hold, 200 ramp
        ones = lambda n: np.ones((n, 1), dtype=np.float32)
        env.process(ones(1), sr, True, 1.0, True, 0.5, 0.0)
        env.process(ones(100), sr, True, 1.0, True, 0.5, 0.0)
        self.assertEqual(env.stage, "rampup")      # half-way through a 2 s ramp
        y = env.process(ones(100), sr, True, 1.0, True, 0.5, 0.0)
        self.assertAlmostEqual(float(y[-1, 0]), 1.0, places=4)
        self.assertEqual(env.stage, "steady")

    def test_ramped_layer_gain_default_hold_and_disabled_behavior(self):
        env = RampedLayerGain()
        sr = 100
        # ramp disabled: normal 0.5 s (50-sample) exponential fade-in to target
        y = env.process(np.ones((50, 1), dtype=np.float32), sr, True, 0.50, False, 0.15, 8.0)
        self.assertAlmostEqual(float(y[-1, 0]), 0.50, places=4)
        self.assertEqual(env.stage, "steady")

    def test_duck_gain_smooth_attack_and_release(self):
        self.assertEqual(MUSIC_DUCK_GAIN, 0.25)
        d = DuckGain()
        sr = 100  # 10 ms/sample: 0.2 s attack = 20 samples, 0.6 s release = 60
        ones = lambda n: np.ones((n, 1), dtype=np.float32)
        y = d.process(ones(20), sr, True)
        self.assertAlmostEqual(float(y[-1, 0]), 0.25, places=4)
        self.assertTrue(d.ducking)
        y2 = d.process(ones(5), sr, True)
        np.testing.assert_allclose(y2, 0.25, atol=1e-5)
        y3 = d.process(ones(60), sr, False)
        self.assertAlmostEqual(float(y3[-1, 0]), 1.0, places=4)
        self.assertFalse(d.ducking)

    def test_frame_publisher_deduplicates_rolling_windows(self):
        fp = FramePublisher()
        # 1.5 s window has 148 frames of 10 ms.
        self.assertEqual(fp.select(0, 148), 0)
        self.assertEqual(fp.published_end, 148 * 160)
        # Next 0.25 s hop window starts at 4000: only the 25 new frames remain.
        j0 = fp.select(4000, 148)
        self.assertEqual(j0, 123)
        self.assertEqual(fp.published_end, 4000 + 148 * 160)
        self.assertIsNone(fp.select(4000, 148))     # no new frames in a repeat eval
        fps = FramePublisher()
        self.assertEqual(fps.select(8000, 148), 0)

    def test_stream_publishes_absolute_frame_timeline(self):
        class _FrameGate:
            def __init__(self):
                self.callbacks = []
                self.windows = []

            def reset(self):
                pass

            def infer_window(self, win):
                self.windows.append(len(win))
                probs = np.zeros((148, 3), dtype=np.float32)
                probs[:, 0] = 0.9
                probs[:, 1] = 0.1
                probs[:, 2] = 0.1
                return probs

            def result_from_probs(self, probs):
                return {"state": "normal", "prev_state": "normal", "changed": False,
                        "speech_frac": 1.0, "singing_frac": 0.0, "music_frac": 0.0,
                        "is_speech": True, "is_music": False}

            def evaluate_window(self, win):
                raise AssertionError("frame-capable gate should use infer_window")

        sr = 16000
        gate = _FrameGate()
        stream = MusicGateStream(gate, window_s=DEFAULT_WINDOW_S, hop_s=DEFAULT_HOP_S)
        calls = []

        def cb(abs0, probs):
            calls.append((abs0, probs.shape[0], float(probs[0, 0])))

        # Feed 1.0 s then 1.6 s tagged with absolute end 41600.
        self.assertEqual(stream.feed(np.zeros(16000, dtype=np.float32), frame_cb=cb, abs_end=16000), [])
        res = stream.feed(np.full(25600, 0.25, dtype=np.float32), frame_cb=cb, abs_end=41600)
        self.assertEqual(len(res), 5)
        self.assertEqual([c[1] for c in calls], [148, 25, 25, 25, 25])
        self.assertEqual(calls[0][0], 0)
        self.assertEqual([c[0] for c in calls[1:]], [23680, 27680, 31680, 35680])
        self.assertTrue(all(abs(c[2] - 0.9) < 1e-6 for c in calls))
        self.assertEqual(len(gate.windows), 5)

    def test_fbank_shape_and_determinism(self):
        audio = (np.sin(np.arange(8000) * 0.05) * 16000).astype(np.int16)
        means = np.zeros(80, dtype=np.float32)
        istd = np.ones(80, dtype=np.float32)
        f1 = kaldi_fbank_int16(audio, means, istd)
        f2 = kaldi_fbank_int16(audio, means, istd)
        self.assertEqual(f1.shape, (1 + (8000 - 400) // 160, 80))
        self.assertTrue(np.isfinite(f1).all())
        np.testing.assert_array_equal(f1, f2)
        self.assertEqual(kaldi_fbank_int16(np.zeros(100, dtype=np.int16), means, istd).shape, (0, 80))


if __name__ == "__main__":
    unittest.main()
