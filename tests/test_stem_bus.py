import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stem_bus import (  # noqa: E402
    HOP, SAMPLE_RATE, StereoRing, StemBus, StemMixer, calibrate_delay, estimate_delay_samples,
    measure_separator_delay, start_live_stem_bus,
)


class _DelaySep:
    """Fake separator that returns stems delayed by `delay_frames` (sample-accurate)."""

    def __init__(self, delay_frames=0, vocal_gain=0.25, acc_gain=0.75):
        self.delay_frames = int(delay_frames)
        self.vocal_gain = float(vocal_gain)
        self.acc_gain = float(acc_gain)
        self.calls = 0
        self.resets = 0
        self._hist = np.zeros((0, 2), dtype=np.float32)

    def reset(self):
        self.resets += 1
        self._hist = np.zeros((0, 2), dtype=np.float32)

    def step_10ms(self, frame):
        self.calls += 1
        x = np.asarray(frame, dtype=np.float32).reshape(-1, 2)
        self._hist = np.concatenate([self._hist, x], axis=0)
        end = len(self._hist) - self.delay_frames
        start = end - HOP
        out = np.zeros((HOP, 2), dtype=np.float32)
        if start >= 0:
            out[:] = self._hist[start:end]
        elif end > 0:
            k = -start
            out[k:] = self._hist[0:end]
        return out * self.vocal_gain, out * self.acc_gain


def _source(n=52800, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    left = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(n)).astype(np.float32)
    right = (0.25 * np.sin(2 * np.pi * 330 * t + 0.4) + 0.05 * rng.standard_normal(n)).astype(np.float32)
    return np.stack([left, right], axis=1).astype(np.float32)


def _feed_blocks(bus, x, sizes, pump_every=10, start=0):
    pos = start
    end = start + len(x)
    i = 0
    blocks = 0
    while pos < end:
        n = min(sizes[i % len(sizes)], end - pos)
        bus.feed_capture(pos, x[pos - start:pos - start + n])
        pos += n
        i += 1
        blocks += 1
        if pump_every and blocks % pump_every == 0 and not bus.threaded:
            bus.pump()
    if not bus.threaded:
        bus.pump()


class StemBusTests(unittest.TestCase):
    def test_aligned_rings_and_mixer_with_arbitrary_blocks(self):
        sep = _DelaySep(delay_frames=960)
        bus = StemBus(sep, delay_frames=960, capacity_frames=48000 * 2, threaded=False)
        src = _source()
        sizes = [123, 777, 480, 1601, 240, 3200, 17, 1000]
        _feed_blocks(bus, src, sizes, pump_every=10)
        # Every processed stem sample aligns with the same source moment.
        n_mix = 48000
        cursor = 0
        mixer = StemMixer(bus, start_frame=0)
        acc_blocks = []
        for n in [257, 333, 480, 128, 511]:
            while cursor < n_mix:
                take = min(n, n_mix - cursor)
                y = mixer.render(take, accompaniment_gain=1.0)
                expected = src[cursor:cursor + take] * 0.75
                np.testing.assert_allclose(y, expected, atol=1e-6)
                cursor += take
                acc_blocks.append(take)
                if cursor >= n_mix:
                    break
        self.assertEqual(mixer.underruns, 0)
        self.assertGreater(mixer.blocks, 0)

    def test_crossfade_original_and_accompaniment_zero_misalignment(self):
        sep = _DelaySep(delay_frames=1440)
        bus = StemBus(sep, delay_frames=1440, capacity_frames=48000 * 2)
        src = _source(60000)
        _feed_blocks(bus, src, [480, 913, 205], pump_every=5)
        mixer = StemMixer(bus, 0)
        cursor = 0
        for n in [160, 480, 333, 777]:
            out = mixer.render(n, original_gain=0.5, accompaniment_gain=0.5)
            expected = src[cursor:cursor + n] * (0.5 + 0.5 * 0.75)
            np.testing.assert_allclose(out, expected, atol=1e-6)
            cursor += n
        self.assertEqual(mixer.underruns, 0)

    def test_scene_gain_changes_do_not_reset_splitter(self):
        sep = _DelaySep(delay_frames=480)
        bus = StemBus(sep, delay_frames=480, capacity_frames=48000 * 2)
        src = _source(24000)
        _feed_blocks(bus, src, [480], pump_every=4)
        base_resets = sep.resets
        base_bus_resets = bus.stats["separator_resets"]
        mixer = StemMixer(bus, 0)
        for gains in [(1.0, 0.0), (0.0, 1.0), (0.4, 0.6), (0.0, 0.0), (0.25, 0.25)]:
            mixer.render(480, original_gain=gains[0], accompaniment_gain=gains[1])
        # Mixed scene transitions while more audio flows still never reset the separator.
        _feed_blocks(bus, _source(4800, seed=5), [480], pump_every=1, start=24000)
        self.assertEqual(sep.resets, base_resets)
        self.assertEqual(bus.stats["separator_resets"], base_bus_resets)
        self.assertEqual(bus.stats["discontinuities"], 0)

    def test_ring_wrap_keeps_latest_timestamped_samples(self):
        sep = _DelaySep(delay_frames=480)
        cap = 6000
        bus = StemBus(sep, delay_frames=480, capacity_frames=cap)
        src = _source(cap * 2 + 2400, seed=11)
        _feed_blocks(bus, src, [480, 333, 1200], pump_every=3)
        # Old indices were overwritten; newest indices remain valid and aligned.
        newest = bus.original.newest_end
        start = newest - 3000
        mixer = StemMixer(bus, start_frame=start)
        out = mixer.render(480, accompaniment_gain=1.0)
        np.testing.assert_allclose(out, src[start:start + 480] * 0.75, atol=1e-6)
        self.assertEqual(mixer.underruns, 0)
        # Reading wrapped range in two chunks across the ring boundary stays aligned.
        out2 = mixer.render(480, original_gain=1.0)
        np.testing.assert_allclose(out2, src[start + 480:start + 960], atol=1e-6)

    def test_underrun_never_replays_stale_audio_and_jumps_safe(self):
        cap = 1600
        bus = StemBus(separator=None, capacity_frames=cap)
        bus.feed_capture(0, np.full((cap, 2), 0.5, dtype=np.float32))
        bus.feed_capture(cap, np.full((cap, 2), 0.75, dtype=np.float32))
        mixer = StemMixer(bus, 0)      # old 0..1599 overwritten by 1600..3199
        out = mixer.render(400, original_gain=1.0)
        self.assertEqual(mixer.underruns, 1)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)   # never emits stale 0.5
        self.assertGreaterEqual(mixer.cursor, 2800)
        out2 = mixer.render(400, original_gain=1.0)
        self.assertEqual(mixer.underruns, 1)
        np.testing.assert_allclose(out2, np.full((400, 2), 0.75, dtype=np.float32), atol=1e-6)

    def test_missing_future_block_fades_and_counts_underrun(self):
        bus = StemBus(separator=None, capacity_frames=48000)
        bus.feed_capture(0, np.full((480, 2), 0.5, dtype=np.float32))
        mixer = StemMixer(bus, 0)
        out = mixer.render(480, original_gain=1.0)
        np.testing.assert_allclose(out, 0.5, atol=1e-6)
        out2 = mixer.render(480, original_gain=1.0)
        self.assertEqual(mixer.underruns, 1)
        self.assertEqual(mixer.underrun_frames, 480)
        # Fade from previous boundary to silence, not a repeated stale block.
        self.assertLessEqual(float(np.max(np.abs(out2))), 0.5 + 1e-6)
        self.assertAlmostEqual(float(out2[-1, 0]), 0.0, places=6)
        self.assertLess(abs(float(out2[240, 0])) - 0.5, -0.1)

    def test_mixer_needs_only_requested_streams(self):
        sep = _DelaySep(delay_frames=480)
        bus = StemBus(sep, delay_frames=480, capacity_frames=48000)
        src = _source(9600)
        _feed_blocks(bus, src, [480], pump_every=2)
        # Original ring is available immediately even before stems are processed.
        bus2 = StemBus(_DelaySep(delay_frames=480), delay_frames=480, capacity_frames=48000)
        bus2.feed_capture(0, src[:4800])
        mixer = StemMixer(bus2, 0)
        out = mixer.render(480, original_gain=0.5)
        np.testing.assert_allclose(out, src[:480] * 0.5, atol=1e-6)
        self.assertEqual(mixer.underruns, 0)
        # Accompaniment not yet processed -> clean underrun/fade, no exception.
        mixer2 = StemMixer(bus2, 480)
        _ = mixer2.render(480, accompaniment_gain=1.0)
        self.assertGreaterEqual(mixer2.underruns, 1)

    def test_threaded_worker_continuously_separates(self):
        sep = _DelaySep(delay_frames=480)
        bus = StemBus(sep, delay_frames=480, capacity_frames=48000, threaded=True,
                      max_queue_blocks=256)
        bus.start()
        try:
            src = _source(48000)
            for pos in range(0, len(src), 480):
                bus.feed_capture(pos, src[pos:pos + 480])
            deadline = time.time() + 3.0
            while time.time() < deadline and bus.stats["hops"] < 100:
                time.sleep(0.01)
            st = bus.stats
            self.assertGreaterEqual(st["hops"], 100)
            self.assertEqual(st["discontinuities"], 0)
            self.assertEqual(sep.resets, 1)
            mixer = StemMixer(bus, 0)
            out = mixer.render(480, accompaniment_gain=1.0)
            np.testing.assert_allclose(out, src[:480] * 0.75, atol=1e-6)
        finally:
            bus.stop(timeout=1.0)

    def test_delay_estimator_synthetic_sample_accuracy(self):
        rng = np.random.default_rng(3)
        n = 48000
        x = rng.standard_normal((n, 2)).astype(np.float32) * 0.1
        for d in [0, 480, 2530, 4321]:
            y = np.zeros_like(x)
            if d == 0:
                y[:] = x
            else:
                y[d:] = x[:n - d]
            vocals = y * 0.25
            acc = y * 0.75
            res = calibrate_delay(x, vocals, acc, max_lag_frames=9600)
            self.assertLessEqual(abs(res["lag_samples"] - d), 1)
            self.assertGreater(res["score"], 0.9)
        self.assertEqual(estimate_delay_samples(np.zeros((1000, 2)), np.zeros((1000, 2)))["score"], 0.0)

    def test_stereo_ring_invalidates_overwritten_slots(self):
        ring = StereoRing(capacity_frames=32)
        ring.write(0, np.ones((32, 2), dtype=np.float32))
        _, valid = ring.read(0, 32)
        self.assertTrue(bool(valid.all()))
        ring.write(32, np.full((32, 2), 2.0, dtype=np.float32))
        data, valid2 = ring.read(0, 32)
        self.assertFalse(bool(valid2.any()))     # slots overwritten; no stale ids
        data2, valid3 = ring.read(32, 32)
        self.assertTrue(bool(valid3.all()))
        np.testing.assert_allclose(data2, 2.0)

    def test_per_frame_gain_envelopes_align_original_and_accompaniment(self):
        sep = _DelaySep(delay_frames=480)
        bus = StemBus(sep, delay_frames=480, capacity_frames=48000)
        src = _source(24000)
        _feed_blocks(bus, src, [480], pump_every=4)
        mixer = StemMixer(bus, 0)
        n = 480
        fade = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
        out = mixer.render(n, original_gain=fade, accompaniment_gain=(1.0 - fade))
        expected = src[:n] * (fade + (1.0 - fade) * 0.75)
        np.testing.assert_allclose(out, expected, atol=1e-6)
        # Per-frame gain broadcast over 2 channels plus scalar mix works too.
        fade2 = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out2 = mixer.render(n, original_gain=fade2, accompaniment_gain=0.5)
        expected2 = src[n:2 * n] * (fade2[:, None] + 0.5 * 0.75)
        np.testing.assert_allclose(out2, expected2, atol=1e-6)
        self.assertEqual(mixer.underruns, 0)

    def test_measure_separator_delay_and_live_bus_calibration(self):
        sep = _DelaySep(delay_frames=2528)
        src = _source(48000)
        res = measure_separator_delay(sep, src, max_lag_frames=9600)
        self.assertLessEqual(abs(res["lag_samples"] - 2528), 1)
        self.assertTrue(res["used_calibration"])
        self.assertEqual(res["hops"], len(src) // HOP)
        self.assertEqual(sep.resets, 2)          # reset before and after measurement
        bus, mixer, info = start_live_stem_bus(
            sep, src, fallback_delay_frames=2528, capacity_frames=48000,
            max_lag_frames=9600)
        try:
            self.assertLessEqual(abs(info["delay_frames"] - 2528), 1)
            self.assertTrue(info["used_calibration"])
            self.assertGreaterEqual(sep.resets, 5)   # two measure reset pairs + StemBus startup
        finally:
            bus.stop(timeout=1.0)
        # Replay with the measured delay on a synchronous bus: index 0 is source time 0.
        sep2 = _DelaySep(delay_frames=2528)
        sync_bus = StemBus(sep2, delay_frames=info["delay_frames"], capacity_frames=48000)
        _feed_blocks(sync_bus, src, [480], pump_every=8)
        sync_mixer = StemMixer(sync_bus, 0)
        out = sync_mixer.render(480, accompaniment_gain=1.0)
        self.assertEqual(sync_mixer.underruns, 0)
        np.testing.assert_allclose(out, src[:480] * 0.75, atol=0.1)

    def test_live_bus_falls_back_to_nominal_delay_on_silence(self):
        class _NomSep(_DelaySep):
            algorithmic_delay_samples = 2528

        sep = _NomSep(delay_frames=2528)
        bus, mixer, info = start_live_stem_bus(
            sep, np.zeros((48000, 2), dtype=np.float32), fallback_delay_frames=2528,
            capacity_frames=48000)
        try:
            self.assertFalse(info["used_calibration"])
            self.assertEqual(info["delay_frames"], 2528)
            self.assertEqual(info["nominal_delay_frames"], 2528)
        finally:
            bus.stop(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
