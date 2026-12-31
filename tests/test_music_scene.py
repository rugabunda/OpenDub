import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from music_scene import MusicSceneRouter  # noqa: E402


def _step(r, t, voc=-24.0, acc=-28.0, speech=0.0, singing=0.0, music=0.0, dt=0.25):
    return r.update(t, voc, acc, speech, singing, music, dt=dt)


class MusicSceneTests(unittest.TestCase):
    def test_phone_or_no_music_stays_speech_only(self):
        r = MusicSceneRouter()
        for i in range(12):
            d = _step(r, i * 0.25, voc=-24, acc=-92, speech=0.9, singing=0.0, music=0.0)
        self.assertEqual(d.scene, "speech_only")
        self.assertFalse(d.music_bed)
        self.assertFalse(d.performance_evidence)

    def test_speech_over_music_uses_music_bed_without_performance(self):
        r = MusicSceneRouter()
        d = None
        for i in range(12):
            d = _step(r, i * 0.25, voc=-22, acc=-28, speech=0.75, singing=0.0, music=0.9)
        self.assertEqual(d.scene, "speech_over_music")
        self.assertTrue(d.music_bed)
        self.assertFalse(d.performance_evidence)
        self.assertTrue(d.speech_evidence)

    def test_singing_song_enters_music_performance_after_hysteresis(self):
        r = MusicSceneRouter()
        d = None
        for i in range(4):
            d = _step(r, i * 0.25, voc=-24, acc=-27, speech=0.0, singing=0.95, music=1.0)
        self.assertNotEqual(d.scene, "music_performance")   # 1.0 s < 1.25 s entry
        d = _step(r, 4 * 0.25, voc=-24, acc=-27, speech=0.0, singing=0.95, music=1.0)
        self.assertEqual(d.scene, "music_performance")
        self.assertTrue(d.changed)
        self.assertEqual(d.reason, "performance_entered")

    def test_song_stays_performance_through_brief_speech_spikes(self):
        r = MusicSceneRouter()
        t = 0.0
        for _ in range(6):
            r.update(t, -24, -27, 0.0, 0.95, 1.0, dt=0.25)
            t += 0.25
        self.assertEqual(r.scene, "music_performance")
        # Brief FireRed speech spike with singing still high never exits.
        for _ in range(4):
            d = r.update(t, -23, -27, 0.45, 0.9, 1.0, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "music_performance")
        self.assertEqual(d.reason, "performance_hold")

    def test_performance_exits_after_sustained_spoken_speech_and_dwell(self):
        r = MusicSceneRouter()
        t = 0.0
        for _ in range(5):
            r.update(t, -24, -27, 0.0, 0.95, 1.0, dt=0.25)
            t += 0.25
        self.assertEqual(r.scene, "music_performance")
        # Minimum dwell 2.0 s: spend 2 s in performance first with mild evidence.
        for _ in range(8):
            r.update(t, -24, -27, 0.0, 0.8, 0.9, dt=0.25)
            t += 0.25
        d = None
        for _ in range(4):
            d = r.update(t, -23, -27, 0.8, 0.1, 0.8, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "speech_over_music")
        self.assertTrue(d.changed)
        self.assertEqual(d.reason, "speech_exit")

    def test_instrumental_music_performance_and_absence_exit(self):
        r = MusicSceneRouter()
        t = 0.0
        d = None
        for _ in range(5):
            d = r.update(t, -90, -30, 0.0, 0.0, 0.95, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "music_performance")
        # Brief music absence (<1.5 s) holds performance.
        for _ in range(3):
            d = r.update(t, -90, -95, 0.0, 0.0, 0.0, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "music_performance")
        exited = None
        for _ in range(4):
            d = r.update(t, -90, -95, 0.0, 0.0, 0.0, dt=0.25)
            t += 0.25
            if d.changed:
                exited = d
        self.assertEqual(d.scene, "speech_only")
        self.assertIsNotNone(exited)
        self.assertEqual(exited.reason, "music_absent_exit")

    def test_speech_over_music_bed_release_hysteresis(self):
        r = MusicSceneRouter()
        t = 0.0
        for _ in range(3):
            d = r.update(t, -22, -28, 0.8, 0.0, 0.8, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "speech_over_music")
        d = r.update(t, -22, -95, 0.8, 0.0, 0.0, dt=0.25)
        t += 0.25
        self.assertEqual(d.scene, "speech_over_music")  # brief gap held
        for _ in range(3):
            d = r.update(t, -22, -95, 0.8, 0.0, 0.0, dt=0.25)
            t += 0.25
        self.assertEqual(d.scene, "speech_only")

    def test_silence_uncertain_fallback_speech_only(self):
        r = MusicSceneRouter()
        d = _step(r, 0.25, voc=-120, acc=-120, speech=0.0, singing=0.0, music=0.0)
        self.assertEqual(d.scene, "speech_only")
        self.assertIn("metrics", d.as_dict())

    def test_speech_bleed_in_accompaniment_does_not_create_raw_background(self):
        # Pure phone speech: loud vocal, quiet accompaniment bleed (-60) with a spurious
        # FireRed music fraction must stay speech_only (original layer stays off).
        r = MusicSceneRouter()
        d = None
        for i in range(12):
            d = _step(r, (i + 1) * 0.25, voc=-20, acc=-60, speech=0.95,
                      singing=0.0, music=0.45)
        self.assertEqual(d.scene, "speech_only")
        self.assertFalse(d.music_bed)

    def test_stage3_synthetic_simulator_scenarios_pass(self):
        from eval_stage3_scene import run
        report = run()
        self.assertTrue(report["pass"])
        self.assertTrue(all(s["pass"] for s in report["scenarios"]))


if __name__ == "__main__":
    unittest.main()
