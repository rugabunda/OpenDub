import io
import sys
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from realtime_paced_replay import RecordingQueue, make_wav_bytes  # noqa: E402


class RealtimeReplayTests(unittest.TestCase):
    def test_wav_bytes_valid(self):
        data = make_wav_bytes(0.25, 48000)
        with wave.open(io.BytesIO(data), "rb") as z:
            self.assertEqual(z.getnchannels(), 1)
            self.assertEqual(z.getframerate(), 48000)
            self.assertAlmostEqual(z.getnframes() / 48000, 0.25, places=2)

    def test_recording_queue_tracks_gap_and_depth(self):
        marker = object()
        q = RecordingQueue(marker)
        q.put(marker)
        q.put("a")
        q.put("b")
        self.assertEqual(q.gaps, 1)
        self.assertEqual(q.item_count, 2)
        self.assertGreaterEqual(q.max_qsize, 2)
        self.assertIs(q.get_nowait(), marker)


if __name__ == "__main__":
    unittest.main()
