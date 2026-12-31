import base64
import io
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from voice_book import (  # noqa: E402
    LiveVoiceBook, join_voice_pieces, normalize_voice_ref, split_active_speech, wav16_b64,
)


def speech_audio(seconds=0.8, sr=16000, freq=440.0, amp=0.2):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    tone = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.concatenate([np.zeros(int(0.1 * sr), dtype=np.float32), tone,
                           np.zeros(int(0.05 * sr), dtype=np.float32)])


class VoiceBookTests(unittest.TestCase):
    def test_split_active_speech(self):
        self.assertEqual(split_active_speech(np.zeros(16000, dtype=np.float32)), [])
        pieces = split_active_speech(speech_audio(0.8))
        self.assertGreaterEqual(len(pieces), 1)
        self.assertGreater(sum(p.size for p in pieces) / 16000.0, 0.5)

    def test_split_and_one_shot_work_for_quiet_stream(self):
        # -55 dBFS-ish speech used to return [] under the old fixed 0.003 floor, causing
        # unlimited cloning to fall back to "live (last voice)" and reuse one speaker's voice.
        quiet = speech_audio(0.9, amp=0.0018)
        self.assertLess(float(np.max(np.abs(quiet))), 0.003)
        pieces = split_active_speech(quiet)
        self.assertGreaterEqual(len(pieces), 1)
        self.assertGreater(sum(p.size for p in pieces) / 16000.0, 0.6)
        b64, sec = LiveVoiceBook().one_shot(quiet)
        self.assertIsNotNone(b64)
        self.assertGreaterEqual(sec, 0.6)
        # Digital silence still rejected.
        self.assertEqual(split_active_speech(np.zeros(16000, dtype=np.float32)), [])

    def test_normalize_and_join(self):
        x = speech_audio(0.5)
        norm = normalize_voice_ref(x)
        rms = float(np.sqrt(np.mean(norm * norm)))
        self.assertAlmostEqual(rms, 0.10, delta=0.02)
        self.assertLessEqual(float(np.max(np.abs(norm))), 0.90)
        joined = join_voice_pieces([norm, norm])
        self.assertGreater(joined.size, norm.size * 2)

    def test_wav16_b64(self):
        x = np.zeros(8000, dtype=np.float32)
        b64 = wav16_b64(x, 16000)
        raw = base64.b64decode(b64)
        self.assertEqual(raw[:4], b"RIFF")
        with wave.open(io.BytesIO(raw), "rb") as w:
            self.assertEqual(w.getframerate(), 16000)
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getnframes(), 8000)

    def test_live_voice_book_one_shot_and_add(self):
        audio = speech_audio(0.9)
        book = LiveVoiceBook()
        b64, sec = book.one_shot(audio)
        self.assertIsNotNone(b64)
        self.assertGreaterEqual(sec, 0.6)
        self.assertIsNone(book.add(("one", 0), audio[:1600]))
        self.assertIsNotNone(book.add(("one", 0), audio))
        self.assertGreaterEqual(book.seconds(("one", 0)), 0.6)
        self.assertIsNone(book.add(("spk", 1), np.zeros(3200, dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
