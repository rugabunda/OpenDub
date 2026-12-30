import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from graceful_close_opendub import (  # noqa: E402
    is_opendub_window, is_silent_sink_name,
)


class GracefulCloseTests(unittest.TestCase):
    def test_window_predicate_matches_tk_main_window(self):
        self.assertTrue(is_opendub_window("OpenDub — Realtime Local Translation & Dubbing", "TkTopLevel"))
        self.assertTrue(is_opendub_window("OpenDub", "TkTopLevel"))
        self.assertFalse(is_opendub_window("Browser - OpenDub docs", "Chrome_WidgetWin_1"))
        self.assertFalse(is_opendub_window("OpenDub", "TkChild"))

    def test_silent_sink_predicate(self):
        self.assertTrue(is_silent_sink_name("Voicemeeter Input (VB-Audio Voicemeeter VAIO)"))
        self.assertTrue(is_silent_sink_name("CABLE Input (VB-Audio Virtual Cable)"))
        self.assertFalse(is_silent_sink_name("Speakers (Realtek(R) Audio)"))


if __name__ == "__main__":
    unittest.main()
