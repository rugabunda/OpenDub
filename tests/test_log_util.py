import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from log_util import log_swallowed_once  # noqa: E402


class LogUtilTests(unittest.TestCase):
    def test_logs_once_per_unique_failure(self):
        lines, seen = [], set()
        self.assertTrue(log_swallowed_once(seen, lines.append, "save config", ValueError("bad json")))
        self.assertFalse(log_swallowed_once(seen, lines.append, "save config", ValueError("bad json")))
        self.assertTrue(log_swallowed_once(seen, lines.append, "save config", ValueError("disk full")))
        self.assertEqual(lines, ["save config failed: bad json", "save config failed: disk full"])

    def test_logging_failure_is_swallowed(self):
        def boom(_msg):
            raise RuntimeError("log unavailable")
        self.assertTrue(log_swallowed_once(set(), boom, "test", ValueError("x")))


if __name__ == "__main__":
    unittest.main()
