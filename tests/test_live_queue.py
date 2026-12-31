import queue
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_queue import take_live_cue  # noqa: E402


def cue(tag, enq, age_base=100.0):
    return ("audio", tag, {"enqueued_mono": enq})


class LiveQueueTests(unittest.TestCase):
    def test_timeout_returns_not_found(self):
        q = queue.Queue()
        found, item, dropped, age = take_live_cue(q, timeout=0.01, now=100.0)
        self.assertFalse(found)
        self.assertIsNone(item)
        self.assertEqual(dropped, 0)

    def test_single_fresh_cue_plays_untouched(self):
        q = queue.Queue()
        q.put(cue("one", 99.0))
        found, item, dropped, _ = take_live_cue(q, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertEqual(item[1], "one")
        self.assertEqual(dropped, 0)
        self.assertTrue(q.empty())

    def test_backlog_plays_newest_and_drops_older(self):
        q = queue.Queue()
        q.put(cue("old", 90.0))
        q.put(cue("mid", 97.0))
        q.put(cue("newest", 99.5))
        found, item, dropped, max_age = take_live_cue(q, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertEqual(item[1], "newest")
        self.assertEqual(dropped, 2)
        self.assertAlmostEqual(max_age, 10.0)
        self.assertTrue(q.empty())

    def test_expired_only_cue_is_dropped_and_not_played(self):
        q = queue.Queue()
        q.put(cue("stale", 70.0))
        found, item, dropped, max_age = take_live_cue(q, max_age_s=20.0, timeout=0.01, now=100.0)
        self.assertFalse(found)
        self.assertIsNone(item)
        self.assertEqual(dropped, 1)
        self.assertAlmostEqual(max_age, 30.0)

    def test_expired_plus_fresh_returns_fresh(self):
        q = queue.Queue()
        q.put(cue("ancient", 50.0))
        q.put(cue("fresh", 98.0))
        found, item, dropped, _ = take_live_cue(q, max_age_s=20.0, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertEqual(item[1], "fresh")
        self.assertEqual(dropped, 1)

    def test_sentinels_preserved_when_draining(self):
        q = queue.Queue()
        q.put(cue("a", 90.0))
        q.put(cue("b", 99.0))
        q.put(None)
        found, item, dropped, _ = take_live_cue(q, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertEqual(item[1], "b")
        self.assertEqual(dropped, 1)
        self.assertIsNone(q.get_nowait())
        self.assertTrue(q.empty())

    def test_first_item_sentinel_breaks_immediately(self):
        q = queue.Queue()
        q.put(None)
        q.put(cue("after", 99.0))
        found, item, dropped, _ = take_live_cue(q, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertIsNone(item)
        self.assertEqual(dropped, 0)

    def test_disabled_is_strict_fifo(self):
        q = queue.Queue()
        q.put(cue("first", 10.0))
        q.put(cue("second", 99.0))
        found, item, dropped, _ = take_live_cue(q, enabled=False, timeout=0.01, now=100.0)
        self.assertTrue(found)
        self.assertEqual(item[1], "first")
        self.assertEqual(dropped, 0)
        self.assertEqual(q.qsize(), 1)


if __name__ == "__main__":
    unittest.main()
