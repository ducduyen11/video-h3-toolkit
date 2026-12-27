"""The night on a PC where nothing else uses the card: the four "engine" lists of config.json are empty.

    PY quay-dem\thu\test_no_engine.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dem
from test_dem import scene

import chung
import kiem


class NoEngine(unittest.TestCase):
    tearDown, list, run_night, state, rows, summary, log, comfy = (getattr(test_dem.Night, n) for n in (
        "tearDown", "list", "run_night", "state", "rows", "summary", "log", "comfy"))

    def setUp(self):
        test_dem.Night.setUp(self)
        self.cfg.engine_start = self.cfg.engine_stop = self.cfg.engine_marks = self.cfg.ask = []
        self.cfg.health_url = ""

    def test_night(self):
        self.list(scene("mua"), scene("cua"))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-mua-t1-small", "ok"), ("p1-cua-t1-small", "ok")])
        self.assertEqual(self.world.events(), ["comfy-start"])
        self.assertFalse(self.comfy(), "ComfyUI still holds the card")
        self.assertEqual(self.state()["engine"]["result"], "none")
        self.assertIn("không dùng, card đã trả lại", self.summary())

    def test_check_in_the_morning(self):
        self.list(scene("mua"))
        self.assertEqual(self.run_night(), 0)
        self.clock.t = test_dem.AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertEqual(self.world.events(), ["comfy-start"])

    def test_no_marks_is_no_engine(self):
        self.assertFalse(chung.engine_there(self.cfg))


if __name__ == "__main__":
    unittest.main(verbosity=2)
