"""Tests for the command line (shared by ship-spotter and plane-spotter): tiles as the page cuts them, decoding,
merging, flipped passes mapping back to the right place, matching across dates, and (with the model in tests/local)
the page's example. Run: python3 -m unittest tests/test_cli.py
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import importlib  # noqa: E402

PKG = next(p.name for p in ROOT.iterdir() if p.name.endswith("_spotter") and (p / "cli.py").exists())
config = importlib.import_module(f"{PKG}.config")
detect = importlib.import_module(f"{PKG}.detect")
cli = importlib.import_module(f"{PKG}.cli")
images = importlib.import_module(f"{PKG}.images")


class Tiles(unittest.TestCase):
    def test_cover_and_pin_to_edge(self):
        for W, H in [(500, 400), (2000, 1500), (5000, 900), (config.TILE * 3 + 7, config.TILE + 1)]:
            T = config.tiles(W, H)
            cover = np.zeros((H, W), bool)
            for t in T:
                self.assertTrue(0 <= t["x"] and t["x"] + t["w"] <= W and 0 <= t["y"] and t["y"] + t["h"] <= H)
                cover[t["y"]:t["y"] + t["h"], t["x"]:t["x"] + t["w"]] = True
            self.assertTrue(cover.all(), (W, H))

    def test_small_image_is_one_tile(self):
        self.assertEqual(config.tiles(600, 500), [dict(x=0, y=0, w=600, h=500)])


class Decoding(unittest.TestCase):
    def test_decode_threshold_and_box(self):
        C = len(config.LABELS)
        logits = np.full((3, C), -9.0, np.float32)
        logits[0, 2] = 3.0          # sure
        logits[1, 1] = -1.0         # unsure: below 0.4 after the sigmoid
        boxes = np.array([[0.5, 0.25, 0.2, 0.1]] * 3, np.float32)
        d = detect.decode(logits, boxes, dict(x=100, y=50, w=400, h=400), 0.4)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0]["top"][0][0], 2)
        self.assertAlmostEqual(d[0]["x1"], 100 + 0.4 * 400, places=3)
        self.assertAlmostEqual(d[0]["y2"], 50 + 0.3 * 400, places=3)

    def test_merge_keeps_best(self):
        a = dict(x1=0, y1=0, x2=10, y2=10, score=0.9)
        b = dict(x1=1, y1=1, x2=11, y2=11, score=0.8)
        c = dict(x1=50, y1=50, x2=60, y2=60, score=0.5)
        self.assertEqual([x["score"] for x in detect.merge([b, c, a])], [0.9, 0.5])


class FakeSession:
    """Finds the brightest pixel of the tile it is given and reports one object there, so flipped passes can be
    checked to come back to the same place."""

    def run(self, names, feeds):
        x = feeds["pixel_values"][0].sum(0)
        y0, x0 = np.unravel_index(int(x.argmax()), x.shape)
        n = x.shape[0]
        logits = np.full((1, 1, len(config.LABELS)), -9.0, np.float32)
        logits[0, 0, 0] = 4.0 if x.max() > 1 else -9.0     # nothing in an empty tile
        boxes = np.array([[[(x0 + 0.5) / n, (y0 + 0.5) / n, 0.05, 0.05]]], np.float32)
        return [logits, boxes]


class Passes(unittest.TestCase):
    def test_flips_come_back_to_the_same_place(self):
        img = np.zeros((700, 900, 3), np.uint8)
        img[200:206, 600:606] = 255
        dets, n = detect.passes(FakeSession(), img, config.tile_for(0), views=4)
        self.assertEqual(n, 4)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["found_by"], 4)
        cx, cy = (dets[0]["x1"] + dets[0]["x2"]) / 2, (dets[0]["y1"] + dets[0]["y2"]) / 2
        self.assertLess(abs(cx - 603), 3)
        self.assertLess(abs(cy - 203), 3)


class Compare(unittest.TestCase):
    def test_stayed_left_arrived(self):
        class A:
            def __init__(self):
                self.W, self.H, self.mpp, self.to_lonlat = 1000, 1000, 0.5, None
        def det(x, y):
            return dict(x1=x - 20, y1=y - 20, x2=x + 20, y2=y + 20, top=[(0, 0.9)], score=0.9)
        d1 = [det(100, 100), det(500, 500)]
        d2 = [det(103, 101), det(800, 300)]           # first stayed (3 px), second left, a new one arrived
        r1 = [dict(likely_type="a")] * 2
        r2 = [dict(likely_type="a")] * 2
        args = type("Args", (), dict(align=False, no_files=True, quiet=True))()
        stats, rows = cli.compare([(A(), d1, r1, 1, 0, "day1.jpg"), (A(), d2, r2, 1, 0, "day2.jpg")], args, Path("."))
        self.assertEqual((stats["in_all"], stats["left"], stats["arrived"]), (1, 1, 1))


EXAMPLE = next((ROOT / "examples").glob("*.jpg"))
LOCAL = next((ROOT / "tests" / "local").glob("*.onnx"), None) if (ROOT / "tests" / "local").exists() else None


@unittest.skipUnless(LOCAL, "needs the model in tests/local")
class Example(unittest.TestCase):
    def test_page_example(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cli.main([str(EXAMPLE), "--mpp", str(config.EXAMPLE_MPP), "--model", str(LOCAL), "--out", d, "-q"]), 0)
            r = json.loads((Path(d) / f"{EXAMPLE.stem}.json").read_text())
            self.assertGreaterEqual(r["found"], config.EXAMPLE_MIN)
            rows = list(csv.DictReader(open(Path(d) / f"{EXAMPLE.stem}.csv")))
            self.assertEqual(len(rows), r["found"])


if __name__ == "__main__":
    unittest.main()
