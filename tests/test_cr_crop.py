"""Box rule of scripts/cr_signer_crop.py on synthetic keypoints (CPU, no data).

Registered rule (2026-12-03): 2nd-98th percentile extent per coordinate over all valid points of all frames, margin
0.25 x median shoulder width, square from the larger side, shifted inside the frame or padded by the excess only.
"""
import os, sys, unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import cr_signer_crop as cr  # noqa: E402


def clip(points_per_frame, n=10):
    """kp (n, 61, 3) with the given (index, x, y) points per frame, all valid."""
    kp = np.zeros((n, 61, 3), np.float32)
    for f in range(n):
        for j, x, y in points_per_frame(f):
            kp[f, j] = (x, y, 1.0)
    return kp


def expected_side(kp, sw):
    pts = kp[:, cr.BOX_POINTS]
    v = pts[..., 2] >= cr.CONF
    xs, ys = pts[..., 0][v], pts[..., 1][v]
    (xl, xh), (yl, yh) = np.percentile(xs, cr.EXTENT_PCT), np.percentile(ys, cr.EXTENT_PCT)
    return int(np.ceil((max(xh - xl, yh - yl) + 2 * cr.MARGIN * sw) / 2) * 2)


class TestBox(unittest.TestCase):
    def test_registered_constants(self):
        self.assertEqual(cr.EXTENT_PCT, (2.0, 98.0))
        self.assertEqual(cr.MARGIN, 0.25)

    def test_percentile_square(self):
        kp = clip(lambda f: [(0, 600, 300), (3, 700, 300), (8, 650, 200), (19 + f, 500 - 10 * f, 450)])
        b = cr.signer_box(kp, 1280, 720)
        self.assertFalse(b["fallback"])
        self.assertEqual(b["pad"], (0, 0, 0, 0))
        self.assertEqual(b["side"], expected_side(kp, 100.0))

    def test_outlier_frame_does_not_stretch_the_box(self):
        base = lambda f: [(0, 600, 300), (3, 700, 300), (8, 650, 200)] + [(19 + j, 640 + j, 400) for j in range(20)]
        kp = clip(lambda f: base(f) + ([(40, 1250, 700)] if f == 0 else []), n=50)   # one stray point in one frame
        b = cr.signer_box(kp, 1280, 720)
        self.assertLess(b["side"], 400)                 # the union would span ~650 x 500 pixels
        self.assertGreater(b["x0"] + b["side"], 700)    # the regular points stay inside

    def test_too_tall_covers_frame_and_pads_only_excess(self):
        kp = clip(lambda f: [(0, 600, 20), (3, 700, 20), (8, 650, 2)] + [(19 + j, 640, 2 + 40 * j) for j in range(20)])
        b = cr.signer_box(kp, 1280, 720)
        self.assertGreater(b["side"], 720)
        self.assertLessEqual(b["y0"], 0)
        self.assertGreaterEqual(b["y0"] + b["side"], 720)
        self.assertEqual(b["pad"][1] + b["pad"][3], b["side"] - 720)

    def test_shift_inside(self):
        kp = clip(lambda f: [(0, 20, 300), (3, 120, 300), (8, 70, 200), (19, 60, 400)])
        b = cr.signer_box(kp, 1280, 720)
        self.assertEqual(b["x0"], 0)
        self.assertEqual(b["pad"], (0, 0, 0, 0))

    def test_fallback(self):
        kp = clip(lambda f: [(8, 650, 200)])            # no shoulders
        self.assertTrue(cr.signer_box(kp, 1280, 720)["fallback"])
        b = cr.signer_box(kp, 1280, 720, fallback=(0.5, 0.5, 0.9))
        self.assertTrue(b["fallback"])
        self.assertEqual(b["side"], 648)


if __name__ == "__main__":
    unittest.main()
