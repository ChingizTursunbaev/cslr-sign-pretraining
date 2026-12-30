"""Tests for B1 (prereg/b1_readout_and_controls.md): the Q2 decision rule and the head-config generator. CPU only.

Run:  python -m unittest tests/test_b1.py -v
"""
import os, sys, unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import b1_stats as bs  # noqa: E402
import make_b1_configs as mk  # noqa: E402


class TestRule(unittest.TestCase):
    def test_uninformative_below_gap(self):
        gap, s, cat = bs.outcome(45.0, 43.6, 45.0)
        self.assertEqual((s, cat), (None, "uninformative"))
        self.assertAlmostEqual(gap, 1.4)

    def test_categories(self):
        self.assertEqual(bs.outcome(46.0, 40.0, 45.0)[2], "explains little")    # s = 1/6
        self.assertEqual(bs.outcome(46.0, 40.0, 44.5)[2], "partial")            # s = 0.25 (boundary: partial)
        self.assertEqual(bs.outcome(46.0, 40.0, 43.0)[2], "partial")            # s = 0.50 (boundary: partial)
        self.assertEqual(bs.outcome(46.0, 40.0, 42.9)[2], "explains")
        self.assertEqual(bs.outcome(46.0, 44.5, 46.0)[2], "explains little")    # gap exactly 1.5 is informative
        self.assertEqual(bs.outcome(46.0, 40.0, 47.0)[2], "explains little")    # negative share

    def test_share_value(self):
        _, s, _ = bs.outcome(46.0, 40.0, 44.0)
        self.assertAlmostEqual(s, 1 / 3)


class TestConfigs(unittest.TestCase):
    def test_only_work_dir_and_feature_root_change(self):
        for arm in mk.ARMS:
            for seed in (0, 1, 2):
                dst, out = mk.make(arm, seed)
                src = open(os.path.join(REPO, f"configs/journal/partC_pD_3M_frozen_phoenix_s{seed}.yaml")).read()
                diff = [(a, b) for a, b in zip(src.splitlines(), out.splitlines()) if a != b]
                self.assertEqual(len(diff), 2)
                self.assertIn(f"work_dir: ./work_dir/b1_{arm}_500k_frozen_phoenix_s{seed}/", out)
                self.assertIn(f"feature_root: /path/to/repo/data/{mk.ARMS[arm][1]}", out)
                self.assertIn(f"random_seed: {seed}", out)
                self.assertTrue(os.path.exists(os.path.join(REPO, mk.ARMS[arm][0])), arm)

    def test_cache_names_partC(self):
        # (before launch this also asserted the caches did not exist yet; they were built 2026-11-25..27)
        for arm, (_, cache) in mk.ARMS.items():
            self.assertTrue(cache.startswith("partC_"))


if __name__ == "__main__":
    unittest.main()
