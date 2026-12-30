"""Unit tests for the probe variance estimates (scripts/gloss_probe.py) and paired comparison
(scripts/probe_compare.py). CPU only, synthetic data.

Run:  python -m unittest tests/test_gloss_probe.py -v
"""
import os, sys, tempfile, unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import gloss_probe as g  # noqa: E402
import probe_compare as pc  # noqa: E402


def data(n=200, d=16, seed=0):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, g.NCLS)) < 0.004).astype(np.float64)
    X = rng.normal(size=(n, d)) + Y[:, :d] * 2.0                      # some glosses linearly visible
    return X, Y


class TestGlossProbeVariance(unittest.TestCase):
    def test_ap_matrix_equals_per_gloss_ap(self):
        rng = np.random.default_rng(1)
        S = rng.normal(size=(150, g.NCLS)); Y = (rng.random((150, g.NCLS)) < 0.01).astype(float)
        m, n = g.macro_map(S, Y)
        v = g.ap_matrix(S, Y)
        self.assertEqual(len(v), n); self.assertAlmostEqual(v.mean(), m, places=12)

    def test_ap_perfect_and_worst(self):
        Y = np.zeros((10, g.NCLS)); Y[0, 5] = 1; Y[[1, 2], 7] = 1
        S = np.zeros((10, g.NCLS)); S[0, 5] = 1; S[[1, 2], 7] = 1
        np.testing.assert_allclose(g.ap_matrix(S, Y), [1.0, 1.0])
        S2 = -S
        np.testing.assert_allclose(g.ap_matrix(S2, Y)[0], 0.1)          # single positive ranked last of 10

    def test_gloss_bootstrap(self):
        aps = np.random.default_rng(0).random(1000)
        lo, hi, se = g.gloss_bootstrap(aps)
        self.assertLess(lo, aps.mean()); self.assertGreater(hi, aps.mean())
        self.assertAlmostEqual(se, aps.std(ddof=1) / np.sqrt(len(aps)), delta=0.15 * se)
        np.testing.assert_allclose(g.gloss_bootstrap(np.full(50, 0.3))[:2], (0.3, 0.3))

    def test_cv_scores_seed0_is_headline_split(self):
        X, Y = data()
        folds = np.array_split(np.random.default_rng(0).permutation(len(X)), g.FOLDS)
        S = np.zeros_like(Y)
        for k in range(g.FOLDS):
            te = folds[k]; tr = np.concatenate([folds[j] for j in range(g.FOLDS) if j != k])
            S[te] = g.fit_predict(X[tr], Y[tr], X[te])
        np.testing.assert_allclose(g.cv_scores(X, Y, 0), S)
        self.assertFalse(np.allclose(g.cv_scores(X, Y, 1), S))           # other seed, other split


class TestProbeCompare(unittest.TestCase):
    def _save(self, d, name, S, Y, files=None, mode="dev-cv"):
        p = os.path.join(d, name)
        np.savez_compressed(p, scores=S.astype(np.float32), labels=Y.astype(bool),
                            files=np.array(files or [f"c{i}" for i in range(len(S))]), mode=mode)
        return np.load(p)

    def test_identical_and_better(self):
        rng = np.random.default_rng(0)
        Y = (rng.random((120, g.NCLS)) < 0.01).astype(float); S = rng.normal(size=Y.shape)
        with tempfile.TemporaryDirectory() as d:
            a = self._save(d, "a.npz", S, Y)
            r = pc.compare(a, a)
            self.assertEqual(r["diff_b_minus_a"], 0.0); self.assertEqual(r["diff_ci95"], [0.0, 0.0])
            b = self._save(d, "b.npz", S + 100 * Y, Y)                   # B ranks every positive first
            r = pc.compare(a, b)
            self.assertGreater(r["diff_ci95"][0], 0); self.assertAlmostEqual(r["map_b"], 1.0, places=6)

    def test_refuses_mismatched_inputs(self):
        rng = np.random.default_rng(0)
        Y = (rng.random((50, g.NCLS)) < 0.02).astype(float); S = rng.normal(size=Y.shape)
        with tempfile.TemporaryDirectory() as d:
            a = self._save(d, "a.npz", S, Y)
            with self.assertRaises(ValueError):
                pc.compare(a, self._save(d, "b.npz", S, Y, files=[f"x{i}" for i in range(50)]))
            with self.assertRaises(ValueError):
                pc.compare(a, self._save(d, "c.npz", S, Y, mode="paper"))


if __name__ == "__main__":
    unittest.main()
