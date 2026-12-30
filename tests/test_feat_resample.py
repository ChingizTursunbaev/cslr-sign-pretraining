"""Unit tests for E8b feature resampling: corrnet_ext/feat_resample.py (ResampleFeeder). CPU only, read only.

Run from the repo root (the module puts CorrNet/ and corrnet_ext/ on sys.path and chdirs into CorrNet/):
  CUDA_VISIBLE_DEVICES= nice -n 10 python -m unittest tests/test_feat_resample.py -v
"""
import os, random, sys, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "CorrNet"))
sys.path.insert(0, os.path.join(REPO, "corrnet_ext"))
os.chdir(os.path.join(REPO, "CorrNet"))

import feat_resample as fr  # noqa: E402
from dataset.dataloader_video import BaseFeeder  # noqa: E402

GD = np.load("preprocess/phoenix2014/gloss_dict.npy", allow_pickle=True).item()
KW = dict(prefix="./dataset/phoenix2014", gloss_dict=GD, dataset="phoenix2014-p05", datatype="feature",
          feature_root=os.path.join(REPO, "data", "signrep_features_phoenix"), kernel_size=["K3"])


def seed(s):
    np.random.seed(s); random.seed(s)


class TestResampleRows(unittest.TestCase):
    def test_length_range_order_and_rows(self):
        feat = torch.arange(100, dtype=torch.float32)[:, None].repeat(1, 4)       # row k == k
        seen = []
        for s in range(400):
            seed(s)
            out = fr.resample_rows(feat, 0.2)
            idx = out[:, 0].long().tolist()
            self.assertTrue(80 <= len(idx) <= 120)
            self.assertEqual(idx, sorted(idx))                                    # temporal order kept
            self.assertTrue(set(idx) <= set(range(100)))                          # only original rows
            if len(idx) <= 100:
                self.assertEqual(len(set(idx)), len(idx))                         # shorter: no repeats
            seen.append(len(idx))
        self.assertLess(min(seen), 84); self.assertGreater(max(seen), 116)       # both directions drawn

    def test_clamps_in_rows(self):
        self.assertEqual((fr.MIN_ROWS, fr.MAX_ROWS), (17, 215))
        short, long_ = torch.randn(18, 8), torch.randn(260, 8)
        for s in range(200):
            seed(s)
            self.assertGreaterEqual(fr.resample_rows(short, 0.2).shape[0], 17)
            seed(s)
            self.assertLessEqual(fr.resample_rows(long_, 0.2).shape[0], 215)
        seed(0)
        self.assertEqual(fr.resample_rows(torch.randn(300, 8), 0.2).shape[0], 215)   # 0.8 x 300 > 215: always capped

    def test_seeded(self):
        feat = torch.randn(57, 768)
        seed(3); a = fr.resample_rows(feat, 0.2)
        seed(3); b = fr.resample_rows(feat, 0.2)
        self.assertTrue(torch.equal(a, b))

    def test_ctc_guard(self):
        out = fr.ctc_guard(torch.randn(4, 768), list(range(6)))
        self.assertEqual(out.shape[0], 8)
        self.assertTrue(torch.equal(out[4:], out[3:4].repeat(4, 1)))


class TestFeeder(unittest.TestCase):
    def test_train_resamples_eval_identical(self):
        base_tr = BaseFeeder(mode="train", transform_mode=True, **KW)
        res_tr = fr.ResampleFeeder(mode="train", transform_mode=True, feature_temporal_rescale=0.2, **KW)
        self.assertEqual(len(base_tr), len(res_tr))
        f0, l0, _ = base_tr[0]
        seed(1); f1, l1, _ = res_tr[0]
        self.assertEqual(l0, l1)
        self.assertNotEqual(f0.shape[0], f1.shape[0])  # seed 1 draws a scale far from 1 for this row count
        rows = {tuple(r.tolist()[:8]) for r in f0}
        self.assertTrue(all(tuple(r.tolist()[:8]) in rows for r in f1))
        for mode in ("dev", "test"):
            b = BaseFeeder(mode=mode, transform_mode=False, **KW)
            r = fr.ResampleFeeder(mode=mode, transform_mode=False, **KW)
            for i in (0, 5):
                self.assertTrue(torch.equal(torch.as_tensor(b[i][0]), torch.as_tensor(r[i][0])))

    def test_off_equals_base(self):
        b = BaseFeeder(mode="train", transform_mode=True, **KW)
        r = fr.ResampleFeeder(mode="train", transform_mode=True, feature_temporal_rescale=0, **KW)
        self.assertTrue(torch.equal(torch.as_tensor(b[3][0]), torch.as_tensor(r[3][0])))

    def test_video_rejected(self):
        with self.assertRaises(ValueError):
            fr.ResampleFeeder(mode="dev", transform_mode=False, **dict(KW, datatype="video"))


if __name__ == "__main__":
    unittest.main()
