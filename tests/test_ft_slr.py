"""Unit tests for E7: corrnet_ext/ft_slr.py (the paper's 3-block SignRep fine-tuning model on LAB1).
CPU only, real SignRep checkpoint, PHOENIX-2014 vocabulary.

Run from the repo root (the module puts CorrNet/ and corrnet_ext/ on sys.path and chdirs into CorrNet/):
  CUDA_VISIBLE_DEVICES= nice -n 10 python -m unittest tests/test_ft_slr.py -v
"""
import os, sys, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "CorrNet"))
sys.path.insert(0, os.path.join(REPO, "corrnet_ext"))
os.chdir(os.path.join(REPO, "CorrNet"))
torch.set_num_threads(8)

import ft_slr  # noqa: E402
import utils  # noqa: E402
from utils.optimizer import Optimizer as CorrNetOptimizer  # noqa: E402

GD = np.load("preprocess/phoenix2014-p05/gloss_dict.npy", allow_pickle=True).item()
KW = dict(num_classes=len(GD) + 1, c2d_type="signrep_ft", signrep_ft_init="signrep", conv_type=0, use_bn=1,
          gloss_dict=GD, loss_weights={"SeqCTC": 1.0, "ConvCTC": 1.0, "Dist": 25.0}, weight_norm=True,
          share_classifier=True, signrep_stride=2, signrep_trainable_blocks=3, encoder_grad_ckpt=True)
OPT = dict(optimizer="Adam", base_lr=5e-5, gamma=0.5, step=[18, 26], learning_ratio=1, weight_decay=1e-4,
           start_epoch=0, nesterov=False)


class TestFT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.m = ft_slr.SignRepFTSLRModel(**KW)

    def test_vocab(self):
        self.assertEqual(KW["num_classes"], 1296)        # PHOENIX-2014, incl. blank

    def test_trainable_blocks(self):
        blocks = self.m.conv2d.model.backbone.blocks
        n = len(blocks)
        self.assertEqual(n, 24)
        for i, b in enumerate(blocks):
            want = i >= n - 3
            self.assertTrue(all(p.requires_grad == want for p in b.parameters()), f"block {i}")
        self.assertTrue(all(p.requires_grad for p in self.m.conv2d.model.fc.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.m.classifier.parameters()))

    def test_weights_are_signrep(self):
        ck = torch.load(ft_slr.patch_machine_paths()["SIGNREP_CKPT"], map_location="cpu")["model"]
        sd = self.m.conv2d.model.state_dict()
        common = [k for k in ck if k in sd]
        self.assertGreater(len(common), 290)
        self.assertTrue(all(torch.equal(ck[k], sd[k]) for k in common))

    def test_corrnet_optimizer(self):
        opt = utils.Optimizer(self.m, OPT)
        self.assertNotIsInstance(opt, type(None))
        self.assertTrue(type(opt).__mro__[1] is CorrNetOptimizer or type(opt) is CorrNetOptimizer)
        self.assertEqual(len(opt.optimizer.param_groups), 1)
        self.assertEqual(opt.optimizer.param_groups[0]["lr"], 5e-5)
        # CorrNet's optimizer receives every parameter (as in the conference 3-block runs); frozen ones never get a
        # gradient, so Adam leaves them unchanged
        n_opt = sum(p.numel() for p in opt.optimizer.param_groups[0]["params"])
        self.assertEqual(n_opt, sum(p.numel() for p in self.m.parameters()))

    def test_rejects_wrong_config(self):
        with self.assertRaises(ValueError):
            ft_slr.SignRepFTSLRModel(**{**KW, "signrep_trainable_blocks": 0})
        with self.assertRaises(ValueError):
            ft_slr.SignRepFTSLRModel(**{**KW, "c2d_type": "none"})


if __name__ == "__main__":
    unittest.main()
