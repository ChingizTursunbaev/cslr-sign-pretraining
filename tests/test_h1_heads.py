"""Unit tests for H1 heads: corrnet_ext/h1_heads.py (TLPSLRModel, TransformerSLRModel). CPU only.

Run from the repo root (the module puts CorrNet/ and corrnet_ext/ on sys.path and chdirs into CorrNet/):
  CUDA_VISIBLE_DEVICES= nice -n 10 python -m unittest tests/test_h1_heads.py -v
"""
import importlib.util, os, sys, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "CorrNet"))
sys.path.insert(0, os.path.join(REPO, "corrnet_ext"))
os.chdir(os.path.join(REPO, "CorrNet"))
torch.set_num_threads(8)

import h1_heads  # noqa: E402

GD = np.load("preprocess/CSL-Daily/gloss_dict.npy", allow_pickle=True).item()
NC = 2001
TLP_KW = dict(num_classes=NC, c2d_type="none", feature_dim=768, conv_type=2, use_bn=1, gloss_dict=GD,
              loss_weights={"SeqCTC": 1.0, "ConvCTC": 1.0, "Dist": 25.0, "Cu": 0.001, "Cp": 0.001},
              weight_norm=True, share_classifier=True)
TF_KW = dict(num_classes=NC, c2d_type="none", feature_dim=768, conv_type=0, use_bn=1, gloss_dict=GD,
             loss_weights={"SeqCTC": 1.0}, weight_norm=True, share_classifier=True)
OFFICIAL = os.path.join(REPO, "third_party", "Temporal-Lift-Pooling", "modules", "tconv.py")


def batch(lengths, labels_per=5):
    T = max(lengths)
    x = torch.randn(len(lengths), 768, T)
    lab = torch.randint(1, NC, (labels_per * len(lengths),))
    return x, torch.LongTensor(lengths), lab, torch.LongTensor([labels_per] * len(lengths))


class TestTLP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = h1_heads.TLPSLRModel(**TLP_KW)

    def test_structure(self):
        kinds = [type(l).__name__ for l in self.m.conv1d.temporal_conv]
        self.assertEqual(kinds.count("TemporalLiftPool"), 2)
        self.assertNotIn("MaxPool1d", kinds)
        self.assertIs(self.m.conv1d.fc, self.m.classifier)          # shared, weight-normalised classifier kept
        self.assertEqual(self.m.conv1d.kernel_size, ["K5", "P2", "K5", "P2"])

    def test_forward_lengths_and_loss(self):
        for lengths in ([40, 33], [37, 37], [64, 20]):
            x, l, lab, ll = batch(lengths)
            self.m.train()
            r = self.m(x, l)
            T_out = r["sequence_logits"].shape[0]
            self.assertEqual(int(r["feat_len"].max()), T_out, lengths)
            self.assertEqual([int(v) for v in r["feat_len"]], [-(-n // 4) for n in lengths])   # ceil(L/4)
            loss = self.m.criterion_calculation(r, lab, ll)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            g = self.m.conv1d.temporal_conv[3].predictor[2].weight.grad
            self.assertIsNotNone(g)
            self.m.zero_grad()

    def test_aux_losses_weighted(self):
        x, l, lab, ll = batch([40, 36])
        r = self.m(x, l)
        base = h1_heads.slr_network.SLRModel.criterion_calculation(self.m, r, lab, ll)
        full = self.m.criterion_calculation(r, lab, ll)
        want = 0.001 * (r["loss_LiftPool_u"] + r["loss_LiftPool_p"])
        self.assertTrue(torch.allclose(full - base, want, rtol=1e-4, atol=1e-5))

    def test_padding_matches_video_collate(self):
        x, l, _, _ = batch([13, 5])
        xp, lp = self.m.video_collate_pad(x, l)
        self.assertEqual(lp.tolist(), [28, 20])                 # ceil(L/4)*4 + 12
        self.assertEqual(xp.shape[2], 28)
        self.assertTrue(torch.equal(xp[1, :, :6], x[1, :, :1].expand(-1, 6)))
        self.assertTrue(torch.equal(xp[1, :, 6:11], x[1, :, :5]))
        self.assertTrue(torch.equal(xp[1, :, 11:], x[1, :, 4:5].expand(-1, 17)))
        self.m.train()
        r = self.m(*batch([13, 1])[:2])                          # a 1-step sequence still gives 1 output step
        self.assertEqual(r["feat_len"].tolist(), [4, 1])

    def test_infeasible_ctc_is_zeroed(self):
        x, l, lab, ll = batch([60, 20], labels_per=10)   # (sorted, as the collate) 20 frames -> ((20-4)/2-4)/2 = 2 steps < 10 labels
        r = self.m(x, l)
        self.assertTrue(torch.isfinite(self.m.criterion_calculation(r, lab, ll)))

    def test_matches_official_liftpool(self):
        if not os.path.isfile(OFFICIAL):
            self.skipTest("official TLP clone not present")
        spec = importlib.util.spec_from_file_location("tlp_official", OFFICIAL)
        off = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(off)
        torch.manual_seed(1)
        ours = h1_heads.TemporalLiftPool(16)
        for p in ours.parameters():                       # non-trivial weights (zero-init would hide errors)
            p.data.normal_(0, 0.2)
        theirs = off.Temporal_LiftPool(16, kernel_size=2)
        theirs.load_state_dict(ours.state_dict())
        x = torch.randn(3, 16, 24)                        # even length: the official code's domain
        a, b = ours(x), theirs(x)
        for u, v in zip(a, b):
            self.assertTrue(torch.allclose(u, v, atol=1e-6))
        y, _, _ = ours(torch.randn(3, 16, 25))            # odd: last step dropped, as MaxPool1d
        self.assertEqual(y.shape[2], 12)


class TestTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = h1_heads.TransformerSLRModel(**TF_KW)

    def test_stub_and_params(self):
        self.assertEqual(self.m.conv1d.kernel_size, ["K1"])
        self.assertEqual(sum(p.numel() for p in self.m.conv1d.parameters()), 0)
        n = sum(p.numel() for p in self.m.parameters())
        self.assertGreater(n, 10_000_000)
        self.assertLess(n, 20_000_000)

    def test_padding_invariance(self):
        self.m.eval()
        x, l, _, _ = batch([30, 30])
        short = self.m(x[:, :, :30], torch.LongTensor([30, 30]))["sequence_logits"]
        longx = torch.cat([x, torch.randn(2, 768, 17)], 2)
        long = self.m(longx, torch.LongTensor([30, 30]))["sequence_logits"]
        self.assertTrue(torch.allclose(short, long[:30], atol=1e-4))

    def test_forward_loss_backward_decode(self):
        x, l, lab, ll = batch([50, 31])
        self.m.train()
        r = self.m(x, l)
        self.assertEqual(r["sequence_logits"].shape, (50, 2, NC))
        loss = self.m.criterion_calculation(r, lab, ll)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.m.input_proj.weight.grad)
        self.m.eval()
        with torch.no_grad():
            r = self.m(x, l)
        self.assertEqual(len(r["recognized_sents"]), 2)
        self.assertEqual(r["conv_sents"], r["recognized_sents"])

    def test_rejects_wrong_config(self):
        with self.assertRaises(ValueError):
            h1_heads.TransformerSLRModel(**{**TF_KW, "loss_weights": {"SeqCTC": 1.0, "ConvCTC": 1.0}})
        with self.assertRaises(ValueError):
            h1_heads.TLPSLRModel(**{**TLP_KW, "conv_type": 0})


if __name__ == "__main__":
    unittest.main()
