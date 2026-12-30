"""Unit tests for L1 LoRA: corrnet_ext/lora.py (LoRALinear, inject/merge) and corrnet_ext/lora_slr.py
(LoRASLRModel on the paper's signrep_ft pipeline, LoRAOptimizer). CPU only, real encoder checkpoints.

Run from the repo root (the module puts CorrNet/ and corrnet_ext/ on sys.path and chdirs into CorrNet/):
  CUDA_VISIBLE_DEVICES= nice -n 10 python -m unittest tests/test_lora.py -v
"""
import copy, os, sys, unittest

import numpy as np
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "CorrNet"))
sys.path.insert(0, os.path.join(REPO, "corrnet_ext"))
os.chdir(os.path.join(REPO, "CorrNet"))
torch.set_num_threads(8)

import lora  # noqa: E402
import lora_slr  # noqa: E402
import slr_network  # noqa: E402
import utils  # noqa: E402

GD = np.load("preprocess/CSL-Daily-srft-p10/gloss_dict.npy", allow_pickle=True).item()
KW = dict(num_classes=2001, c2d_type="signrep_ft", conv_type=0, use_bn=1, gloss_dict=GD,
          loss_weights={"SeqCTC": 1.0, "ConvCTC": 1.0, "Dist": 25.0}, weight_norm=True, share_classifier=True,
          signrep_stride=2, signrep_trainable_blocks=0, encoder_grad_ckpt=True)
OPT = dict(optimizer="Adam", base_lr=5e-5, lora_lr=3e-4, gamma=0.5, step=[18, 26], learning_ratio=1,
           weight_decay=1e-4, start_epoch=0, nesterov=False)


def hiera_b_lora_count(r=8, embed=96, stages=(2, 3, 16, 3)):
    """Analytic: Hiera-B doubles the width at each stage's first block (dim -> 2 dim).
    qkv: Linear(dim, 3 dim_out) -> r (dim + 3 dim_out);  proj: Linear(dim_out, dim_out) -> 2 r dim_out."""
    n, dim = 0, embed
    for s, depth in enumerate(stages):
        for b in range(depth):
            dim_out = dim * 2 if (s > 0 and b == 0) else dim
            n += r * (dim + 3 * dim_out) + r * 2 * dim_out
            dim = dim_out
    return n


class TestLoRALinear(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.base = nn.Linear(12, 20)
        self.x = torch.randn(5, 7, 12)

    def test_zero_init_exact_and_frozen(self):
        w = self.base.weight
        m = lora.LoRALinear(self.base, rank=4, alpha=8)
        self.assertTrue(torch.equal(m(self.x), self.base(self.x)))
        self.assertIs(m.base.weight, w)                              # original tensor, not a copy
        self.assertEqual([n for n, p in m.named_parameters() if p.requires_grad], ["lora_A", "lora_B"])
        self.assertEqual(m.scaling, 2.0)

    def test_grads_at_init(self):
        m = lora.LoRALinear(self.base, rank=4, alpha=4)
        m(self.x).square().sum().backward()
        self.assertGreater(m.lora_B.grad.abs().sum().item(), 0)
        self.assertEqual(m.lora_A.grad.abs().sum().item(), 0.0)      # B = 0 -> dL/dA = 0 at step 0
        self.assertIsNone(m.base.weight.grad)

    def test_merge(self):
        m = lora.LoRALinear(self.base, rank=4, alpha=8)
        with torch.no_grad():
            m.lora_B.normal_()
        merged = m.merged()
        self.assertIsInstance(merged, nn.Linear)
        torch.testing.assert_close(merged(self.x), m(self.x), rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(m(self.x), self.base(self.x)))

    def test_inject_fullmatch_and_errors(self):
        net = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)))
        self.assertEqual(lora.inject_lora(net, r"2\.\d+", 2, 2), ["2.0", "2.1"])
        self.assertIsInstance(net[0], nn.Linear)
        self.assertEqual(len(lora.lora_modules(net)), 2)
        with self.assertRaises(ValueError):
            lora.inject_lora(net, r"nothing", 2, 2)
        with self.assertRaises(ValueError):
            lora.LoRALinear(nn.Linear(3, 3), rank=0, alpha=1)
        lora.merge_lora(net)
        self.assertEqual(lora.lora_modules(net), [])


class TestLoRASLRModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.sr = lora_slr.LoRASLRModel(signrep_ft_init="signrep", **KW)
        cls.kin = lora_slr.LoRASLRModel(signrep_ft_init="kinetics", **KW)
        g = torch.Generator().manual_seed(1)
        cls.clip = torch.randn(1, 3, 16, 224, 224, generator=g)

    def test_wrapped_modules(self):
        want = sorted(f"blocks.{i}.attn.{k}" for i in range(24) for k in ("qkv", "proj"))
        for m in (self.sr, self.kin):
            self.assertEqual(m.lora_names, want)
            self.assertEqual(len(lora.lora_modules(m)), 48)
            self.assertEqual(m.conv2d.n_trainable, 436992)           # > 0: gradient-checkpointing branch is used

    def test_param_counts(self):
        self.assertEqual(hiera_b_lora_count(), 436992)
        for m in (self.sr, self.kin):
            c = m.param_counts()
            self.assertEqual(c["lora"], hiera_b_lora_count())
            self.assertEqual(c["fc"], 768 + 768 + 768 * 768)              # LayerNorm + Linear(768, 768, bias=False)
            self.assertEqual(c["trainable"], sum(p.numel() for p in m.parameters() if p.requires_grad))
            self.assertEqual(c["total"] + c["unused"], sum(p.numel() for p in m.parameters()))
            self.assertEqual(c["frozen"], sum(p.numel() for p in m.conv2d.model.backbone.parameters()) - c["lora"])
        self.assertEqual(self.sr.param_counts(), self.kin.param_counts())

    def test_trainable_set(self):
        for m in (self.sr, self.kin):
            enc = m.conv2d.model
            want = {id(p) for p in lora.lora_parameters(enc)} | {id(p) for p in enc.fc.parameters()}
            want |= {id(p) for n, p in m.named_parameters() if not n.startswith("conv2d.")}
            self.assertEqual({id(p) for p in m.parameters() if p.requires_grad}, want)

    def test_weights_loaded(self):
        sd = torch.load(lora_slr.patch_machine_paths()["SIGNREP_CKPT"], map_location="cpu")["model"]
        kd = torch.load(lora_slr.patch_machine_paths()["KINETICS_CKPT"], map_location="cpu")["model_state"]
        for m, ref, prefix in ((self.sr, sd, "backbone."), (self.kin, kd, "")):
            n = 0
            for name, t in m.conv2d.model.backbone.state_dict().items():
                if "lora_" in name:
                    continue
                key = prefix + name.replace(".base.", ".")
                self.assertIn(key, ref, key)
                self.assertTrue(torch.equal(t, ref[key].to(t.dtype)), key)
                n += 1
            self.assertEqual(n, len(m.conv2d.model.backbone.state_dict()) - 96)
        for k, t in self.sr.conv2d.model.fc.state_dict().items():
            self.assertTrue(torch.equal(t, sd["fc." + k]), k)

    def _features(self, model):
        enc = model.conv2d.model.eval()
        with torch.no_grad():
            return enc(self.clip)["features"]

    def test_zero_init_equals_frozen_model(self):
        import modules.signrep_encoder as se
        ref = se._build_signrep_model()
        ref.load_state_dict(torch.load(se.SIGNREP_CKPT, map_location="cpu")["model"], strict=False)
        with torch.no_grad():
            want = ref.eval()(self.clip)["features"]
        self.assertTrue(torch.equal(self._features(self.sr), want))

    def test_merge_check(self):
        m = copy.deepcopy(self.sr)
        g = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for _, mod in lora.lora_modules(m):
                mod.lora_B.copy_(torch.randn(mod.lora_B.shape, generator=g) * 0.02)
        f_lora = self._features(m)
        self.assertFalse(torch.allclose(f_lora, self._features(self.sr), atol=1e-3))
        lora.merge_lora(m.conv2d.model)
        self.assertEqual(lora.lora_modules(m), [])
        torch.testing.assert_close(self._features(m), f_lora, rtol=1e-4, atol=1e-4)

    def test_train_step_and_optimizer(self):
        m = copy.deepcopy(self.sr).train()
        self.assertIs(utils.Optimizer, lora_slr.LoRAOptimizer)       # main.py builds its optimizer via this name
        opt = utils.Optimizer(m, dict(OPT))
        groups = opt.optimizer.param_groups
        self.assertEqual([g["lr"] for g in groups], [5e-5, 3e-4])
        self.assertEqual({id(p) for p in groups[1]["params"]}, {id(p) for p in lora.lora_parameters(m)})
        ids0, ids1 = {id(p) for p in groups[0]["params"]}, {id(p) for p in groups[1]["params"]}
        self.assertFalse(ids0 & ids1)
        self.assertEqual(ids0 | ids1, {id(p) for p in m.parameters() if p.requires_grad})

        frozen = {n: p.detach().clone() for n, p in m.conv2d.model.backbone.named_parameters() if not p.requires_grad}
        B0 = {n: mod.lora_B.detach().clone() for n, mod in lora.lora_modules(m)}
        g = torch.Generator().manual_seed(3)
        x = torch.rand(1, 24, 3, 224, 224, generator=g) * 2 - 1        # (B, T, C, H, W) in CorrNet's [-1, 1]
        y = torch.LongTensor([5, 9])
        out = m(x, torch.LongTensor([24]), label=y, label_lgt=torch.LongTensor([2]))
        loss = m.criterion_calculation(out, y, torch.LongTensor([2]))
        self.assertTrue(torch.isfinite(loss))
        opt.zero_grad(); loss.backward()
        for n, mod in lora.lora_modules(m):
            self.assertGreater(mod.lora_B.grad.abs().sum().item(), 0, n)
            self.assertEqual(mod.lora_A.grad.abs().sum().item(), 0.0, n)
        for n, p in m.conv2d.model.backbone.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad, n)
        self.assertTrue(all(p.grad is not None for p in m.conv2d.model.fc.parameters()))
        self.assertIsNotNone(m.classifier.weight.grad)
        opt.step()
        for n, p in m.conv2d.model.backbone.named_parameters():
            if not p.requires_grad:
                self.assertTrue(torch.equal(p, frozen[n]), n)
        self.assertTrue(all(not torch.equal(mod.lora_B, B0[n]) for n, mod in lora.lora_modules(m)))
        for _ in range(18):
            opt.scheduler.step()
        self.assertEqual([round(g["lr"], 12) for g in groups], [2.5e-5, 1.5e-4])   # same milestones, both halved

    def test_optimizer_guards(self):
        with self.assertRaises(ValueError):
            lora_slr.LoRAOptimizer(self.sr, {k: v for k, v in OPT.items() if k != "lora_lr"})
        plain = slr_network.SLRModel(num_classes=2001, c2d_type="none", conv_type=0, use_bn=1, gloss_dict=GD,
                                     loss_weights={"SeqCTC": 1.0})
        o = lora_slr.LoRAOptimizer(plain, {k: v for k, v in OPT.items() if k != "lora_lr"})
        self.assertEqual(len(o.optimizer.param_groups), 1)                      # CorrNet's own optimizer
        self.assertEqual(len(o.optimizer.param_groups[0]["params"]), len(list(plain.parameters())))

    def test_constructor_guards(self):
        with self.assertRaises(ValueError):
            lora_slr.LoRASLRModel(**{**KW, "c2d_type": "none"})
        with self.assertRaises(ValueError):
            lora_slr.LoRASLRModel(**{**KW, "signrep_trainable_blocks": 3})


class TestL1Configs(unittest.TestCase):
    def test_configs_match_3block_template(self):
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        import glob, re
        import make_l1_configs as mk
        import yaml
        files = sorted(glob.glob(os.path.join(REPO, "configs", "journal", "l1*_lora_*.yaml")))
        self.assertGreaterEqual(len(files), 6)
        for f in files:
            name = os.path.basename(f)[:-5]
            arm = re.search(r"_lora_(signrep|kinetics)_", name).group(1)
            cfg = yaml.safe_load(open(f))
            self.assertEqual(cfg["work_dir"], f"./work_dir/{name}/")
            self.assertEqual(cfg["random_seed"], int(name.rsplit("_s", 1)[1]))
            mk.check(open(f).read(), arm, cfg["dataset"], cfg["random_seed"],
                     cfg["optimizer_args"]["lora_lr"], cfg["num_epoch"])
            self.assertIsInstance(cfg["optimizer_args"]["lora_lr"], float)   # not a YAML string like '2e-4'
        # every model_arg is a LoRASLRModel / SLRModel keyword, as main.py passes them (**model_args)
        cfg = yaml.safe_load(open(files[0]))
        m = lora_slr.LoRASLRModel(gloss_dict=GD, loss_weights=cfg["loss_weights"], **cfg["model_args"])
        self.assertEqual(m.conv2d.clip_chunk, cfg["model_args"]["encoder_clip_chunk"])
        self.assertEqual(m.param_counts()["lora"], 436992)


if __name__ == "__main__":
    unittest.main()
