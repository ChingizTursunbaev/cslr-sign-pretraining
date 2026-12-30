"""Unit tests for the pre-registered diagnostic flags of scripts/pretrain_continue.py:
--layer-decay, --grad-clip, --frames consecutive (docs/pD_objective_spec.md). CPU only.

Run:  python -m unittest tests/test_pretrain_diagnostics.py -v
"""
import importlib.util, os, sys, tempfile, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import signrep_objective as so  # noqa: E402

spec = importlib.util.spec_from_file_location("pc", os.path.join(REPO, "scripts", "pretrain_continue.py"))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def legacy_param_groups(model, wd):
    """param_groups as it was before the diagnostics (commit 2c905a0)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or "pos_embed" in n or "mask_token" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def write_video(path, n, h=180, w=320, fps=25.0, step=3):
    import cv2
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(n):
        vw.write(np.full((h, w, 3), min(step * k, 255), np.uint8))
    vw.release()


class TestLayerDecay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = pc.mae_hiera_base_16x224()

    def test_hiera_b_has_24_blocks(self):
        self.assertEqual(len(self.model.blocks), pc.NUM_BLOCKS)

    def test_layer_ids(self):
        ids = {"patch_embed.proj.weight": 0, "pos_embed_spatial": 0, "pos_embed_temporal": 0,
               "blocks.0.norm1.weight": 1, "blocks.23.mlp.fc2.weight": 24, "blocks.9.attn.qkv.bias": 10,
               "decoder_blocks.0.norm1.weight": 25, "decoder_pos_embed": 25, "mask_token": 25,
               "encoder_norm.weight": 25, "multi_scale_fusion_heads.0.weight": 25, "decoder_pred.weight": 25,
               "0.blocks.5.attn.qkv.weight": 6, "0.patch_embed.proj.bias": 0, "1.fc.1.weight": 25,
               "1.heads.rh_kpt.weight": 25}
        for n, i in ids.items():
            self.assertEqual(pc.layer_id(n), i, n)
        names = {n for n, _ in self.model.named_parameters()}
        self.assertTrue({k for k in ids if not k[0].isdigit()} <= names)

    def test_default_groups_identical_to_legacy(self):
        new, old = pc.param_groups(self.model, 0.05), legacy_param_groups(self.model, 0.05)
        self.assertEqual(len(new), 2)
        for a, b in zip(new, old):
            self.assertEqual(a["weight_decay"], b["weight_decay"])
            self.assertEqual([id(p) for p in a["params"]], [id(p) for p in b["params"]])
            self.assertNotIn("lr_scale", a)

    def test_decay_groups(self):
        d = 0.85
        groups = pc.param_groups(self.model, 0.05, layer_decay=d)
        seen = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), {id(p) for p in self.model.parameters() if p.requires_grad})
        by_id = {id(p): (g["lr_scale"], g["weight_decay"]) for g in groups for p in g["params"]}
        named = dict(self.model.named_parameters())
        self.assertAlmostEqual(by_id[id(named["blocks.23.mlp.fc2.weight"])][0], d ** 1)
        self.assertAlmostEqual(by_id[id(named["blocks.0.attn.qkv.weight"])][0], d ** 24)
        self.assertAlmostEqual(by_id[id(named["patch_embed.proj.weight"])][0], d ** 25)
        self.assertAlmostEqual(by_id[id(named["decoder_pred.weight"])][0], 1.0)
        self.assertEqual(by_id[id(named["blocks.3.norm1.weight"])][1], 0.0)         # norms: no weight decay
        self.assertEqual(by_id[id(named["blocks.3.mlp.fc1.weight"])][1], 0.05)
        self.assertEqual(by_id[id(named["pos_embed_spatial"])][1], 0.0)

    def test_signrep_head_on_top_and_frozen_excluded(self):
        m = pc.mae_hiera_base_16x224(); pc.freeze_non_encoder(m)
        head = so.SignDecoder()
        groups = pc.param_groups(torch.nn.ModuleList([m, head]), 0.05, layer_decay=0.85)
        scale = {id(p): g["lr_scale"] for g in groups for p in g["params"]}
        self.assertTrue(all(scale[id(p)] == 1.0 for p in head.parameters()))
        self.assertFalse(any(id(p) in scale for n, p in m.named_parameters() if n.startswith("decoder_")))
        self.assertEqual(len(scale), 298 + sum(1 for _ in head.parameters()))

    def test_set_lrs(self):
        opt = torch.optim.AdamW(pc.param_groups(self.model, 0.05, layer_decay=0.5), lr=1.0)
        pc.set_lrs(opt, 1e-4)
        for g in opt.param_groups:
            self.assertAlmostEqual(g["lr"], 1e-4 * g["lr_scale"])
        opt2 = torch.optim.AdamW(pc.param_groups(self.model, 0.05), lr=1.0)
        pc.set_lrs(opt2, 3e-5)
        self.assertEqual({g["lr"] for g in opt2.param_groups}, {3e-5})


class TestGradClip(unittest.TestCase):
    def test_clip_grads(self):
        lin = torch.nn.Linear(10, 10)
        opt = torch.optim.SGD(lin.parameters(), lr=0.1)
        lin(torch.randn(4, 10)).pow(2).sum().mul(100).backward()
        before = torch.norm(torch.stack([p.grad.norm() for p in lin.parameters()]))
        self.assertIsNone(pc.clip_grads(opt, 0.0))
        gn = pc.clip_grads(opt, 1.0)
        self.assertAlmostEqual(gn.item(), before.item(), places=3)
        after = torch.norm(torch.stack([p.grad.norm() for p in lin.parameters()]))
        self.assertLessEqual(after.item(), 1.0 + 1e-5)

    def test_pixel_step_clips(self):
        torch.manual_seed(0)
        m = pc.mae_hiera_base_16x224()
        opt = torch.optim.AdamW(pc.param_groups(m, 0.05), lr=1e-6)
        x = torch.randn(1, 3, 16, 224, 224)
        loss, gn = pc.pixel_step(m, opt, x, 0.9, grad_clip=1e-3)
        self.assertTrue(torch.isfinite(loss)); self.assertGreater(gn.item(), 1e-3)
        total = torch.norm(torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]))
        self.assertLessEqual(total.item(), 1e-3 * (1 + 1e-4))
        _, gn0 = pc.pixel_step(m, opt, x, 0.9)
        self.assertIsNone(gn0)                                          # default: no clipping

    def test_signrep_step_clips_encoder_and_head_only(self):
        torch.manual_seed(0)
        m = pc.mae_hiera_base_16x224(); pc.freeze_non_encoder(m)
        head, disc = so.SignDecoder(), so.StyleDiscriminator()
        opt = torch.optim.AdamW(pc.param_groups(torch.nn.ModuleList([m, head]), 0.05, 0.85), lr=1e-6)
        dopt = torch.optim.AdamW(disc.parameters(), lr=1e-6)
        B, T = 4, 16
        tg = {k: torch.rand(B, T, v[3]) for k, v in so.PRIORS.items()} | {"act": torch.ones(B, 2)}
        mk = {k: torch.ones_like(v, dtype=torch.bool) for k, v in tg.items()}
        _, log, _, _ = pc.signrep_step(m, head, disc, opt, dopt, torch.randn(B, 3, 16, 224, 224), tg, mk, 0.8,
                                       set(), 0.7, 0.3, torch.Generator().manual_seed(0), grad_clip=0.5)
        self.assertGreater(log["grad_norm"].item(), 0.5)
        main = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        self.assertLessEqual(torch.norm(torch.stack([p.grad.norm() for p in main])).item(), 0.5 * (1 + 1e-4))
        _, log0, _, _ = pc.signrep_step(m, head, disc, opt, dopt, torch.randn(B, 3, 16, 224, 224), tg, mk, 0.8,
                                        set(), 0.7, 0.3, torch.Generator().manual_seed(0))
        self.assertNotIn("grad_norm", log0)


class TestConsecutiveFrames(unittest.TestCase):
    def test_indices(self):
        rng = np.random.default_rng(0)
        starts = []
        for _ in range(3000):
            idx = pc.frame_indices(100, 24.0, rng, "consecutive")
            self.assertEqual(idx, list(range(idx[0], idx[0] + 16)))
            starts.append(idx[0])
        self.assertEqual((min(starts), max(starts)), (0, 84))            # uniform over all valid starts
        self.assertLess(np.std(np.bincount(starts)) / np.mean(np.bincount(starts)), 0.3)
        self.assertEqual(pc.frame_indices(16, 30.0, rng, "consecutive"), list(range(16)))
        with self.assertRaises(ValueError):
            pc.frame_indices(15, 30.0, rng, "consecutive")
        with self.assertRaises(ValueError):
            pc.frame_indices(100, 30.0, rng, "strided")

    def test_time_default_unchanged(self):
        a = [pc.frame_indices(200, 24.0, np.random.default_rng(s)) for s in range(20)]
        b = [pc.frame_indices(200, 24.0, np.random.default_rng(s), "time") for s in range(20)]
        self.assertEqual(a, b)
        idx = pc.frame_indices(200, 30.0, np.random.default_rng(0))
        self.assertEqual(set(np.diff(idx)), {4})                         # default: stride 4 at 30 fps

    def test_load_clip_consecutive(self):
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/v.mp4"; write_video(p, 32, step=8)                 # frame k: gray 8k
            for seed in range(5):
                x, idx = pc.load_clip(p, np.random.default_rng(seed), "consecutive")
                self.assertEqual(tuple(x.shape), (3, 16, 224, 224))
                self.assertEqual(idx, list(range(idx[0], idx[0] + 16)))
                gray = ((x * pc.STD + pc.MEAN) * 255).mean(dim=(0, 2, 3)).numpy()
                self.assertEqual(np.round(gray / 8).astype(int).tolist(), idx)   # the decoded frames ARE idx

    def test_pair_dataset_consecutive(self):
        sys.path.insert(0, os.path.join(REPO, "tests"))
        from test_signrep_objective import skeleton, S_PX, ORIGIN
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/vid-rgb_front.mp4"; write_video(path, 120, fps=24.0)
            kp = skeleton(120); kp[:, 8, 0] = np.arange(120)
            np.save(f"{d}/vid-rgb_front.npy", kp)
            x, t, _ = pc.PairClipDataset([path], seed=0, kp_root=d, frames="consecutive")[(0, 1)]
        nose = t["body_kpt"].reshape(2, 16, 61, 2)[:, :, 8, 0] / so.U * S_PX + ORIGIN[0]
        self.assertTrue((np.diff(np.round(nose).astype(int), axis=1) == 1).all())   # targets follow the frames
        self.assertEqual(tuple(x.shape), (2, 3, 16, 224, 224))


class TestPixelPairs(unittest.TestCase):
    """--pixel-pairs (P6a): the pixel control gets exactly P-D's windows; the default pixel path is unchanged."""

    def test_same_windows_as_pair_dataset(self):
        sys.path.insert(0, os.path.join(REPO, "tests"))
        from test_signrep_objective import skeleton
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for k in range(2):
                p = f"{d}/vid{k}-rgb_front.mp4"; write_video(p, 120 + 40 * k, fps=24.0, step=2)
                np.save(f"{d}/vid{k}-rgb_front.npy", skeleton(120 + 40 * k)); paths.append(p)
            pix = pc.PixelPairDataset(paths, seed=3)
            pd = pc.PairClipDataset(paths, seed=3, kp_root=d)
            for key in [(0, 0), (1, 1), (0, 7)]:
                xp = pix[key]
                self.assertEqual(tuple(xp.shape), (2, 3, 16, 224, 224))
                self.assertTrue(torch.equal(xp, pd[key][0]))
            self.assertFalse(torch.equal(pix[(1, 1)][0], pix[(1, 1)][1]))   # two independent draws per video
            single = pc.ClipDataset(paths, seed=3)[(0, 0)]                  # default path: first draw of the stream
            self.assertTrue(torch.equal(single, pix[(0, 0)][0]))
            loader = torch.utils.data.DataLoader(pix, batch_size=2, sampler=pc.BudgetSampler(2, 2, 3))
            self.assertEqual(tuple(next(iter(loader)).flatten(0, 1).shape), (4, 3, 16, 224, 224))


if __name__ == "__main__":
    unittest.main()
