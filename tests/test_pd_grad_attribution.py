"""Unit tests for --reg-norm, the signrep_terms/signrep_step refactor, and scripts/pd_grad_attribution.py.
CPU only, random-init model, synthetic targets.

Run:  python -m unittest tests/test_pd_grad_attribution.py -v
"""
import copy, os, sys, unittest

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pretrain_continue as pc  # noqa: E402
import signrep_objective as so  # noqa: E402
import pd_grad_attribution as ga  # noqa: E402

B, T = 4, 16


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    tg = {k: torch.rand(B, T, v[3], generator=g) for k, v in so.PRIORS.items()} | {"act": torch.ones(B, 2)}
    mk = {k: torch.ones_like(v, dtype=torch.bool) for k, v in tg.items()}
    return torch.randn(B, 3, 16, 224, 224, generator=g), tg, mk


class TestRegNorm(unittest.TestCase):
    def test_mean_is_sum_over_d(self):
        z = torch.randn(32, 768) * 0.3
        self.assertAlmostEqual(so.variance_loss(z, norm="mean").item(), so.variance_loss(z).item() / 768, places=5)
        self.assertAlmostEqual(so.covariance_loss(z, norm="mean").item(), so.covariance_loss(z).item() / 768, places=3)
        self.assertEqual(so.variance_loss(z).item(), so.variance_loss(z, norm="sum").item())    # default = paper
        with self.assertRaises(ValueError):
            so.variance_loss(z, norm="max")


class TestTermsAndStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = pc.mae_hiera_base_16x224(); pc.freeze_non_encoder(cls.model)
        cls.head, cls.disc = so.SignDecoder(), so.StyleDiscriminator()

    def test_step_total_equals_sum_of_terms(self):
        x, tg, mk = batch()
        torch.manual_seed(5)
        terms, _, _ = pc.signrep_terms(self.model, self.head, self.disc, x, tg, mk, 0.8, set(), 0.7, 0.3,
                                       torch.Generator().manual_seed(1))
        expect = sum(t.item() for t in terms.values())
        m, h, d = copy.deepcopy(self.model), copy.deepcopy(self.head), copy.deepcopy(self.disc)
        opt = torch.optim.AdamW(pc.param_groups(torch.nn.ModuleList([m, h]), 0.05), lr=0.0)
        dopt = torch.optim.AdamW(d.parameters(), lr=0.0)
        torch.manual_seed(5)
        total, _, _, _ = pc.signrep_step(m, h, d, opt, dopt, x, tg, mk, 0.8, set(), 0.7, 0.3,
                                         torch.Generator().manual_seed(1))
        self.assertAlmostEqual(total.item(), expect, places=3)
        self.assertEqual(set(terms), {"recon", "var", "cov", "adv"})

    def test_reg_norm_mean_in_terms(self):
        x, tg, mk = batch()
        out = {}
        for norm in ("sum", "mean"):
            torch.manual_seed(5)
            out[norm], _, _ = pc.signrep_terms(self.model, self.head, None, x, tg, mk, 0.8, {"adv"}, 0.5, 0.5,
                                               torch.Generator().manual_seed(1), reg_norm=norm)
        self.assertAlmostEqual(out["mean"]["var"].item(), out["sum"]["var"].item() / 768, places=4)
        self.assertAlmostEqual(out["mean"]["cov"].item(), out["sum"]["cov"].item() / 768, places=4)
        self.assertAlmostEqual(out["mean"]["recon"].item(), out["sum"]["recon"].item(), places=5)


class TestGradAttribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = pc.mae_hiera_base_16x224(); pc.freeze_non_encoder(cls.model)
        cls.head, cls.disc = so.SignDecoder(), so.StyleDiscriminator()

    def _run(self, ema=(0.7, 0.3), off=(), reg_norm="sum"):
        x, tg, mk = batch()
        torch.manual_seed(5)
        return ga.term_grad_norms(self.model, self.head, self.disc, x, tg, mk, 0.8, set(off), *ema,
                                  torch.Generator().manual_seed(1), reg_norm)

    def test_matches_manual_autograd(self):
        r = self._run()
        x, tg, mk = batch()
        torch.manual_seed(5)
        terms, _, _ = pc.signrep_terms(self.model, self.head, self.disc, x, tg, mk, 0.8, set(), 0.7, 0.3,
                                       torch.Generator().manual_seed(1))
        enc = [p for p in self.model.parameters() if p.requires_grad]
        self.assertEqual(len(enc), 298)
        for k in ("recon", "var", "cov"):
            g = torch.autograd.grad(terms[k], enc, retain_graph=True, allow_unused=True)
            manual = torch.norm(torch.stack([t.norm() for t in g if t is not None])).item()
            self.assertAlmostEqual(r[k]["grad_norm_encoder"] / manual, 1.0, places=4)
            self.assertAlmostEqual(r[k]["value"], terms[k].item(), places=3)
        for k in ("recon", "var", "cov", "adv", "total"):
            self.assertGreater(r[k]["grad_norm_fc"], 0.0, k)

    def test_total_and_triangle(self):
        r = self._run()
        parts = sum(r[k]["grad_norm_encoder"] for k in ("recon", "var", "cov", "adv"))
        self.assertLessEqual(r["total"]["grad_norm_encoder"], parts * (1 + 1e-5))
        self.assertAlmostEqual(r["total"]["value"], sum(r[k]["value"] for k in ("recon", "var", "cov", "adv")), places=3)

    def test_adv_gate_closed_gives_zero(self):
        r = self._run(ema=(0.3, 0.7))
        self.assertFalse(r["adv_gate_open"])
        self.assertEqual((r["adv"]["value"], r["adv"]["grad_norm_encoder"], r["adv"]["grad_norm_fc"]), (0.0, 0.0, 0.0))

    def test_reg_norm_mean_scales_grad(self):
        s, m = self._run(off=("adv",)), self._run(off=("adv",), reg_norm="mean")
        for k in ("var", "cov"):
            self.assertAlmostEqual(m[k]["grad_norm_encoder"] * 768 / s[k]["grad_norm_encoder"], 1.0, places=3)
        self.assertAlmostEqual(m["recon"]["grad_norm_encoder"] / s["recon"]["grad_norm_encoder"], 1.0, places=4)
        self.assertNotIn("adv", s)

    def test_summary(self):
        r = [self._run(), self._run()]
        s = ga.summarize(r)
        self.assertAlmostEqual(s["recon"]["encoder_norm_over_recon"], 1.0)
        self.assertIn("total", s)
        self.assertAlmostEqual(s["var"]["grad_norm_encoder"]["mean"], r[0]["var"]["grad_norm_encoder"], places=5)


class TestInitMode(unittest.TestCase):
    """B1 step-0 measurement (prereg/b1_readout_and_controls.md section 3): the shared initialisation of the 500k runs,
    rebuilt in the order pretrain_continue.main draws from torch's RNG (seed, model, sign decoder, discriminator)."""

    def test_init_matches_training_draw_order(self):
        build = pc.mae_hiera_base_16x224            # same RNG consumption as pc.load_model (which then loads weights)
        model, head, disc = ga.init_like_training(0, build_model=build)
        import random
        import numpy as np
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        m2 = build(); self.assertEqual(pc.freeze_non_encoder(m2), 298)
        h2, d2 = so.SignDecoder(), so.StyleDiscriminator()
        for a, b in ((head, h2), (disc, d2)):
            sa, sb = a.state_dict(), b.state_dict()
            self.assertEqual(set(sa), set(sb))
            for k in sa:
                self.assertTrue(torch.equal(sa[k], sb[k]), k)
        self.assertEqual(sum(p.requires_grad for p in model.parameters()), 298)
        _, h3, _ = ga.init_like_training(1, build_model=build)
        self.assertFalse(torch.equal(h3.fc[1].weight, head.fc[1].weight))

    def test_corpus_and_dataset_consume_no_torch_rng(self):
        # in pretrain_continue.main these run between torch.manual_seed(seed) and the model / decoder construction
        torch.manual_seed(0)
        before = torch.get_rng_state()
        files = pc.corpus_files("how2sign")
        pc.PairClipDataset(files, 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_z_avg_std_reported(self):
        torch.manual_seed(0)
        model = pc.mae_hiera_base_16x224(); pc.freeze_non_encoder(model)
        head, disc = so.SignDecoder(), so.StyleDiscriminator()
        x, tg, mk = batch()
        torch.manual_seed(5)
        r = ga.term_grad_norms(model, head, disc, x, tg, mk, 0.8, set(), 0.5, 0.5, torch.Generator().manual_seed(1))
        torch.manual_seed(5)
        _, _, ctx = pc.signrep_terms(model, head, disc, x, tg, mk, 0.8, set(), 0.5, 0.5,
                                     torch.Generator().manual_seed(1))
        sd = ctx[0].detach().float().std(0, unbiased=True)
        self.assertAlmostEqual(r["z_avg_std_mean"], sd.mean().item(), places=5)
        self.assertAlmostEqual(r["z_avg_std_max"], sd.max().item(), places=5)
        self.assertGreaterEqual(r["z_avg_std_max"], r["z_avg_std_mean"])
        self.assertAlmostEqual(r["z_avg_frac_dims_std_ge_1"], (sd >= 1).float().mean().item(), places=6)
        # gate closed at initialisation (both running averages start at 0.5): the style term is zero
        self.assertFalse(r["adv_gate_open"])
        self.assertEqual(r["adv"]["grad_norm_encoder"], 0.0)

    def test_cli_needs_exactly_one_source(self):
        p = ga.build_parser()
        with self.assertRaises(SystemExit):
            p.parse_args(["--out", "x.json"])
        with self.assertRaises(SystemExit):
            p.parse_args(["--out", "x.json", "--ckpt", "a.pth", "--init-seed", "0"])
        a = p.parse_args(["--out", "x.json", "--init-seed", "0"])
        self.assertEqual((a.init_seed, a.ckpt), (0, None))


if __name__ == "__main__":
    unittest.main()
