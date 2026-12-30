"""B2 (prereg/b2_matched_settings.md): configs, the pixel-m runner mode and the readout extractor. CPU only.
Run: python -m unittest tests.test_b2"""
import importlib.util, json, os, re, subprocess, sys, unittest
from unittest import mock

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestConfigs(unittest.TestCase):
    def test_configs_match_generator(self):
        r = subprocess.run([sys.executable, "scripts/make_b2_configs.py", "--check"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_groups(self):
        mk = _load("mk", "scripts/make_b2_configs.py")
        names = [n for n, _ in mk.all_configs()]
        self.assertEqual(sum(n.startswith("b2_") and "_3M_frozen_" in n for n in names), 42)
        self.assertEqual(sum("_grid2x2_frozen_phoenix_" in n for n in names), 27)
        self.assertEqual(sum("_stage3_frozen_phoenix_" in n for n in names), 18)
        self.assertEqual(sum(n.startswith("b2_pAm_") and "_grid2x2_" in n for n in names), 9)   # grid corpus comparison
        self.assertFalse(any(n.startswith("b2_pAm_") and "_stage3_" in n for n in names))       # no stage 3 for Kin-Pix-M
        self.assertEqual(sum(n.startswith("b2e_resnet18_e2e_rescale_") for n in names), 15)
        self.assertEqual(sum(n.startswith("b2e_signrep_frozen_p10_") for n in names), 5)
        self.assertEqual(sum(n.startswith("b2e_signrep_frozen_p15_") for n in names), 3)
        self.assertEqual(len(names), 110)
        txt = dict(mk.all_configs())
        self.assertIn("feature_dim: 3072", txt["b2_pD_ps0_3M_grid2x2_frozen_phoenix_s0"])
        self.assertIn("feature_dim: 384", txt["b2_pBm_ps1_3M_stage3_frozen_phoenix_s2"])
        for s in (0, 1, 2):
            for h in (0, 1, 2):
                t = txt[f"b2_pAm_ps{s}_3M_grid2x2_frozen_phoenix_s{h}"]
                self.assertIn("feature_dim: 3072", t)
                self.assertIn(f"feature_root: /path/to/repo/data/partC_b2_pAm_ps{s}_3M_phoenix_grid2x2", t)
                self.assertIn(f"work_dir: ./work_dir/b2_pAm_ps{s}_3M_grid2x2_frozen_phoenix_s{h}/", t)
                ref = txt[f"b2_pBm_ps{s}_3M_grid2x2_frozen_phoenix_s{h}"]      # identical to Sign-Pix-M's but for the arm
                diff = [(a, b) for a, b in zip(t.splitlines(), ref.splitlines()) if a != b]
                self.assertEqual(len(diff), 3, diff)                        # header comment, work_dir, feature_root
        self.assertIn("temporal_rescale: True", txt["b2e_resnet18_e2e_rescale_p20_csl_s4"])
        self.assertIn("dataset: CSL-Daily-p20", txt["b2e_resnet18_e2e_rescale_p20_csl_s4"])
        for frac, s in ((10, 0), (10, 4), (15, 2)):
            self.assertIn(f"random_seed: {s}", txt[f"b2e_signrep_frozen_p{frac}_csl_s{s}"])
            self.assertIn(f"dataset: CSL-Daily-p{frac}", txt[f"b2e_signrep_frozen_p{frac}_csl_s{s}"])


class TestPixelM(unittest.TestCase):
    """loop/run_pretrain.sh's pixel-m mode passes exactly P6a's objective flags; its config.json equals P6a's."""

    def test_runner_flags_equal_p6a(self):
        sh = open(os.path.join(REPO, "loop", "run_pretrain.sh")).read()
        m = re.search(r"^\s*pixel-m\)\s+OBJ_ARGS=\(([^)]*)\)", sh, re.M)
        self.assertIsNotNone(m)
        flags = m.group(1).split()
        self.assertEqual(flags, ["--objective", "pixel", "--mask-ratio", "0.8", "--pixel-pairs"])
        tp = importlib.import_module("tests.test_pretrain_continue")       # one copy: a second load would re-patch hiera
        pc = tp.pc
        p6a = pc.run_config(pc.build_parser().parse_args(tp.ARGVS["P6a"]), *tp.RUN)
        pbm = pc.run_config(pc.build_parser().parse_args(["--corpus", "how2sign"] + flags + tp.RUNNER), *tp.RUN)
        self.assertEqual(json.dumps(pbm, sort_keys=True), json.dumps(p6a, sort_keys=True))
        pam = pc.run_config(pc.build_parser().parse_args(["--corpus", "kinetics"] + flags + tp.RUNNER), *tp.RUN)
        self.assertEqual({k for k in pam if pam[k] != pbm.get(k)}, {"corpus"})
        for objective in ("pixel", "signrep", "signrep-regmean"):           # existing modes unchanged
            self.assertRegex(sh, rf"\n\s*{objective}\)\s+OBJ_ARGS=")


class TestReadouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.rd = _load("rd", "scripts/extract_ckpt_readouts.py")
        cls.ex = cls.rd.load_extractor()
        cls.ex.KINETICS_CKPT = os.path.join(REPO, "checkpoints/partC/20261022_pretrain_pD_how2sign_regmean_3M_s0/clips_3000000.pth")
        with mock.patch.object(torch.nn.Module, "cuda", lambda self, *a, **k: self):
            cls.model = cls.ex.build_model("kinetics")                  # CPU for the test
        cls.x = torch.randn(18, 3, 224, 224)                            # 18 frames -> 3 windows

    def test_latent_bitwise_equal_to_part_c_extractor(self):
        fe = _load("fe", "scripts/extract_ckpt_features.py")
        one = fe.make_extract_one_gpu_windows(self.ex)
        with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self):
            ref = one(self.model, self.x, feature_key="latent")
        out = self.rd.extract_one_readouts(self.ex, self.model, self.x)
        self.assertTrue(torch.equal(out["latent"], ref))
        self.assertEqual(tuple(out["grid2x2"].shape), (3, 3072))
        self.assertEqual(tuple(out["stage3"].shape), (3, 384))

    def test_readouts_against_unmasked_spatial_maps(self):
        clips = torch.stack([self.x[s:s + 16] for s in range(3)]).permute(0, 2, 1, 3, 4)
        with torch.no_grad():
            y = self.model(clips)
            from models.hiera.hiera_clstoken import Hiera
            _, inter, _ = Hiera.forward(self.model.backbone, clips, None, return_intermediates=True)
        lat, grid, s3 = self.rd.readouts_from_output(y, self.model.backbone.mask_spatial_shape)
        final, st3 = inter[3], inter[2]                                 # (B, 8, 14, 14, 768), (B, 8, 14, 14, 384)
        self.assertEqual(tuple(final.shape[1:]), (8, 14, 14, 768))
        cells = [final[:, :, r * 7:(r + 1) * 7, c * 7:(c + 1) * 7].mean(dim=(1, 2, 3)) for r in (0, 1) for c in (0, 1)]
        torch.testing.assert_close(grid, torch.cat(cells, 1), rtol=1e-5, atol=1e-5)          # row-major 7x7 cells
        torch.testing.assert_close(s3, st3.mean(dim=(1, 2, 3)), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grid.view(-1, 4, 768).mean(1), lat, rtol=1e-4, atol=1e-5)  # cells average to the latent


if __name__ == "__main__":
    unittest.main()
