"""Crop arm configs (scripts/make_cr_configs.py): byte copies of B2's Sign-Pix-M configs except the comment line,
work_dir and feature_root."""
import os, subprocess, sys, unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(REPO, "configs", "journal")


class TestCrConfigs(unittest.TestCase):
    def test_eighteen_configs_differ_only_in_paths(self):
        n = 0
        for s in (0, 1, 2):
            for ds in ("csl", "phoenix"):
                for h in (0, 1, 2):
                    src = open(os.path.join(CFG, f"b2_pBm_ps{s}_3M_frozen_{ds}_s{h}.yaml")).read().splitlines()
                    new = open(os.path.join(CFG, f"cr_pBc_ps{s}_3M_frozen_{ds}_s{h}.yaml")).read().splitlines()
                    self.assertEqual(len(src), len(new))
                    diff = [(a, b) for a, b in zip(src, new) if a != b]
                    self.assertEqual(len(diff), 3)
                    self.assertTrue(diff[0][1].startswith("# Crop arm"))
                    self.assertEqual(diff[1][1], f"work_dir: ./work_dir/cr_pBc_ps{s}_3M_frozen_{ds}_s{h}/")
                    self.assertEqual(diff[2][1].strip(), f"feature_root: /path/to/repo/data/partC_cr_pBc_ps{s}_3M_{ds}")
                    self.assertIn(f"random_seed: {h}", new)
                    n += 1
        self.assertEqual(n, 18)

    def test_generator_check_passes(self):
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/make_cr_configs.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
