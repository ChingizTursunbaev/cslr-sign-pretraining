"""CPU tests for the E9 / E10 extras (docs/E9_phoenix_ft_rescale_spec.md, docs/E10_signrep_latent_phoenix_spec.md):
the pre-registered E9 joint reading, the E10 share formula and run collection, and the config generators' checks."""
import copy, importlib.util, json, os, sys, tempfile, unittest

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"{REPO}/scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e9, e10, mk9, mk10 = load("e9_stats"), load("e10_stats"), load("make_e9_configs"), load("make_e10_configs")
RN, FT, ND = "end-to-end ResNet18 better", "fine-tuned SignRep better", "no difference detected"


class TestE9(unittest.TestCase):
    def test_joint_reading(self):
        self.assertTrue(e9.joint({"5%": RN, "10%": RN}).startswith("matching the temporal augmentation does not"))
        self.assertTrue(e9.joint({"5%": ND, "10%": FT}).startswith("with the same temporal augmentation"))
        self.assertEqual(e9.joint({"5%": RN, "10%": ND}),
                         "mixed: the gap closes at 10% only (ResNet18 still better at 5%)")

    def test_arms_extend_e7(self):
        self.assertEqual(e9.e7.ARMS["e9"]["5%"], ("E9 SignRep 3-block fine-tuning rescale 5%", (0, 1, 2)))
        self.assertEqual(set(e9.e7.ARMS), {"e9", "resnet18", "ft", "norescale", "frozen"})

    def test_e7_outcome_rule_reused(self):
        self.assertEqual(e9.e7.outcome([60, 61, 62], [63, 64, 65]), FT)
        self.assertEqual(e9.e7.outcome([66, 67, 68], [63, 64, 65]), RN)
        self.assertTrue(e9.e7.outcome([63, 66, 64], [63.5, 64, 65]).startswith(ND))

    def test_config_check(self):
        src = yaml.safe_load(open(f"{REPO}/configs/journal/e7_signrep_ft3_p05_phoenix_s0.yaml"))
        name, body = mk9.render(open(f"{REPO}/configs/journal/e7_signrep_ft3_p05_phoenix_s0.yaml").read(), "p05", 0)
        new = yaml.safe_load(body)
        self.assertEqual(name, "e9_signrep_ft3_rescale_p05_phoenix_s0")
        self.assertTrue(new["feeder_args"]["temporal_rescale"])
        mk9.check(src, new)                                     # passes
        bad = copy.deepcopy(new)
        bad["optimizer_args"]["base_lr"] = 1e-4
        with self.assertRaises(SystemExit):
            mk9.check(src, bad)


class TestE10(unittest.TestCase):
    def test_share(self):
        self.assertAlmostEqual(e10.share(41.90, 33.0), 0.0)
        self.assertAlmostEqual(e10.share(33.0, 33.0), 1.0)
        self.assertAlmostEqual(e10.share(37.98, 32.10), (41.90 - 37.98) / (41.90 - 32.10))

    def test_collect(self):
        with tempfile.TemporaryDirectory() as root:
            for h, dev in ((0, 33.1), (1, 33.4), (2, 33.0)):
                d = f"{root}/20261118_e10_signrep_latent_frozen_phoenix_s{h}"
                os.makedirs(d)
                json.dump({"kind": "full_run", "dataset": "phoenix2014", "seed": h, "best_dev_wer": dev,
                           "test_wer": dev, "best_epoch": 30}, open(f"{d}/metrics.json", "w"))
            os.makedirs(f"{root}/20261118_e10_signrep_latent_frozen_phoenix_s3")       # no metrics: ignored
            runs, problems, missing = e10.collect(root)
            self.assertEqual((sorted(runs), problems, missing), ([0, 1, 2], [], []))
            json.dump({"kind": "full_run", "dataset": "phoenix2014", "seed": 0, "best_dev_wer": 1, "test_wer": 1},
                      open(f"{root}/20261118_e10_signrep_latent_frozen_phoenix_s1/metrics.json", "w"))
            _, problems, _ = e10.collect(root)
            self.assertEqual(len(problems), 1)

    def test_config_check(self):
        text = open(f"{REPO}/configs/journal/partC_pD_3M_frozen_phoenix_s2.yaml").read()
        name, body = mk10.render(text, 2)
        new = yaml.safe_load(body)
        self.assertEqual(new["feeder_args"]["feature_root"], mk10.CACHE)
        mk10.check(yaml.safe_load(text), new, 2)
        with self.assertRaises(SystemExit):
            mk10.check(yaml.safe_load(text), new, 1)            # wrong seed


if __name__ == "__main__":
    unittest.main()
