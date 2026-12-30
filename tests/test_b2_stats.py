"""CPU tests of scripts/b2_stats.py on SYNTHETIC records only (temporary folders; no real result is read)."""
import json, os, shutil, sys, tempfile, unittest
from fractions import Fraction as F

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import b2_stats as b  # noqa: E402

DATE = "20991231"
DS_NAME = {"csl": "CSL-Daily", "phoenix": "phoenix2014"}


def sm(*xs):
    return {i: F(str(x)) for i, x in enumerate(xs)}


class Exact(unittest.TestCase):
    def test_tenths(self):
        self.assertEqual(b.tenths(41.9), F(419, 10))
        with self.assertRaises(b.ReadError):
            b.tenths(41.95)

    def test_margin_boundary_is_exact(self):
        # 1.6556 < 1.66 (Addendum 1, 1.2): a difference just below the constant does not meet it
        self.assertFalse(F("1.6556") >= b.MARGIN["phoenix"])
        self.assertTrue(F("1.66") >= b.MARGIN["phoenix"])
        # float trap: 43.02 - 40 > 3.02 in floats; exact fractions get it right
        self.assertTrue(F("43.02") - 40 >= b.MARGIN["csl"])

    def test_seed_means_need_three_heads(self):
        with self.assertRaises(b.ReadError):
            b.seed_means({0: {0: 40.0, 1: 40.1}})


class Comparison1(unittest.TestCase):
    def test_holds(self):
        pixm = {"csl": sm(50, 50.5, 51), "phoenix": sm(44, 44.2, 44.4)}
        pose = {"csl": sm(41, 41.2, 41.5), "phoenix": sm(38, 38.3, 38.6)}
        cat, per = b.comparison1(pixm, pose)
        self.assertEqual(cat, "HOLDS")
        self.assertTrue(per["csl"]["separated"])

    def test_partial_when_margin_missed_on_one_dataset(self):
        pixm = {"csl": sm(50, 50.5, 51), "phoenix": sm(39.5, 39.6, 39.7)}
        pose = {"csl": sm(41, 41.2, 41.5), "phoenix": sm(38, 38.3, 38.6)}   # PHOENIX delta 1.3 < 1.66
        self.assertEqual(b.comparison1(pixm, pose)[0], "PARTIAL")

    def test_partial_when_not_separated(self):
        pixm = {"csl": sm(46, 50, 52), "phoenix": sm(44, 44.2, 44.4)}
        pose = {"csl": sm(41, 41.2, 46.5), "phoenix": sm(38, 38.3, 38.6)}   # overlap on CSL
        self.assertEqual(b.comparison1(pixm, pose)[0], "PARTIAL")

    def test_fails(self):
        pixm = {"csl": sm(40, 40, 40), "phoenix": sm(44, 44, 44)}
        pose = {"csl": sm(41, 41, 41), "phoenix": sm(38, 38, 38)}
        self.assertEqual(b.comparison1(pixm, pose)[0], "FAILS")

    def test_b_value_switches_source_when_fails(self):
        c1 = {"csl": {"delta": F(-1)}, "phoenix": {"delta": F(6)}}
        pb = {"csl": sm(53, 54), "phoenix": sm(44, 45)}
        pose = {"csl": sm(41, 41, 41), "phoenix": sm(38, 38, 38)}
        B = b.b_value("FAILS", c1, pb, pose)
        self.assertEqual(B["csl"]["B"], (F("53.5") - 41) / 4)
        B = b.b_value("PARTIAL", {"csl": {"delta": F(8)}, "phoenix": {"delta": F(2)}}, pb, pose)
        self.assertEqual(B["phoenix"]["B"], F(1, 2))


class Corpus(unittest.TestCase):
    B = {"csl": F(3), "phoenix": F(1)}

    def test_no_gain(self):
        kin = {"csl": sm(52, 52.4, 52.8), "phoenix": sm(43, 43.4, 43.8)}
        pix = {"csl": sm(53, 53.3, 53.6), "phoenix": sm(44, 44.1, 44.2)}
        self.assertEqual(b.corpus_rule(kin, pix, self.B, ("csl", "phoenix"))[0], "NO CORPUS GAIN DETECTED")

    def test_gain_needs_separation(self):
        kin = {"csl": sm(52, 52.4, 52.8), "phoenix": sm(46, 46.2, 46.4)}
        pix = {"csl": sm(53, 53.3, 53.6), "phoenix": sm(43, 43.2, 43.4)}   # PHOENIX delta 3 > B, separated
        self.assertEqual(b.corpus_rule(kin, pix, self.B, ("csl", "phoenix"))[0], "CORPUS GAIN")
        pix["phoenix"] = sm(43, 43.2, 46.5)                                  # delta > B but not separated
        self.assertEqual(b.corpus_rule(kin, pix, self.B, ("csl", "phoenix"))[0], "INCONCLUSIVE")

    def test_two_b_rule(self):
        # delta <= B, but one Sign-Pix-M seed is more than 2B below mean(Kin-Pix-M) -> not NO GAIN
        kin = {"csl": sm(52, 52, 52), "phoenix": sm(44, 44, 44)}
        pix = {"csl": sm(53, 53, 53), "phoenix": sm(41.9, 45, 45.2)}           # 44 - 41.9 = 2.1 > 2B = 2
        self.assertEqual(b.corpus_rule(kin, pix, self.B, ("csl", "phoenix"))[0], "INCONCLUSIVE")
        pix["phoenix"] = sm(42, 45, 45)                                        # exactly 2B: allowed (<= 2B)
        self.assertEqual(b.corpus_rule(kin, pix, self.B, ("csl", "phoenix"))[0], "NO CORPUS GAIN DETECTED")

    def test_b_nonpositive(self):
        kin = {"csl": sm(52, 52, 52), "phoenix": sm(44, 44, 44)}
        pix = {"csl": sm(53, 53, 53), "phoenix": sm(45, 45, 45)}
        self.assertEqual(b.corpus_rule(kin, pix, {"csl": F(0), "phoenix": F(-1)}, ("csl", "phoenix"))[0], "DESCRIPTIVE (B <= 0)")
        self.assertTrue(b.corpus_rule(kin, pix, {"csl": F(0), "phoenix": F(1)}, ("csl", "phoenix"))[0].startswith("NEEDS HUMAN"))


class Readouts(unittest.TestCase):
    def test_floor_first(self):
        cat, _ = b.readout_objective(sm(60, 60, 60), sm(55, 55, 55), sm(44, 44, 44), sm(38, 38, 38))
        self.assertEqual(cat, "UNINFORMATIVE (FLOOR)")

    def test_holds_reduced_vanishes(self):
        lat_p, lat_d = sm(44, 44, 44), sm(38, 38, 38)
        self.assertEqual(b.readout_objective(sm(43, 43.2, 43.4), sm(40, 40.2, 40.4), lat_p, lat_d)[0], "HOLDS")
        self.assertEqual(b.readout_objective(sm(43, 43.2, 43.4), sm(42, 42.2, 42.4), lat_p, lat_d)[0], "REDUCED")
        self.assertEqual(b.readout_objective(sm(43, 43.2, 43.4), sm(44, 44.2, 44.4), lat_p, lat_d)[0], "VANISHES")

    def test_grid_corpus_uses_given_b(self):
        cat, _ = b.grid_corpus(sm(46, 46.2, 46.4), sm(43, 43.2, 43.4), sm(44, 44, 44), sm(44, 44, 44), F(1))
        self.assertEqual(cat, "CORPUS GAIN")


class BlockE(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(b.block_e_fraction([54, 54.5, 55, 55.2, 55.4], [57, 58, 58.5, 59, 60]), "FROZEN AHEAD")
        self.assertEqual(b.block_e_fraction([50, 50.5, 51, 51.2, 51.4], [45, 46, 46.5, 47, 48]), "END-TO-END AHEAD")
        self.assertEqual(b.block_e_fraction([50, 50.5, 51, 51.2, 51.4], [51.3, 52, 52.5, 53, 54]), "NO DETECTABLE DIFFERENCE")

    def test_new_seed_check(self):
        self.assertEqual(b.new_seed_check({("p10", 0): 56.5, ("p15", 1): 48.1}), [])       # 1.6 <= 1.68; 1.53 <= 1.53
        f = b.new_seed_check({("p10", 0): 56.6, ("p15", 1): 48.0})                         # 1.7 > 1.68; 1.63 > 1.53
        self.assertEqual([x["fraction"] for x in f], ["p10", "p15"])

    def test_min_p_5_vs_3(self):
        # Complete separation, 5 vs 3: two-sided exact p = 1/56 here (unequal sizes: the mirrored relabeling is less
        # extreme). Addendum 1's "smallest attainable p = 2/56" is wrong; p decides nothing (separation does).
        r = b.perm([54, 54.1, 54.2, 54.3, 54.4], [57.9, 58.5, 57.7])
        self.assertEqual(r["relabelings"], 56)
        self.assertAlmostEqual(r["p"], round(1 / 56, 4))

    def test_min_p_3_vs_3(self):
        self.assertAlmostEqual(b.perm([40, 40.1, 40.2], [45, 45.1, 45.2])["p"], 0.1)


class EndToEnd(unittest.TestCase):
    """Synthetic results root: gate, collection, config check, record values."""

    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def b2run(self, name, h, dev, test=None, best_epoch=10, cfg_override=None, folder=None):
        d = os.path.join(self.root, folder or f"{DATE}_{name}")
        os.makedirs(d)
        cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "journal", name + ".yaml")))
        cfg.update(cfg_override or {})
        yaml.safe_dump(cfg, open(os.path.join(d, "config.yaml"), "w"))
        json.dump({"kind": "full_run", "seed": h, "best_dev_wer": dev, "test_wer": test if test is not None else dev,
                   "best_epoch": best_epoch, "dev_wer_by_epoch": [dev] * 40}, open(os.path.join(d, "metrics.json"), "w"))

    def orig(self, arm, ps, ds, h, dev):
        suf = "_ps1" if ps else ""
        d = os.path.join(self.root, f"20991001_partC_{arm}{suf}_3M_frozen_{ds}_s{h}")
        os.makedirs(d)
        json.dump({"kind": "full_run", "dataset": DS_NAME[ds], "seed": h, "encoder": f"partC_{arm}{suf}_3M (frozen cache)",
                   "best_dev_wer": dev, "test_wer": dev, "best_epoch": 5, "dev_wer_by_epoch": [dev] * 40},
                  open(os.path.join(d, "metrics.json"), "w"))

    def design_1a(self, pixm=50.0, pose=41.0):
        base = {"pA": {"csl": 52.4, "phoenix": 43.4}, "pB": {"csl": 53.2, "phoenix": 44.6}, "pD": {"csl": pose, "phoenix": 38.0}}
        for arm, v in base.items():
            for ds, mu in v.items():
                for ps in (0, 1):
                    for h, off in zip(range(3), (-0.1, 0.0, 0.1)):
                        self.orig(arm, ps, ds, h, round(mu + off, 1))
        for ds, mu in (("csl", pixm), ("phoenix", 44.0)):
            for ps in range(3):
                for h, off in zip(range(3), (-0.1, 0.0, 0.1)):
                    self.b2run(f"b2_pBm_ps{ps}_3M_frozen_{ds}_s{h}", h, round(mu + off, 1))
            for h in range(3):
                self.b2run(f"b2_pD_ps2_3M_frozen_{ds}_s{h}", h, round((pose if ds == "csl" else 38.0) + 0.1 * h, 1))

    def test_block_1a_holds_and_gate(self):
        with self.assertRaises(b.ReadError):            # empty root: gate refuses
            b.run(self.root, DATE, "1a")
        self.design_1a()
        res, inputs = b.run(self.root, DATE, "1a")
        self.assertEqual(res["Comparison 1 (dev, decides)"]["category"], "HOLDS")
        self.assertEqual(len(inputs), 2 * (9 + 9 + 6))

    def test_block_1a_missing_run_refused(self):
        self.design_1a()
        shutil.rmtree(os.path.join(self.root, f"{DATE}_b2_pBm_ps1_3M_frozen_phoenix_s2"))
        with self.assertRaises(b.ReadError):
            b.run(self.root, DATE, "1a")

    def test_infrastructure_rerun_folder_is_used(self):
        self.design_1a()
        n = "b2_pBm_ps1_3M_frozen_phoenix_s2"
        os.remove(os.path.join(self.root, f"{DATE}_{n}", "metrics.json"))          # crashed run, no record
        self.b2run(n, 2, 44.1, folder=f"{DATE}_{n[:-3]}_r2_s2")
        res, _ = b.run(self.root, DATE, "1a")
        self.assertIn("category", res["Comparison 1 (dev, decides)"])

    def test_config_mismatch_refused(self):
        self.design_1a()
        n = "b2_pD_ps2_3M_frozen_csl_s1"
        shutil.rmtree(os.path.join(self.root, f"{DATE}_{n}"))
        self.b2run(n, 1, 41.1, cfg_override={"random_seed": 7})
        with self.assertRaises(b.ReadError):
            b.run(self.root, DATE, "1a")

    def test_last_epoch_flag(self):
        self.design_1a()
        n = "b2_pBm_ps0_3M_frozen_csl_s0"
        shutil.rmtree(os.path.join(self.root, f"{DATE}_{n}"))
        self.b2run(n, 0, 49.9, best_epoch=39)
        _, inputs = b.run(self.root, DATE, "1a")
        flagged = [r for r in inputs if r["flags"]]
        self.assertEqual(len(flagged), 1)
        self.assertIn("last epoch", flagged[0]["flags"][0])

    def test_block_1b_needs_1a(self):
        for ds in ("csl", "phoenix"):
            for ps in range(3):
                for h in range(3):
                    self.b2run(f"b2_pAm_ps{ps}_3M_frozen_{ds}_s{h}", h, 52.0)
        with self.assertRaises(b.ReadError):
            b.run(self.root, DATE, "1b")
        self.design_1a()
        res, _ = b.run(self.root, DATE, "1b")
        self.assertIn(res["Comparison 2 (dev, decides)"]["category"],
                      ("NO CORPUS GAIN DETECTED", "CORPUS GAIN", "INCONCLUSIVE"))

    CDATE = "20991230"

    def design_cr(self, crop_csl, crop_phx, kin=52.0):
        self.design_1a()                                   # Comparison 1 HOLDS: B = 0.25 x Delta_obj (CSL 9/4, PHOENIX 3/2)
        for ds in ("csl", "phoenix"):
            for ps in range(3):
                for h in range(3):
                    self.b2run(f"b2_pAm_ps{ps}_3M_frozen_{ds}_s{h}", h, kin if ds == "csl" else 46.0)
        for ds, vals in (("csl", crop_csl), ("phoenix", crop_phx)):
            for ps in range(3):
                for h in range(3):
                    n = f"cr_pBc_ps{ps}_3M_frozen_{ds}_s{h}"
                    self.b2run(n, h, vals[ps], folder=f"{self.CDATE}_{n}")

    def test_crop_needs_date_and_all_heads(self):
        self.design_cr((52.0, 52.0, 52.0), (46.0, 46.0, 46.0))
        with self.assertRaises(b.ReadError):
            b.run(self.root, DATE, "cr")
        shutil.rmtree(os.path.join(self.root, f"{self.CDATE}_cr_pBc_ps2_3M_frozen_phoenix_s1"))
        with self.assertRaises(b.ReadError):
            b.run(self.root, DATE, "cr", self.CDATE)

    def test_crop_categories(self):
        # B = Delta_obj / 4: CSL (50.0 - 41.033) / 4 = 2.24, PHOENIX (44.0 - 38.033) / 4 = 1.49
        self.design_cr((52.0, 52.0, 52.0), (46.0, 46.0, 46.0))
        res, inputs = b.run(self.root, DATE, "cr", self.CDATE)
        self.assertEqual(len(inputs), 18)
        a = res["(a) corpus with the signer filling the frame (dev, decides)"]
        self.assertEqual(a["category"], "NO CORPUS GAIN DETECTED")
        self.assertTrue(a["PHOENIX-2014"]["no_seed_beyond_2B"])
        fr = res["datasets"]["CSL-Daily"]["(b) framing, descriptive (no category)"]["dev"]["delta_frame"]
        self.assertTrue(fr.startswith("-2.0000"))           # Sign-Pix-M 50.0 - Sign-Pix-C 52.0

    def test_crop_gain_and_inconclusive(self):
        self.design_cr((52.0, 52.0, 52.0), (43.0, 43.5, 44.0))   # PHOENIX delta 2.5 > 1.49, separated
        self.assertEqual(b.run(self.root, DATE, "cr", self.CDATE)[0]["(a) corpus with the signer filling the frame (dev, decides)"]["category"], "CORPUS GAIN")

    def test_crop_inconclusive(self):
        self.design_cr((52.0, 52.0, 52.0), (43.0, 43.5, 46.5))   # delta 1.67 > B, but a Sign-Pix-C seed above Kin-Pix-M
        self.assertEqual(b.run(self.root, DATE, "cr", self.CDATE)[0]["(a) corpus with the signer filling the frame (dev, decides)"]["category"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
