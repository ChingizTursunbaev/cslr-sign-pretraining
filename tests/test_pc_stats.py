"""CPU tests of scripts/pc_stats.py: the confirmed rule (prereg/pc_decision_rule.md) on synthetic records."""
import json, os, subprocess, sys, tempfile, unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pc_stats as ps  # noqa: E402

DS_NAME = {"csl": "CSL-Daily", "phoenix": "phoenix2014"}


def write_run(root, arm, pseed, budget, ds, head, wer, encoder=None, date="20990101"):
    suf = "_ps1" if pseed else ""
    d = os.path.join(root, f"{date}_partC_{arm}{suf}_{budget}_frozen_{ds}_s{head}")
    os.makedirs(d)
    enc = encoder or f"partC_{arm}{suf}_{budget}_{ds} (frozen cache)"
    json.dump({"kind": "full_run", "dataset": DS_NAME[ds], "seed": head, "encoder": enc, "best_dev_wer": wer},
              open(os.path.join(d, "metrics.json"), "w"))


def write_probe(root, name, m, ci=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    json.dump({"map": m, "map_gloss_ci95": ci}, open(os.path.join(d, "metrics.json"), "w"))


def full_design(root, means, spread=0.3):
    """means: {(arm, dataset): mean WER}; 3 head seeds per pretraining seed, values mean + {-s, 0, +s}."""
    for (arm, ds), mu in means.items():
        for pseed in ps.SEEDS[arm]:
            for h, off in zip(ps.HEAD_SEEDS, (-spread, 0.0, spread)):
                write_run(root, arm, pseed, "3M", ds, h, mu + off)


def means(pc, pdp, pap, pbp, pb=50.0, pd=40.0):
    out = {}
    for ds in ("csl", "phoenix"):
        out.update({("pC", ds): pc, ("pDprime", ds): pdp, ("pAprime", ds): pap, ("pBprime", ds): pbp,
                    ("pB", ds): pb, ("pD", ds): pd})
    return out


COV_NOT_MET = (False, {k: 1.0 for k in ps.HAND_TARGETS})
COV_MET = (True, {k: 1.0 for k in ps.HAND_TARGETS})


class TestReadings(unittest.TestCase):
    def test_primary_dataset(self):
        self.assertEqual(ps.primary_dataset([41, 42, 43], [40, 41, 42], 3.02)[1], "within")
        self.assertEqual(ps.primary_dataset([43.02, 43.02], [40.0, 40.0], 3.02)[1], "within")      # |d| == m is within
        self.assertEqual(ps.primary_dataset([50, 51, 52], [40, 41, 42], 3.02)[1], "pDprime_better")
        self.assertEqual(ps.primary_dataset([40, 41, 42], [50, 51, 52], 3.02)[1], "pC_better")
        # d > m but one P-C run below one P-D' run: no complete separation
        self.assertEqual(ps.primary_dataset([40, 52, 52], [41, 41, 41], 3.02)[1], "unclear")

    def test_primary_reading(self):
        w, ok = {"csl": "within", "phoenix": "within"}, {"csl": True, "phoenix": True}
        self.assertEqual(ps.primary_reading(w, ok, False), "objective suffices")
        self.assertEqual(ps.primary_reading(w, {"csl": True, "phoenix": False}, False),
                         "inconclusive (objective effect at H too small to bound)")
        b = {"csl": "pDprime_better", "phoenix": "pDprime_better"}
        self.assertEqual(ps.primary_reading(b, ok, False), "not separable from target coverage")
        self.assertEqual(ps.primary_reading(b, ok, True), "sign video needed")
        self.assertEqual(ps.primary_reading({"csl": "pC_better", "phoenix": "pC_better"}, ok, False), "generic video better")
        self.assertEqual(ps.primary_reading({"csl": "within", "phoenix": "pDprime_better"}, ok, True), "inconclusive")
        self.assertEqual(ps.primary_reading({"csl": "unclear", "phoenix": "unclear"}, ok, True), "inconclusive")

    def test_secondary(self):
        self.assertEqual(ps.secondary_dataset([50, 51, 52], [40, 41, 42], 3.02)[1], "helps")
        self.assertEqual(ps.secondary_dataset([40, 41, 42], [50, 51, 52], 3.02)[1], "hurts")
        self.assertEqual(ps.secondary_dataset([41, 42], [40, 41], 3.02)[1], "no effect")
        self.assertEqual(ps.secondary_reading({"csl": "helps", "phoenix": "helps"}), "helps")
        self.assertEqual(ps.secondary_reading({"csl": "helps", "phoenix": "no effect"}), "inconclusive")
        self.assertEqual(ps.secondary_reading({"csl": "unclear", "phoenix": "unclear"}), "inconclusive")

    def test_interaction_as_written(self):
        # (P-D' - P-C) - (P-B' - P-A') = (40 - 45) - (48 - 50) = -3
        self.assertAlmostEqual(ps.interaction([40], [45], [48], [50]), -3.0)

    def test_resource_rule(self):
        held, mid = ps.resource_rule(0.05, 0.03)
        self.assertAlmostEqual(mid, (0.03 + 0.0948) / 2)
        self.assertTrue(held)
        self.assertFalse(ps.resource_rule(0.07, 0.03)[0])

    def test_coverage_reproduces_addendum_A1(self):
        cov = ps.coverage_met(*(json.load(open(os.path.join(REPO, p))) for p in ps.COVERAGE_JSON))
        self.assertFalse(cov[0])
        self.assertAlmostEqual(cov[1]["lh_kpt"], 0.48, places=2)
        self.assertAlmostEqual(cov[1]["lh_ang"], 0.79, places=2)


class TestReport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_objective_suffices(self):
        full_design(self.root, means(pc=41.0, pdp=40.0, pap=49.0, pbp=50.0))
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("**Primary reading: objective suffices**", t)
        self.assertIn("**Secondary reading: helps**", t)
        self.assertIn("3.985x", t)

    def test_objective_effect_too_small(self):
        full_design(self.root, means(pc=41.0, pdp=40.0, pap=44.0, pbp=45.0))     # P-B' - P-D' = 5 < 2m = 6.04 on CSL
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("**Primary reading: inconclusive (objective effect at H too small to bound)**", t)

    def test_pc_deficit_not_separable(self):
        full_design(self.root, means(pc=48.0, pdp=40.0, pap=49.0, pbp=50.0))
        self.assertIn("**Primary reading: not separable from target coverage**", ps.report(self.root, 48519.97, COV_NOT_MET))
        self.assertIn("**Primary reading: sign video needed**", ps.report(self.root, 48519.97, COV_MET))

    def test_partial_design_gives_no_reading(self):
        m = means(pc=41.0, pdp=40.0, pap=49.0, pbp=50.0)
        full_design(self.root, {k: v for k, v in m.items() if k[0] != "pC"})
        for h in ps.HEAD_SEEDS:                                         # P-C seed 0 only (A2 held seed 1)
            for ds in ("csl", "phoenix"):
                write_run(self.root, "pC", 0, "3M", ds, h, 41.0)
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertNotIn("Primary reading", t)
        self.assertIn("P-C seed 1 3M", t)

    def test_section_9(self):
        full_design(self.root, means(pc=41.0, pdp=40.0, pap=49.0, pbp=50.0))
        for ds in ("csl", "phoenix"):
            for h in ps.HEAD_SEEDS:
                write_run(self.root, "pC", 0, "1M", ds, h, 44.0)
                write_run(self.root, "pDprime", 0, "1M", ds, h, 42.0)
        for arm in ("pAprime", "pBprime", "pC", "pDprime"):
            for pseed in ps.SEEDS[arm]:
                write_probe(self.root, f"20990101_probe_{arm}{'_ps1' if pseed else ''}_1M", 0.05 + 0.01 * pseed)
        write_probe(self.root, "20990101_probe_pD_3M", 0.12)
        write_probe(self.root, "20990101_probe_pD_ps1_3M", 0.10)
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("| CSL-Daily | P-C - P-D' (1M) | 44.00 (n=3; 44.00-44.00) vs 42.00 (n=3; 42.00-42.00) | +2.00 | 3.02 | yes |", t)
        self.assertIn("P-D at 3M (53.7 h): seed 0 0.1200, seed 1 0.1000, mean 0.1100 vs P-D' at 1M (H), mean of 2: 0.0550", t)

    def test_refuses_inconsistent_and_duplicate(self):
        write_run(self.root, "pC", 0, "3M", "csl", 0, 41.0, encoder="partC_pD_3M_csl (frozen cache)")
        with self.assertRaises(SystemExit):
            ps.report(self.root, 48519.97, COV_NOT_MET)
        self.tmp.cleanup(); self.tmp = tempfile.TemporaryDirectory(); self.root = self.tmp.name
        write_run(self.root, "pC", 0, "3M", "csl", 0, 41.0)
        write_run(self.root, "pC", 0, "3M", "csl", 0, 42.0, date="20990102")
        with self.assertRaises(SystemExit):
            ps.report(self.root, 48519.97, COV_NOT_MET)

    def test_phoenix_cache_name_without_suffix(self):
        write_run(self.root, "pD", 0, "3M", "phoenix", 0, 40.0, encoder="partC_pD_3M (frozen cache)")
        runs, problems = ps.collect(self.root)
        self.assertEqual(problems, [])

    def test_d3(self):
        D = "20990101"
        write_probe(self.root, "20261021_probe_pA_1M", 0.040)
        write_probe(self.root, f"{D}_probe_pA_ps1_1M", 0.044)
        write_probe(self.root, f"{D}_probe_pA_500k", 0.030, [0.026, 0.034])
        write_probe(self.root, "20261021_probe_pB_500k", 0.0319, [0.0280, 0.0361])
        write_probe(self.root, f"{D}_probe_pAprime_500k", 0.036)            # misses by 0.002 < noise 0.004
        write_probe(self.root, f"{D}_probe_pBprime_500k", 0.030)            # inside
        write_probe(self.root, f"{D}_probe_pC_500k", 0.050)
        open(os.path.join(self.root, f"{D}_pc_early_check.json"), "w").write(
            json.dumps({"diff_b_minus_a": 0.014, "diff_ci95": [0.008, 0.020]}) + "\n")
        out = ps.d3(D, self.root)
        self.assertEqual(out["section_7"], "passed")
        self.assertEqual(out["subset_check_pAprime"]["reading"], "within pretraining-seed noise")
        self.assertEqual(out["subset_check_pBprime"]["reading"], "the subset is inert under pixel reconstruction")
        self.assertTrue(out["resource_rule_A2"]["pC_below_midpoint"])          # 0.050 < (0.036 + 0.0948) / 2 = 0.0654

    def test_never_overwrites(self):
        out = os.path.join(self.root, "pc_stats.md")
        open(out, "w").write("x")
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "pc_stats.py"), "--out", out,
                            "--results-root", self.root], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(open(out).read(), "x")



def seed0_design(root, pc, pdp, pap=49.0, pbp=50.0, spread=0.3, with_refs=True):
    """Seed-0 runs of the four arms (3 head seeds, both datasets); pc/pdp: {dataset: mean}; plus P-B/P-D references."""
    for arm, mu in (("pC", pc), ("pDprime", pdp), ("pAprime", {"csl": pap, "phoenix": pap}),
                    ("pBprime", {"csl": pbp, "phoenix": pbp})):
        for ds in ("csl", "phoenix"):
            for h, off in zip(ps.HEAD_SEEDS, (-spread, 0.0, spread)):
                write_run(root, arm, 0, "3M", ds, h, mu[ds] + off)
    if with_refs:
        full_design(root, {(a, ds): v for a, v in (("pB", 50.0), ("pD", 40.0)) for ds in ("csl", "phoenix")})


class TestSequential(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def rule(self):
        return ps.sequential_rule(ps.Design(ps.collect(self.root)[0]))

    def test_thresholds_from_part_c_records(self):
        # 2 x the largest Part C pretraining-seed spread per dataset (rounded spreads, as fixed in Addendum 3)
        runs, _ = ps.collect(os.path.join(REPO, "results", "journal"))
        D = ps.Design(runs)
        for ds in ("csl", "phoenix"):
            spread = max(abs(m[0] - m[1]) for m in (D.seed_means("3M", ds, a, (0, 1)) for a in ("pA", "pB", "pD")))
            self.assertAlmostEqual(ps.SEQ_THRESHOLD[ds], 2 * round(spread, 2), places=9)

    def test_dataset_condition(self):
        self.assertTrue(ps.sequential_dataset([48, 49, 50], [40, 41, 42], 5.34)[2])
        self.assertTrue(ps.sequential_dataset([45.34, 45.34], [40.0, 40.0], 5.34)[2])        # d == threshold meets it
        self.assertFalse(ps.sequential_dataset([45.33, 45.33], [40.0, 40.0], 5.34)[2])
        self.assertFalse(ps.sequential_dataset([40, 52, 52], [41, 41, 41], 5.34)[2])        # d large, no separation

    def test_not_decidable_until_all_four_arms(self):
        seed0_design(self.root, {"csl": 50.0, "phoenix": 45.0}, {"csl": 40.0, "phoenix": 40.0})
        self.assertEqual(self.rule()["decision"], "seed 1 not run")
        self.tmp.cleanup(); self.tmp = tempfile.TemporaryDirectory(); self.root = self.tmp.name
        for h in ps.HEAD_SEEDS:                                    # P-A' missing entirely
            for ds in ("csl", "phoenix"):
                for arm, v in (("pC", 50.0), ("pDprime", 40.0), ("pBprime", 50.0)):
                    write_run(self.root, arm, 0, "3M", ds, h, v)
        r = self.rule()
        self.assertEqual(r["decision"], "not yet decidable")
        self.assertEqual(len(r["missing"]), 6)

    def test_both_datasets_needed_to_skip(self):
        seed0_design(self.root, {"csl": 50.0, "phoenix": 42.0}, {"csl": 40.0, "phoenix": 40.0})   # PHOENIX d = 2 < 2.54
        r = self.rule()
        self.assertTrue(r["csl"]["condition_met"])
        self.assertFalse(r["phoenix"]["condition_met"])
        self.assertEqual(r["decision"], "seed 1 run")

    def test_skip_gives_descriptive_report(self):
        seed0_design(self.root, {"csl": 50.0, "phoenix": 45.0}, {"csl": 40.0, "phoenix": 40.0})
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("**Decision: seed 1 not run**", t)
        self.assertIn("## 3. Primary: P-C vs P-D' at matched size (3M) (one pretraining seed, descriptive)", t)
        self.assertNotIn("Primary reading", t)
        self.assertNotIn("Secondary reading", t)
        self.assertIn("P-C deficit on CSL-Daily and PHOENIX-2014: not separable from target coverage", t)
        self.assertIn("| CSL-Daily | 50.00 (n=3; 49.70-50.30) | 40.00 (n=3; 39.70-40.30) | +10.00 |", t)
        self.assertIn("## 4. Interaction at H (descriptive; one pretraining seed for every arm)", t)
        self.assertNotIn("P-C seed 1", t)

    def test_run_without_seed1_gives_no_reading(self):
        seed0_design(self.root, {"csl": 41.0, "phoenix": 41.0}, {"csl": 40.0, "phoenix": 40.0})
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("**Decision: seed 1 run**", t)
        self.assertIn("not available until they are in", t)
        self.assertNotIn("Primary reading", t)
        self.assertNotIn("one pretraining seed, descriptive", t)

    def test_seed1_in_gives_confirmed_readings(self):
        # rule would skip seed 1, but if seed 1 was run the design and readings are as confirmed (item 3)
        full_design(self.root, means(pc=48.0, pdp=40.0, pap=49.0, pbp=50.0))
        t = ps.report(self.root, 48519.97, COV_NOT_MET)
        self.assertIn("**Primary reading: not separable from target coverage**", t)
        self.assertNotIn("one pretraining seed, descriptive", t)

    def test_cli_sequential(self):
        seed0_design(self.root, {"csl": 50.0, "phoenix": 45.0}, {"csl": 40.0, "phoenix": 40.0})
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "pc_stats.py"), "--sequential",
                            "--results-root", self.root], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["decision"], "seed 1 not run")


if __name__ == "__main__":
    unittest.main()
