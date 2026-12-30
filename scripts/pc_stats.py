#!/usr/bin/env python3
"""Size-matched 2x2 (P-A', P-B', P-C, P-D'): the CONFIRMED decision rule, mechanically.

prereg/pc_decision_rule.md (CONFIRMED 2026-11-12, v2 Amendment 1, Addenda 1-3). Written and committed BEFORE any P-C probe
or WER existed; Addendum 2 of the prereg names the commit. Every threshold below is copied from the prereg, not chosen here.
Addendum 3 (sequential seed rule) was added before any 3M frozen WER of the size-matched arms existed.

Three modes:
  --d3 --date D   decision point D3 from the dev-cv probe records: early check (section 7: P-C seed 0 above P-A' seed 0
                  at 500k, lower bound of the paired 95% gloss-bootstrap interval > 0), subset checks (section 8,
                  scripts/pc_subset_check.py) and the resource rule A2 (P-C 500k vs the midpoint between P-A' 500k and
                  P-D's 0.0948). Prints one JSON object. D3 itself is the human's.
  (default)       sections 3, 4, 5, 6 and 9 from the frozen-head metrics.json files and the 1M probes; writes
                  results/journal/pc_stats.md (never overwrites). A section whose runs are not all finished is listed as
                  not available, with what is missing; no reading is produced from a partial design.
                  Addendum 3: once the seed-0 runs of all four arms are in, the sequential seed rule decides whether the
                  seed-1 runs of P-C and P-D' are started. If they are not, sections 3-6 are computed from seed 0 and
                  labelled "one pretraining seed, descriptive" (no pre-registered reading); if they are, the readings are
                  as confirmed; until then sections 3, 4 and 6 are not available.
  --sequential    the sequential seed rule alone (Addendum 3), as one JSON object.

Frozen heads are found by folder name results/journal/<YYYYMMDD>_partC_<arm>[_ps1]_<3M|1M>_frozen_<csl|phoenix>_s<h>
(scripts/pc_run.sh heads / heads1M; the 53.7 h references P-B and P-D from Part C) and checked in metrics.json (kind
full_run, dataset, head seed, encoder = the arm's cache). WER = best-dev epoch (`best_dev_wer`). Exactly one finished run
per arm, pretraining seed, budget, dataset and head seed. Probes: results/journal/<YYYYMMDD>_probe_<arm>[_ps1]_1M.
"""
import argparse, glob, importlib.util, json, os, re, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "journal")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pc_subset_check  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e6 = _load("e6_stats")                     # exact_permutation_test (tested)
holm = _load("partC_stats").holm            # Holm adjustment used for the paper's tables

# --- fixed by the prereg -------------------------------------------------------------------------------------------
MARGIN = {"csl": 3.02, "phoenix": 1.66}       # section 3: 0.25 x the objective effect P-B - P-D at 53.7 h (12.07, 6.62)
OBJECTIVE_FACTOR = 2                          # section 3: P-B' - P-D' >= 2m for "objective suffices"
PD_500K = 0.0948                              # A2: results/journal/20261021_probe_pD_diag1_regmean_500k
PD_500K_REF = "20261021_probe_pD_diag1_regmean_500k"
COVERAGE_RATIO = 0.8                          # section 2
COVERAGE_JSON = ("results/journal/20261111_keypoint_coverage_how2sign.json",
                 "results/journal/20261112_keypoint_coverage_handvisible_port.json")
HAND_TARGETS = ["rh_kpt", "lh_kpt", "rh_ang", "lh_ang", "rh_dist", "lh_dist", "body_dist", "act"]   # keypoint_coverage.py
SECONDS_53H = 193346.26                       # P-A/P-B/P-D corpus duration (pc_select_subset.py; prereg section 9)
H_SUMMARY = "data/subsets/kinetics_handvisible_seed0.tsv.summary.json"
EPS = 1e-9                                    # WERs have 2 decimals: |d| = m must not fail by float error (43.02 - 40 > 3.02)
# Addendum 3: 2 x the largest pretraining-seed spread in Part C (P-B on both datasets: 2.67 CSL-Daily, 1.27 PHOENIX-2014,
# |mean over head seeds, seed 0 - seed 1|, rounded to 2 decimals; unrounded 2 x = 5.33 / 2.53), as fixed by the human
SEQ_THRESHOLD = {"csl": 5.34, "phoenix": 2.54}
SEQ_ARMS = ("pAprime", "pBprime", "pC", "pDprime")    # all four arms' seed-0 runs must be evaluated before the rule applies
# -------------------------------------------------------------------------------------------------------------------

DATASETS = {"csl": ("CSL-Daily", "CSL-Daily"), "phoenix": ("phoenix2014", "PHOENIX-2014")}   # key -> (metrics, label)
NAMES = {"pA": "P-A", "pB": "P-B", "pD": "P-D", "pAprime": "P-A'", "pBprime": "P-B'", "pC": "P-C", "pDprime": "P-D'"}
HEAD_SEEDS = (0, 1, 2)
SEEDS = {"pC": (0, 1), "pDprime": (0, 1), "pAprime": (0,), "pBprime": (0,), "pB": (0, 1), "pD": (0, 1)}
DIR_RE = re.compile(r"^\d{8}_partC_(pA|pB|pD|pAprime|pBprime|pC|pDprime)(_ps1)?_(3M|1M)_frozen_(csl|phoenix)_s(\d)$")
PROBE_RE = re.compile(r"^\d{8}_probe_(pAprime|pBprime|pC|pDprime)(_ps1)?_1M$")


# --- readings (pure functions; tests/test_pc_stats.py) -------------------------------------------------------------
def lower_all(a, b):
    """Complete run separation: every run of a has a lower WER than every run of b."""
    return max(a) < min(b)


def primary_dataset(pc, pdp, m):
    """Section 3, one dataset. d = mean(P-C) - mean(P-D') (positive = P-D' better)."""
    d = float(np.mean(pc) - np.mean(pdp))
    if abs(d) <= m + EPS:
        cat = "within"
    elif d > m and lower_all(pdp, pc):
        cat = "pDprime_better"
    elif d < -m and lower_all(pc, pdp):
        cat = "pC_better"
    else:
        cat = "unclear"
    return d, cat


def primary_reading(cats, objective_ok, coverage_met):
    """Section 3 across both datasets. cats/objective_ok: dicts over datasets."""
    c = set(cats.values())
    if c == {"within"}:
        return ("objective suffices" if all(objective_ok.values())
                else "inconclusive (objective effect at H too small to bound)")
    if c == {"pDprime_better"}:
        return "sign video needed" if coverage_met else "not separable from target coverage"
    if c == {"pC_better"}:
        return "generic video better"
    return "inconclusive"


def secondary_dataset(pap, pc, m):
    """Section 6, one dataset. d' = mean(P-A') - mean(P-C) (positive = P-C better)."""
    d = float(np.mean(pap) - np.mean(pc))
    if abs(d) <= m + EPS:
        cat = "no effect"
    elif d > m and lower_all(pc, pap):
        cat = "helps"
    elif d < -m and lower_all(pap, pc):
        cat = "hurts"
    else:
        cat = "unclear"
    return d, cat


def secondary_reading(cats):
    c = set(cats.values())
    return c.pop() if len(c) == 1 and c != {"unclear"} else "inconclusive"


def interaction(pdp, pc, pbp, pap):
    """Section 4 as written: I_H = (P-D' - P-C) - (P-B' - P-A'), run means, dev WER."""
    return float((np.mean(pdp) - np.mean(pc)) - (np.mean(pbp) - np.mean(pap)))


def resource_rule(pc_500k, pap_500k, pd_500k=PD_500K):
    """Addendum A2: True = P-C seed 1 and P-D' seed 1 are held for the human."""
    mid = (pap_500k + pd_500k) / 2
    return pc_500k < mid, mid


def sequential_dataset(pc, pdp, threshold):
    """Addendum 3, one dataset, seed-0 runs: every P-D' run better (lower WER) than every P-C run AND
    mean(P-C) - mean(P-D') >= threshold. True = this dataset alone would let seed 1 be skipped."""
    d = float(np.mean(pc) - np.mean(pdp))
    return d, lower_all(pdp, pc), lower_all(pdp, pc) and d >= threshold - EPS


def sequential_rule(D):
    """Addendum 3: seed 1 of P-C and P-D' is run unless the condition holds on BOTH datasets."""
    miss = [x for ds in DATASETS for arm in SEQ_ARMS for x in D.missing("3M", ds, arm, (0,))]
    if miss:
        return {"decision": "not yet decidable", "missing": miss}
    out = {}
    for ds in DATASETS:
        d, sep, met = sequential_dataset(D.vals("3M", ds, "pC", (0,)), D.vals("3M", ds, "pDprime", (0,)), SEQ_THRESHOLD[ds])
        out[ds] = {"d_pC_minus_pDprime": d, "every_pDprime_run_better": sep, "threshold": SEQ_THRESHOLD[ds],
                   "condition_met": met}
    out["decision"] = "seed 1 not run" if all(out[ds]["condition_met"] for ds in DATASETS) else "seed 1 run"
    return out


def coverage_met(how2sign, kinetics):
    ratios = {k: kinetics["coverage_conf05"][k] / how2sign["coverage_conf05"][k] for k in HAND_TARGETS}
    return all(r >= COVERAGE_RATIO for r in ratios.values()), ratios


# --- data -----------------------------------------------------------------------------------------------------------
def collect(root):
    runs, problems = {}, []            # (budget, dataset, arm, pretraining seed) -> {head seed: (rel, metrics)}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        md = DIR_RE.match(os.path.basename(d))
        if not md or not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        arm, ps, budget, ds, hs = md.group(1), 1 if md.group(2) else 0, md.group(3), md.group(4), int(md.group(5))
        m = json.load(open(os.path.join(d, "metrics.json")))
        rel = os.path.relpath(d, REPO)
        cache = f"partC_{arm}{'_ps1' if ps else ''}_{budget}"          # the PHOENIX-2014 records name the cache without _phoenix
        bad = [f"{k}={m.get(k)!r}" for k, ok in (("kind", m.get("kind") == "full_run"),
                                                 ("dataset", m.get("dataset") == DATASETS[ds][0]),
                                                 ("seed", m.get("seed") == hs),
                                                 ("encoder", str(m.get("encoder", "")).split(" ")[0] in (cache, f"{cache}_{ds}"))) if not ok]
        key = (budget, ds, arm, ps)
        if bad or hs not in HEAD_SEEDS:
            problems.append(f"{rel}: inconsistent ({', '.join(bad) or 'unexpected head seed'})")
        elif m.get("best_dev_wer") is None:
            problems.append(f"{rel}: no best_dev_wer in metrics.json")
        elif hs in runs.setdefault(key, {}):
            problems.append(f"{rel}: second finished run (first: {runs[key][hs][0]})")
        else:
            runs[key][hs] = (rel, m)
    return runs, problems


def collect_probes(root):
    probes, problems = {}, []          # (arm, pretraining seed) -> (rel, map)
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        mp = PROBE_RE.match(os.path.basename(d))
        if not mp or not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        key = (mp.group(1), 1 if mp.group(2) else 0)
        if key in probes:
            problems.append(f"{os.path.relpath(d, REPO)}: second 1M probe (first: {probes[key][0]})")
        else:
            probes[key] = (os.path.relpath(d, REPO), json.load(open(os.path.join(d, "metrics.json")))["map"])
    return probes, problems


class Design:
    def __init__(self, runs, seeds=None):
        self.runs = runs
        self.seeds = seeds or SEEDS            # Addendum 3 descriptive mode: P-C and P-D' seed 0 only

    def missing(self, budget, ds, arm, seeds=None):
        seeds = self.seeds[arm] if seeds is None else seeds
        return [f"{NAMES[arm]} seed {ps} {budget} {DATASETS[ds][1]} head {h}" for ps in seeds for h in HEAD_SEEDS
                if h not in self.runs.get((budget, ds, arm, ps), {})]

    def vals(self, budget, ds, arm, seeds=None):
        seeds = self.seeds[arm] if seeds is None else seeds
        return [self.runs[(budget, ds, arm, ps)][h][1]["best_dev_wer"] for ps in seeds for h in HEAD_SEEDS]

    def seed_means(self, budget, ds, arm, seeds=None):
        seeds = self.seeds[arm] if seeds is None else seeds
        return {ps: float(np.mean(self.vals(budget, ds, arm, (ps,)))) for ps in seeds}


DESC = "one pretraining seed, descriptive"
DESCRIBE_PRIMARY = {"within": "within m", "pDprime_better": "P-C deficit beyond m, P-D' runs all lower",
                    "pC_better": "P-C ahead beyond m, P-C runs all lower", "unclear": "beyond m, no complete separation"}
DESCRIBE_SECONDARY = {"no effect": "within m", "helps": "P-C ahead beyond m, P-C runs all lower",
                      "hurts": "P-C behind beyond m, P-A' runs all lower", "unclear": "beyond m, no complete separation"}


def deficit_note(cats, cov_ok):
    """Addendum 3, item 2: with seed 1 not run, a P-C deficit (d > m with complete separation, the section 3 category
    pDprime_better) is described, not read; without the coverage condition it is 'not separable from target coverage'."""
    defs = [DATASETS[ds][1] for ds, c in cats.items() if c == "pDprime_better"]
    out = [f"All results in this section: {DESC}; no pre-registered reading is claimed."]
    if defs:
        out.append(f"P-C deficit on {' and '.join(defs)}: " + ("not separable from target coverage (coverage condition "
                   "not met)." if not cov_ok else "described only (one pretraining seed)."))
    return out + [""]


def fmt_runs(v):
    return f"{np.mean(v):.2f} (n={len(v)}; {min(v):.2f}-{max(v):.2f})"


def fmt_seeds(sm):
    return ", ".join(f"seed {ps}: {v:.2f}" for ps, v in sm.items())


def report(root, h_seconds, cov):
    runs, problems = collect(root)
    probes, pproblems = collect_probes(root)
    if problems or pproblems:
        sys.exit("ERROR: inconsistent runs:\n  " + "\n  ".join(problems + pproblems))
    seq = sequential_rule(Design(runs))
    seed1_in = not [x for ds in DATASETS for arm in ("pC", "pDprime") for x in Design(runs).missing("3M", ds, arm, (1,))]
    desc = not seed1_in and seq["decision"] == "seed 1 not run"        # Addendum 3, item 2
    D = Design(runs, {**SEEDS, "pC": (0,), "pDprime": (0,)} if desc else SEEDS)
    lab = " (one pretraining seed, descriptive)" if desc else ""
    cov_ok, ratios = cov
    rep = SECONDS_53H / h_seconds
    L = ["# Size-matched 2x2 statistics (pre-registered)", "",
         "Generated by `scripts/pc_stats.py` from metrics.json files; rule: `prereg/pc_decision_rule.md` (CONFIRMED "
         "2026-11-12, Addenda 1-3). Dev WER of the best dev epoch, %, lower is better. Margins m = "
         f"{MARGIN['csl']} (CSL-Daily), {MARGIN['phoenix']} (PHOENIX-2014). H = {h_seconds:.2f} s = {h_seconds / 3600:.4f} h.",
         "", f"Coverage condition (section 2): **{'met' if cov_ok else 'NOT met'}** "
         f"({', '.join(f'{k} {r:.2f}' for k, r in ratios.items())}).", "",
         "## Sequential seed rule (Addendum 3)", ""]
    if seq["decision"] == "not yet decidable":
        L += [f"Not yet decidable (missing {len(seq['missing'])} seed-0 runs, e.g. {'; '.join(seq['missing'][:4])}).", ""]
    else:
        L += ["| dataset | mean(P-C) - mean(P-D'), seed 0 | every P-D' run better | 2 x largest Part C seed spread | "
              "condition met |", "|---|---|---|---|---|"]
        L += [f"| {DATASETS[ds][1]} | {seq[ds]['d_pC_minus_pDprime']:+.2f} | {'yes' if seq[ds]['every_pDprime_run_better'] else 'no'}"
              f" | {seq[ds]['threshold']} | {'yes' if seq[ds]['condition_met'] else 'no'} |" for ds in DATASETS]
        L += ["", f"**Decision: {seq['decision']}** (seed 1 is skipped only if the condition is met on both datasets).", ""]
    if desc:
        L += [f"Seed 1 was not run: sections 3-6 below use the seed-0 runs only. **Every result is {DESC}; no "
              "pre-registered reading is claimed.**", ""]
    elif not seed1_in:
        L += ["Sections 3, 4 and 6 need the seed-1 runs of P-C and P-D' (the confirmed design) and are not available "
              "until they are in.", ""]

    # section 3
    L += [f"## 3. Primary: P-C vs P-D' at matched size (3M){lab}", ""]
    miss = [x for ds in DATASETS for arm in ("pC", "pDprime", "pBprime") for x in D.missing("3M", ds, arm)]
    if miss:
        L += [f"Not available (missing {len(miss)} runs, e.g. {'; '.join(miss[:4])}).", ""]
    else:
        cats, obj, ps_ = {}, {}, []
        L += ["| dataset | P-C | P-D' | d = P-C - P-D' | m | complete separation | P-B' - P-D' | >= 2m | "
              f"exact perm. p | {'description' if desc else 'category'} |", "|---|---|---|---|---|---|---|---|---|---|"]
        for ds in DATASETS:
            pc, pdp, pbp = D.vals("3M", ds, "pC"), D.vals("3M", ds, "pDprime"), D.vals("3M", ds, "pBprime")
            d, cats[ds] = primary_dataset(pc, pdp, MARGIN[ds])
            eff = float(np.mean(pbp) - np.mean(pdp))
            obj[ds] = eff >= OBJECTIVE_FACTOR * MARGIN[ds] - EPS
            _, p, total = e6.exact_permutation_test(pc, pdp)
            ps_.append(p)
            sep = "P-D' lower" if lower_all(pdp, pc) else "P-C lower" if lower_all(pc, pdp) else "no"
            L.append(f"| {DATASETS[ds][1]} | {fmt_runs(pc)} | {fmt_runs(pdp)} | {d:+.2f} | {MARGIN[ds]} | {sep} | "
                     f"{eff:+.2f} | {'yes' if obj[ds] else 'no'} | {p:.4f} ({total}) | "
                     f"{DESCRIBE_PRIMARY[cats[ds]] if desc else cats[ds]} |")
        L += ["", "Holm over the two datasets (descriptive; runs nested within pretraining seeds): " +
              ", ".join(f"{DATASETS[ds][1]} {h:.4f}" for ds, h in zip(DATASETS, holm(ps_))), "",
              "Pretraining-seed means: " + "; ".join(
                  f"{DATASETS[ds][1]} P-C {fmt_seeds(D.seed_means('3M', ds, 'pC'))}, "
                  f"P-D' {fmt_seeds(D.seed_means('3M', ds, 'pDprime'))}" for ds in DATASETS), "",
              *(deficit_note(cats, cov_ok) if desc else [f"**Primary reading: {primary_reading(cats, obj, cov_ok)}**", ""])]

    # section 4
    L += ["## 4. Interaction at H (descriptive; " + ("one pretraining seed for every arm)" if desc else
                                                       "one pretraining seed for the pixel arms)"), ""]
    miss = [x for ds in DATASETS for arm in ("pC", "pDprime", "pAprime", "pBprime") for x in D.missing("3M", ds, arm)]
    if miss:
        L += [f"Not available (missing {len(miss)} runs).", ""]
    else:
        L += ["I_H = (P-D' - P-C) - (P-B' - P-A'), run means, dev WER, as written in the prereg. In WER (lower is better) "
              "a NEGATIVE I_H means sign video lowers the pose objective's WER more than the pixel objective's "
              "(the prereg's sign label is reversed for WER; see Addendum 2).", "",
              "| dataset | P-D' - P-C | P-B' - P-A' | I_H | m |", "|---|---|---|---|---|"]
        for ds in DATASETS:
            v = {a: D.vals("3M", ds, a) for a in ("pC", "pDprime", "pAprime", "pBprime")}
            L.append(f"| {DATASETS[ds][1]} | {np.mean(v['pDprime']) - np.mean(v['pC']):+.2f} | "
                     f"{np.mean(v['pBprime']) - np.mean(v['pAprime']):+.2f} | "
                     f"{interaction(v['pDprime'], v['pC'], v['pBprime'], v['pAprime']):+.2f} | {MARGIN[ds]} |")
        L.append("")

    # section 5
    L += [f"## 5. Corpus size (descriptive; P-B vs P-B' rests on one pretraining seed of P-B'){lab}", "",
          f"Every arm sees 3M clips: at H each clip is repeated {rep:.3f}x more often than at 53.7 h, so a difference "
          "mixes corpus size with repetition and is not attributed to either alone.", ""]
    rows = []
    for ds in DATASETS:
        for big, small in (("pD", "pDprime"), ("pB", "pBprime")):
            if D.missing("3M", ds, big) or D.missing("3M", ds, small):
                rows.append(f"| {DATASETS[ds][1]} | {NAMES[small]} - {NAMES[big]} | not available | | | |")
                continue
            a, b = D.vals("3M", ds, small), D.vals("3M", ds, big)
            _, p, total = e6.exact_permutation_test(a, b)
            rows.append(f"| {DATASETS[ds][1]} | {NAMES[small]} - {NAMES[big]} | {fmt_runs(a)} vs {fmt_runs(b)} | "
                        f"{np.mean(a) - np.mean(b):+.2f} | {p:.4f} ({total}) | {fmt_seeds(D.seed_means('3M', ds, small))}"
                        f" / {fmt_seeds(D.seed_means('3M', ds, big))} |")
    L += ["| dataset | comparison (H - 53.7 h) | runs | diff | exact perm. p | pretraining-seed means (H / 53.7 h) |",
          "|---|---|---|---|---|---|"] + rows + [""]

    # section 6
    L += [f"## 6. Secondary: P-C vs P-A' at matched size (3M){lab}", ""]
    miss = [x for ds in DATASETS for arm in ("pC", "pAprime") for x in D.missing("3M", ds, arm)]
    if miss:
        L += [f"Not available (missing {len(miss)} runs).", ""]
    else:
        cats = {}
        L += [f"| dataset | P-A' | P-C | d' = P-A' - P-C | m | complete separation | {'description' if desc else 'category'} |",
              "|---|---|---|---|---|---|---|"]
        for ds in DATASETS:
            pap, pc = D.vals("3M", ds, "pAprime"), D.vals("3M", ds, "pC")
            d, cats[ds] = secondary_dataset(pap, pc, MARGIN[ds])
            sep = "P-C lower" if lower_all(pc, pap) else "P-A' lower" if lower_all(pap, pc) else "no"
            L.append(f"| {DATASETS[ds][1]} | {fmt_runs(pap)} | {fmt_runs(pc)} | {d:+.2f} | {MARGIN[ds]} | {sep} | "
                     f"{DESCRIBE_SECONDARY[cats[ds]] if desc else cats[ds]} |")
        L += ["", f"All results in this section: {DESC}; no pre-registered reading is claimed." if desc else
              f"**Secondary reading: {secondary_reading(cats)}**", ""]

    # section 9
    L += ["## 9. Pass-matched secondary at 1M (descriptive; the 3M comparison stays primary)", "",
          "Dev-cv probe at 1M (macro-mAP):", "", "| run | probe | mAP |", "|---|---|---|"]
    for arm in ("pAprime", "pBprime", "pC", "pDprime"):
        for ps in D.seeds[arm]:
            rel, v = probes.get((arm, ps), ("not available", None))
            L.append(f"| {NAMES[arm]} seed {ps} | {rel} | {'' if v is None else f'{v:.4f}'} |")
    pd3 = {ps_: [json.load(open(f))["map"] for f in sorted(glob.glob(os.path.join(root, f"*_probe_pD{suf}_3M", "metrics.json")))]
           for ps_, suf in ((0, ""), (1, "_ps1"))}                  # 20261024_probe_pD_3M, 20261026_probe_pD_ps1_3M
    if all((a, ps) in probes for a in ("pC", "pDprime") for ps in (0, 1)):
        mc = np.mean([probes[("pC", ps)][1] for ps in (0, 1)])
        md = np.mean([probes[("pDprime", ps)][1] for ps in (0, 1)])
        L += ["", f"P-C vs P-D' at 1M, mean of 2 pretraining runs each: {mc:.4f} vs {md:.4f} (diff {mc - md:+.4f})."]
        if all(len(v) == 1 for v in pd3.values()):
            L.append(f"P-D at 3M (53.7 h): seed 0 {pd3[0][0]:.4f}, seed 1 {pd3[1][0]:.4f}, mean "
                     f"{(pd3[0][0] + pd3[1][0]) / 2:.4f} vs P-D' at 1M (H), mean of 2: {md:.4f}.")
    L += ["", "Frozen WER at 1M (\"one pretraining seed\": P-C seed 0 and P-D' seed 0):", "",
          "| dataset | comparison | runs | diff | m | within m |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        if D.missing("1M", ds, "pC", (0,)) or D.missing("1M", ds, "pDprime", (0,)):
            L.append(f"| {DATASETS[ds][1]} | P-C - P-D' (1M) | not available | | | |")
        else:
            a, b = D.vals("1M", ds, "pC", (0,)), D.vals("1M", ds, "pDprime", (0,))
            d = float(np.mean(a) - np.mean(b))
            L.append(f"| {DATASETS[ds][1]} | P-C - P-D' (1M) | {fmt_runs(a)} vs {fmt_runs(b)} | {d:+.2f} | {MARGIN[ds]} | "
                     f"{'yes' if abs(d) <= MARGIN[ds] + EPS else 'no'} |")
        if D.missing("1M", ds, "pDprime", (0,)) or D.missing("3M", ds, "pD"):
            L.append(f"| {DATASETS[ds][1]} | P-D' (H, 1M) - P-D (53.7 h, 3M) | not available | | | |")
        else:
            a, b = D.vals("1M", ds, "pDprime", (0,)), D.vals("3M", ds, "pD")
            d = float(np.mean(a) - np.mean(b))
            L.append(f"| {DATASETS[ds][1]} | P-D' (H, 1M) - P-D (53.7 h, 3M) | {fmt_runs(a)} vs {fmt_runs(b)} | "
                     f"{d:+.2f} | {MARGIN[ds]} | {'yes' if abs(d) <= MARGIN[ds] + EPS else 'no'} |")
    L += ["", "## Runs", "", "| budget | dataset | arm | pretraining seed | head seed | dev WER | results path |",
          "|---|---|---|---|---|---|---|"]
    for key in sorted(runs):
        for h in sorted(runs[key]):
            rel, m = runs[key][h]
            L.append(f"| {key[0]} | {DATASETS[key[1]][1]} | {NAMES[key[2]]} | {key[3]} | {h} | {m['best_dev_wer']:.2f} | {rel} |")
    return "\n".join(L) + "\n"


def d3(date, root):
    out = pc_subset_check.checks(date, root)
    pc = pc_subset_check.probe(f"{date}_probe_pC_500k", root)[0]
    pap = pc_subset_check.probe(f"{date}_probe_pAprime_500k", root)[0]
    held, mid = resource_rule(pc, pap)
    out["resource_rule_A2"] = {"pC_500k": pc, "pAprime_500k": pap, "pD_500k": PD_500K, "pD_500k_reference": PD_500K_REF,
                               "midpoint": mid, "pC_below_midpoint": held,
                               "consequence": ("P-C seed 1 and P-D' seed 1 are not started without the human's decision; "
                                               "the seed-0 runs are completed" if held else "no restriction")}
    ec = out.get("early_check")
    out["section_7"] = ("missing early-check record" if ec is None else
                        "passed" if ec["passed"] else
                        "FAILED: P-D', the seed-1 runs and all feature extractions and heads are not started; the human decides")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3", action="store_true")
    ap.add_argument("--sequential", action="store_true", help="Addendum 3 sequential seed rule only (JSON)")
    ap.add_argument("--date", help="campaign date (with --d3)")
    ap.add_argument("--out", default=os.path.join("results", "journal", "pc_stats.md"))
    ap.add_argument("--results-root", default=RES, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.d3:
        if not a.date:
            sys.exit("--d3 needs --date")
        print(json.dumps(d3(a.date, a.results_root), indent=1))
        return
    if a.sequential:
        runs, problems = collect(a.results_root)
        if problems:
            sys.exit("ERROR: inconsistent runs:\n  " + "\n  ".join(problems))
        print(json.dumps(sequential_rule(Design(runs)), indent=1))
        return
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    h = json.load(open(os.path.join(REPO, H_SUMMARY)))["H_seconds"]
    cov = coverage_met(*(json.load(open(os.path.join(REPO, p))) for p in COVERAGE_JSON))
    text = report(a.results_root, h, cov)
    with open(out, "x", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
