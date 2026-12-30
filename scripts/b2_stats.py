#!/usr/bin/env python3
"""B2 statistics: the registered comparisons, computed exactly as written. READS WER.

Registration: prereg/b2_matched_settings_OSF.md (OSF y5v8t, 2026-12-04) with Addendum 1 (prereg/b2_addendum_20261203_OSF.md)
and Addendum 3 (prereg/b2_addendum3_20261207_OSF.md); full plan prereg/b2_matched_settings.md sections 2-6 and 8.
Run it ONLY under the reading procedure (CLAUDE.md Decision log 2026-12-03, third round): a block is read only when every
one of its runs has a finished record (the gate below = scripts/b2_block_complete.py), Block E only after the new-seed
check, and the record is reported to the human before any manuscript change.

Usage: python scripts/b2_stats.py <run-date YYYYMMDD> <block> [--record-root DIR]
  1a  Comparison 1, objective at matched settings (Sign-Pix-M vs Sign-Pose; CSL-Daily + PHOENIX-2014)
  1b  Comparison 2, corpus at matched settings (Kin-Pix-M vs Sign-Pix-M)            needs 1a complete
  2   readout test at the grid: objective and corpus (PHOENIX-2014 dev)             needs 1a, 1b complete
  3   Block E: new-seed check, then frozen SignRep vs rescaled ResNet18 at 10/15/20% and the published-recipe 10% rule
  4   readout test at stage 3: objective (PHOENIX-2014 dev)                         needs 1a complete
  cr  crop arm (OSF Addendum 2): (a) Kin-Pix-M vs Sign-Pix-C with Comparison 2's B; (b) framing, descriptive.
      needs --crop-date (date of the crop arm's runs), blocks 1a and 1b complete AND already read (their records
      exist under --record-root), and all 18 crop heads finished
Writes <record-root>/<today>_b2_stats_block<block>/record.{json,md} (refuses to overwrite; default results/journal).

Exactness: every WER is recorded at 0.1 precision and is converted to an exact fraction (integer tenths); all means,
differences, margins (3.02 / 1.66), B and 2B are compared as fractions, never as floats. Unit of analysis: the
pretraining-seed mean (mean dev WER over head seeds 0-2); an arm's mean is the mean of its pretraining-seed means.
Exact permutation p over individual runs is robustness to head-seed noise only (no significance level). Dev decides;
test is reported with the same quantities, no category.
"""
import argparse, datetime, glob, hashlib, importlib.util, itertools, json, os, re, subprocess, sys
from fractions import Fraction as F

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "journal")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- fixed by the registration (never recomputed) -------------------------------------------------------------------
MARGIN = {"csl": F("3.02"), "phoenix": F("1.66")}       # exact constants (B2 section 3; Addendum 1 section 1.2)
READOUT_MARGIN = F("1.66")                              # A5, PHOENIX-2014
FLOOR = F(10)                                           # A5 floor rule: both arms > 10 dev WER worse than at the latent
STOP = {"p10": (F("54.9"), F("1.68")), "p15": (F("49.63"), F("1.53"))}   # new-seed check (B2 section 0.2.1.5)
PUBLISHED_R18_P10 = os.path.join(RES, "p10_published_resnet18_perseed.json")   # commit 742d932, before any Block E WER
DS = {"csl": "CSL-Daily", "phoenix": "phoenix2014"}
LABEL = {"csl": "CSL-Daily", "phoenix": "PHOENIX-2014"}
NAMES = {"pBm": "Sign-Pix-M", "pAm": "Kin-Pix-M", "pD": "Sign-Pose", "pB": "Sign-Pix", "pA": "Kin-Pix"}
HEADS = (0, 1, 2)
PSEEDS = (0, 1, 2)
# Original-settings arms (Part C, two pretraining seeds) and Sign-Pose seeds 0-1: pc_stats' validated collector.
ORIG_RE = re.compile(r"^\d{8}_partC_(pA|pB|pD)(_ps1)?_3M_frozen_(csl|phoenix)_s(\d)$")
# Block E reference runs that already exist (B2 section 6)
E_SIGNREP_EXISTING = {"p15": {3: "20261017_e1a_signrep_frozen_p15_s3", 4: "20261017_e1a_signrep_frozen_p15_s4"},
                      "p20": {s: f"20261017_e1c_signrep_frozen_p20_s{s}" for s in range(5)}}


class ReadError(Exception):
    pass


# --- exact arithmetic (pure; tests/test_b2_stats.py) -----------------------------------------------------------------
def tenths(x):
    """A WER recorded at 0.1 precision as an exact fraction; refuses anything else."""
    t = round(float(x) * 10)
    if abs(float(x) * 10 - t) > 1e-6:
        raise ReadError(f"WER {x!r} is not at 0.1 precision")
    return F(t, 10)


def mean(xs):
    xs = list(xs)
    return sum(xs, F(0)) / len(xs)


def seed_means(runs):
    """runs: {pretraining seed: {head seed: wer}} -> {pretraining seed: exact mean over head seeds 0-2}."""
    out = {}
    for ps, heads in runs.items():
        if sorted(heads) != list(HEADS):
            raise ReadError(f"pretraining seed {ps}: head seeds {sorted(heads)}, expected {list(HEADS)}")
        out[ps] = mean(tenths(heads[h]) for h in HEADS)
    return out


def arm_mean(sm):
    return mean(sm.values())


def below_all(lower, higher):
    """Complete separation: every value of `lower` is below every value of `higher` (strict)."""
    return max(lower) < min(higher)


def comparison1(pixm, pose):
    """B2 section 4, Comparison 1. pixm/pose: {ds: {ps: seed mean}}. Delta_obj = mean(Sign-Pix-M) - mean(Sign-Pose)."""
    per = {}
    for ds in ("csl", "phoenix"):
        d = arm_mean(pixm[ds]) - arm_mean(pose[ds])
        sep = below_all(pose[ds].values(), pixm[ds].values())
        per[ds] = {"delta": d, "separated": sep, "meets_margin": d >= MARGIN[ds], "margin": MARGIN[ds]}
    if all(p["separated"] and p["meets_margin"] for p in per.values()):
        cat = "HOLDS"
    elif all(p["delta"] > 0 for p in per.values()):
        cat = "PARTIAL"
    else:
        cat = "FAILS"
    return cat, per


def b_value(c1_cat, c1_per, orig_pb, orig_pose):
    """B per dataset: 0.25 x Delta_obj if Comparison 1 HOLDS or PARTIAL; else 0.25 x (mean(Sign-Pix) - mean(Sign-Pose))."""
    out = {}
    for ds in ("csl", "phoenix"):
        if c1_cat in ("HOLDS", "PARTIAL"):
            out[ds] = {"B": c1_per[ds]["delta"] / 4, "source": "0.25 x Delta_obj (matched settings)"}
        else:
            out[ds] = {"B": (arm_mean(orig_pb[ds]) - arm_mean(orig_pose[ds])) / 4,
                       "source": "0.25 x (mean(Sign-Pix) - mean(Sign-Pose)) (original settings; Comparison 1 FAILS)"}
    return out


def corpus_rule(kin, pix, B, datasets):
    """Comparison 2 (and the grid corpus comparison on one dataset). kin/pix: {ds: {ps: seed mean}}; B: {ds: Fraction}.
    Delta_corp = mean(Kin-Pix-M) - mean(Sign-Pix-M), positive = sign video better.
    Returns (category, per-dataset details). B <= 0 on a dataset -> no category (descriptive)."""
    per = {}
    for ds in datasets:
        mk = arm_mean(kin[ds])
        d = mk - arm_mean(pix[ds])
        worst = max(mk - v for v in pix[ds].values())        # largest amount by which a Sign-Pix-M seed mean is below mean(Kin)
        per[ds] = {"delta": d, "B": B[ds], "twoB": 2 * B[ds], "within_B": d <= B[ds],
                   "max_pix_seed_below_kin_mean": worst, "no_seed_beyond_2B": worst <= 2 * B[ds],
                   "separated_pix_better": below_all(pix[ds].values(), kin[ds].values())}
    nonpos = [ds for ds in datasets if B[ds] <= 0]
    if nonpos:
        if len(nonpos) == len(datasets):
            return "DESCRIPTIVE (B <= 0)", per
        return f"NEEDS HUMAN (B <= 0 on {', '.join(nonpos)} only; the registration says 'descriptive, no category')", per
    if all(p["within_B"] and p["no_seed_beyond_2B"] for p in per.values()):
        return "NO CORPUS GAIN DETECTED", per
    if any((not p["within_B"]) and p["separated_pix_better"] for p in per.values()):
        return "CORPUS GAIN", per
    return "INCONCLUSIVE", per


def readout_objective(pixm_r, pose_r, pixm_lat, pose_lat):
    """A5 at one readout R (PHOENIX-2014 dev). Floor first; then HOLDS / REDUCED / VANISHES."""
    worse = {"Sign-Pix-M": arm_mean(pixm_r) - arm_mean(pixm_lat), "Sign-Pose": arm_mean(pose_r) - arm_mean(pose_lat)}
    d = arm_mean(pixm_r) - arm_mean(pose_r)
    sep = below_all(pose_r.values(), pixm_r.values())
    det = {"delta": d, "separated": sep, "meets_margin": d >= READOUT_MARGIN, "worse_than_latent": worse}
    if all(v > FLOOR for v in worse.values()):
        return "UNINFORMATIVE (FLOOR)", det
    if sep and d >= READOUT_MARGIN:
        return "HOLDS", det
    if d > 0:
        return "REDUCED", det
    return "VANISHES", det


def grid_corpus(kin_g, pix_g, kin_lat, pix_lat, B_phoenix):
    """A5 corpus comparison at the grid (PHOENIX-2014 dev). Floor first, then the corpus rule with Comparison 2's B."""
    worse = {"Kin-Pix-M": arm_mean(kin_g) - arm_mean(kin_lat), "Sign-Pix-M": arm_mean(pix_g) - arm_mean(pix_lat)}
    cat, per = corpus_rule({"phoenix": kin_g}, {"phoenix": pix_g}, {"phoenix": B_phoenix}, ("phoenix",))
    per["phoenix"]["worse_than_latent"] = worse
    if all(v > FLOOR for v in worse.values()):
        return "UNINFORMATIVE (FLOOR)", per
    return cat, per


def block_e_fraction(signrep, r18):
    """A6, one fraction: lists of dev WER (5 vs 5). Complete separation decides; otherwise no detectable difference."""
    s, r = [tenths(x) for x in signrep], [tenths(x) for x in r18]
    if below_all(s, r):
        return "FROZEN AHEAD"
    if below_all(r, s):
        return "END-TO-END AHEAD"
    return "NO DETECTABLE DIFFERENCE"


def new_seed_check(runs):
    """runs: {(fraction, seed): dev WER} of the 8 new frozen SignRep runs -> list of failures (STOP if non-empty)."""
    fails = []
    for (frac, seed), wer in sorted(runs.items()):
        ref, lim = STOP[frac]
        if abs(tenths(wer) - ref) > lim:
            fails.append({"fraction": frac, "seed": seed, "dev_wer": float(wer), "published_mean": float(ref),
                          "limit": float(lim), "difference": float(tenths(wer) - ref)})
    return fails


def perm(a, b):
    """Exact two-sided permutation test over all relabelings (scripts/e6_stats.py, tested). Floats: robustness only."""
    obs, p, n = _load("e6_stats").exact_permutation_test([float(x) for x in a], [float(x) for x in b])
    return {"diff": round(float(obs), 4), "p": round(float(p), 4), "relabelings": n}


# --- collection (validated; values are read only here) ---------------------------------------------------------------
def _finished(root, date, name):
    """The one finished record of config <name> (original folder or an infrastructure rerun _r<k>)."""
    cands = sorted(glob.glob(os.path.join(root, f"{date}_{name}")) + glob.glob(os.path.join(root, f"{date}_{name[:-3]}_r*_s{name[-1]}")))
    done = [c for c in cands if os.path.isfile(os.path.join(c, "metrics.json"))
            and json.load(open(os.path.join(c, "metrics.json"))).get("kind") in (None, "full_run")]
    if len(done) != 1:
        raise ReadError(f"{name}: {len(done)} finished records among {[os.path.basename(c) for c in cands] or 'none'}")
    return done[0]


def _check_config(run_dir, name):
    """The run's own config.yaml must match the committed config in dataset, random_seed and feature_root."""
    want = yaml.safe_load(open(os.path.join(REPO, "configs", "journal", name + ".yaml")))
    got_f = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(got_f):
        raise ReadError(f"{os.path.basename(run_dir)}: no config.yaml")
    got = yaml.safe_load(open(got_f))
    for k in ("dataset", "random_seed"):
        if got.get(k) != want.get(k):
            raise ReadError(f"{os.path.basename(run_dir)}: {k} {got.get(k)!r} != config {want.get(k)!r}")
    fr = lambda c: (c.get("feeder_args") or {}).get("feature_root")
    if fr(got) != fr(want):
        raise ReadError(f"{os.path.basename(run_dir)}: feature_root {fr(got)!r} != config {fr(want)!r}")


def _record(run_dir, name, head):
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    if m.get("seed") != head:
        raise ReadError(f"{os.path.basename(run_dir)}: metrics seed {m.get('seed')} != head seed {head}")
    if m.get("best_dev_wer") is None or m.get("test_wer") is None:
        raise ReadError(f"{os.path.basename(run_dir)}: best_dev_wer or test_wer missing")
    curve = m.get("dev_wer_by_epoch") or []
    flags = []
    if curve and m.get("best_epoch") == len(curve) - 1:
        flags.append("best dev epoch = last epoch (flagged, not extended)")
    if m["best_dev_wer"] >= 95:
        flags.append("divergence: best dev WER >= 95 (kept)")
    if any(not np.isfinite(x) for x in curve):
        flags.append("non-finite dev WER in the curve")
    return {"run": os.path.relpath(run_dir, REPO), "config": name, "dev": m["best_dev_wer"], "test": m["test_wer"],
            "best_epoch": m.get("best_epoch"), "flags": flags}


def collect_b2(root, date, arm, ds, readout=""):
    """{ps: {head: record}} for a B2 arm (readout '' = pooled latent, 'grid2x2_' or 'stage3_')."""
    seeds = (2,) if (arm == "pD" and not readout) else PSEEDS
    out = {}
    for ps in seeds:
        for h in HEADS:
            name = f"b2_{arm}_ps{ps}_3M_{readout}frozen_{ds}_s{h}"
            d = _finished(root, date, name)
            _check_config(d, name)
            out.setdefault(ps, {})[h] = _record(d, name, h)
    return out


def collect_orig(root):
    """Part C original-settings arms: {(arm, ds): {ps: {head: record}}}, two pretraining seeds each."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*_partC_*_3M_frozen_*_s*"))):
        mm = ORIG_RE.match(os.path.basename(d))
        if not mm or not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        arm, ps, ds, h = mm.group(1), 1 if mm.group(2) else 0, mm.group(3), int(mm.group(4))
        m = json.load(open(os.path.join(d, "metrics.json")))
        cache = f"partC_{arm}{'_ps1' if ps else ''}_3M"
        if m.get("kind") != "full_run" or m.get("dataset") != DS[ds] or m.get("seed") != h \
                or str(m.get("encoder", "")).split(" ")[0] not in (cache, f"{cache}_{ds}"):
            raise ReadError(f"{os.path.basename(d)}: inconsistent record")
        slot = out.setdefault((arm, ds), {}).setdefault(ps, {})
        if h in slot:
            raise ReadError(f"{os.path.basename(d)}: second finished run for {arm} ps{ps} {ds} s{h}")
        slot[h] = _record(d, os.path.basename(d), h)
    for arm in ("pA", "pB", "pD"):
        for ds in DS:
            got = {ps: sorted(v) for ps, v in out.get((arm, ds), {}).items()}
            if got != {0: list(HEADS), 1: list(HEADS)}:
                raise ReadError(f"original arm {arm} {ds}: runs {got}, expected seeds 0-1 x heads 0-2")
    return out


def values(runs, split="dev"):
    """{ps: {head: record}} -> {ps: {head: wer}}"""
    return {ps: {h: r[split] for h, r in heads.items()} for ps, heads in runs.items()}


def flat(runs, split="dev"):
    return [r[split] for ps in sorted(runs) for h, r in sorted(runs[ps].items())]


def merged_pose(orig, b2_pd2, ds):
    """Sign-Pose = seeds 0-1 (Part C) + seed 2 (B2): all completed pretraining seeds (B2 section 3)."""
    return {**orig[("pD", ds)], **b2_pd2}


# --- gate -----------------------------------------------------------------------------------------------------------
def gate(root, date, blocks):
    """Every listed block complete (same logic as scripts/b2_block_complete.py, on `root`)."""
    exp = _load("b2_block_complete").expected
    for b in blocks:
        for n in exp(b):
            _finished(root, date, n)


# --- the blocks ------------------------------------------------------------------------------------------------------
def _fmt(x):
    return None if x is None else (f"{float(x):.4f} (= {x.numerator}/{x.denominator})" if isinstance(x, F) else x)


def _sm_table(runs_by_arm, split):
    return {NAMES[a]: {str(ps): _fmt(v) for ps, v in seed_means(values(r, split)).items()} | {"arm mean": _fmt(arm_mean(seed_means(values(r, split))))}
            for a, r in runs_by_arm.items()}


def block_1a(root, date):
    orig = collect_orig(root)
    out, inputs = {"datasets": {}}, []
    pixm_sm, pose_sm, pixm_sm_t, pose_sm_t = {}, {}, {}, {}
    for ds in DS:
        pixm = collect_b2(root, date, "pBm", ds)
        pose = merged_pose(orig, collect_b2(root, date, "pD", ds), ds)
        for r in (pixm, pose, orig[("pB", ds)]):
            inputs += [x for h in r.values() for x in h.values()]
        pixm_sm[ds], pose_sm[ds] = seed_means(values(pixm)), seed_means(values(pose))
        pixm_sm_t[ds], pose_sm_t[ds] = seed_means(values(pixm, "test")), seed_means(values(pose, "test"))
        pb = seed_means(values(orig[("pB", ds)]))
        s3m = (arm_mean(pb) - arm_mean(pixm_sm[ds])) / (arm_mean(pb) - arm_mean(pose_sm[ds]))
        out["datasets"][LABEL[ds]] = {
            "seed_means_dev": _sm_table({"pBm": pixm, "pD": pose, "pB": orig[("pB", ds)]}, "dev"),
            "seed_means_test": _sm_table({"pBm": pixm, "pD": pose, "pB": orig[("pB", ds)]}, "test"),
            "s3M (descriptive)": _fmt(s3m),
            "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": perm(flat(pixm), flat(pose)),
            "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), test": perm(flat(pixm, "test"), flat(pose, "test")),
        }
    cat, per = comparison1(pixm_sm, pose_sm)
    _, per_t = comparison1(pixm_sm_t, pose_sm_t)
    out["Comparison 1 (dev, decides)"] = {"category": cat, **{LABEL[d]: {k: _fmt(v) for k, v in p.items()} for d, p in per.items()}}
    out["Comparison 1 quantities on test (reported, no category)"] = {LABEL[d]: {k: _fmt(v) for k, v in p.items()} for d, p in per_t.items()}
    return out, inputs


def _c1(root, date, orig):
    pixm = {ds: seed_means(values(collect_b2(root, date, "pBm", ds))) for ds in DS}
    pose = {ds: seed_means(values(merged_pose(orig, collect_b2(root, date, "pD", ds), ds))) for ds in DS}
    cat, per = comparison1(pixm, pose)
    pb = {ds: seed_means(values(orig[("pB", ds)])) for ds in DS}
    return cat, per, pixm, pose, b_value(cat, per, pb, pose)


def block_1b(root, date):
    orig = collect_orig(root)
    c1cat, _, pixm_sm, _, B = _c1(root, date, orig)
    out, inputs, kin_sm, kin_sm_t, pixm_sm_t = {"Comparison 1 (from block 1a)": c1cat, "datasets": {}}, [], {}, {}, {}
    for ds in DS:
        kin, pixm = collect_b2(root, date, "pAm", ds), collect_b2(root, date, "pBm", ds)
        inputs += [x for r in (kin,) for h in r.values() for x in h.values()]
        kin_sm[ds], kin_sm_t[ds], pixm_sm_t[ds] = seed_means(values(kin)), seed_means(values(kin, "test")), seed_means(values(pixm, "test"))
        out["datasets"][LABEL[ds]] = {
            "seed_means_dev": _sm_table({"pAm": kin, "pBm": pixm}, "dev"),
            "seed_means_test": _sm_table({"pAm": kin, "pBm": pixm}, "test"),
            "B": _fmt(B[ds]["B"]), "B source": B[ds]["source"],
            "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), dev": perm(flat(kin), flat(pixm)),
            "run-level permutation Kin-Pix-M vs Sign-Pix-M (9 vs 9), test": perm(flat(kin, "test"), flat(pixm, "test")),
        }
    Bv = {ds: B[ds]["B"] for ds in DS}
    cat, per = corpus_rule(kin_sm, pixm_sm, Bv, tuple(DS))
    _, per_t = corpus_rule(kin_sm_t, pixm_sm_t, Bv, tuple(DS))
    out["Comparison 2 (dev, decides)"] = {"category": cat, **{LABEL[d]: {k: _fmt(v) for k, v in p.items()} for d, p in per.items()}}
    out["Comparison 2 quantities on test (reported, no category)"] = {LABEL[d]: {k: _fmt(v) for k, v in p.items()} for d, p in per_t.items()}
    return out, inputs


def _readout_block(root, date, kind):
    orig = collect_orig(root)
    ds = "phoenix"
    pixm_lat = seed_means(values(collect_b2(root, date, "pBm", ds)))
    pose_lat = seed_means(values(merged_pose(orig, collect_b2(root, date, "pD", ds), ds)))
    pixm_r, pose_r = collect_b2(root, date, "pBm", ds, kind + "_"), collect_b2(root, date, "pD", ds, kind + "_")
    inputs = [x for r in (pixm_r, pose_r) for h in r.values() for x in h.values()]
    cat, det = readout_objective(seed_means(values(pixm_r)), seed_means(values(pose_r)), pixm_lat, pose_lat)
    out = {"readout": kind, "seed_means_dev": _sm_table({"pBm": pixm_r, "pD": pose_r}, "dev"),
           f"objective at {kind} (PHOENIX-2014 dev)": {"category": cat, **{k: (_fmt(v) if not isinstance(v, dict) else {a: _fmt(w) for a, w in v.items()}) for k, v in det.items()}},
           "run-level permutation Sign-Pix-M vs Sign-Pose (9 vs 9), dev": perm(flat(pixm_r), flat(pose_r))}
    if kind == "grid2x2":
        _, _, _, _, B = _c1(root, date, orig)
        kin_r = collect_b2(root, date, "pAm", ds, "grid2x2_")
        kin_lat = seed_means(values(collect_b2(root, date, "pAm", ds)))
        inputs += [x for h in kin_r.values() for x in h.values()]
        gcat, gper = grid_corpus(seed_means(values(kin_r)), seed_means(values(pixm_r)), kin_lat, pixm_lat, B[ds]["B"])
        p = gper["phoenix"]
        out["seed_means_dev"].update(_sm_table({"pAm": kin_r}, "dev"))
        out["corpus at grid (PHOENIX-2014 dev)"] = {"category": gcat, "B source": B[ds]["source"],
                                                    **{k: (_fmt(v) if not isinstance(v, dict) else {a: _fmt(w) for a, w in v.items()}) for k, v in p.items()}}
        out["run-level permutation Kin-Pix-M vs Sign-Pix-M at grid (9 vs 9), dev"] = perm(flat(kin_r), flat(pixm_r))
    return out, inputs


def block_3(root, date):
    names = lambda pat: {int(n[-1]): n for n in sorted(os.path.splitext(os.path.basename(f))[0]
                                                         for f in glob.glob(os.path.join(REPO, "configs/journal", pat)))}
    rec = lambda name, h: _record(_checked(root, date, name), name, h)
    new = {}
    for frac in ("p10", "p15"):
        for s, n in names(f"b2e_signrep_frozen_{frac}_csl_s*.yaml").items():
            new[(frac, s)] = rec(n, s)
    fails = new_seed_check({k: v["dev"] for k, v in new.items()})
    inputs = list(new.values())
    if fails:
        return {"NEW-SEED CHECK": "FAILED -> STOP: statistics not computed; report both numbers to the human",
                "failures": fails}, inputs
    out = {"NEW-SEED CHECK": "passed (all 8 new frozen SignRep runs within the limits)", "fractions": {}}
    for frac in ("p10", "p15", "p20"):
        sr = {s: new[(frac, s)] for (f, s) in new if f == frac}
        for s, name in E_SIGNREP_EXISTING.get(frac, {}).items():
            d = os.path.join(root, name)
            m = json.load(open(os.path.join(d, "metrics.json")))
            if m.get("kind") != "full_run" or m.get("dataset") != f"CSL-Daily-{frac}" or m.get("seed") != s:
                raise ReadError(f"{name}: inconsistent record")
            sr[s] = _record(d, name, s)
        r18 = {s: rec(n, s) for s, n in names(f"b2e_resnet18_e2e_rescale_{frac}_csl_s*.yaml").items()}
        if sorted(sr) != list(range(5)) or sorted(r18) != list(range(5)):
            raise ReadError(f"{frac}: SignRep seeds {sorted(sr)}, ResNet18 seeds {sorted(r18)}; expected 0-4 each")
        inputs += [r for s, r in sr.items() if (frac, s) not in new] + list(r18.values())
        sd, rd = [sr[s]["dev"] for s in range(5)], [r18[s]["dev"] for s in range(5)]
        st, rt = [sr[s]["test"] for s in range(5)], [r18[s]["test"] for s in range(5)]
        out["fractions"][frac] = {
            "frozen SignRep dev": sd, "rescaled ResNet18 dev": rd, "frozen SignRep test": st, "rescaled ResNet18 test": rt,
            "mean dev SignRep / ResNet18": [_fmt(mean(map(tenths, sd))), _fmt(mean(map(tenths, rd)))],
            "category (dev, decides)": block_e_fraction(sd, rd), "permutation dev (5 vs 5)": perm(sd, rd),
            "separation on test (reported)": block_e_fraction(st, rt), "permutation test (5 vs 5)": perm(st, rt)}
    pub = json.load(open(PUBLISHED_R18_P10))["dev_wer"]
    pub_dev = [pub[k] for k in sorted(pub)]
    sd10 = out["fractions"]["p10"]["frozen SignRep dev"]
    kept = below_all(list(map(tenths, sd10)), list(map(tenths, pub_dev)))
    out["published-recipe 10% rule"] = {
        "published ResNet18 10% dev (seeds 0-2)": pub_dev, "A100 frozen SignRep 10% dev (seeds 0-4)": sd10,
        "outcome": "LEAD KEPT (every new SignRep seed below every published ResNet18 seed)" if kept
                   else "NO DETECTABLE DIFFERENCE AGAINST THE PUBLISHED RECIPE AT 10%",
        "permutation dev (5 vs 3)": perm(sd10, pub_dev)}
    return out, inputs


def block_cr(root, date, crop_date):
    """Crop arm (prereg/c1_signer_crop_OSF.md = Addendum 2, section 3). (a) Delta_crop = mean(Kin-Pix-M) - mean(Sign-Pix-C)
    per dataset, B = B2's Comparison 2 B unchanged, categories as Comparison 2 (corpus_rule). (b) Delta_frame =
    mean(Sign-Pix-M) - mean(Sign-Pix-C), descriptive, with seed ranges."""
    orig = collect_orig(root)
    c1cat, _, pixm_sm, _, B = _c1(root, date, orig)
    out, inputs, kin_sm, crop_sm, kin_sm_t, crop_sm_t = {"Comparison 1 (from block 1a)": c1cat, "datasets": {}}, [], {}, {}, {}, {}
    for ds in DS:
        kin, pixm = collect_b2(root, date, "pAm", ds), collect_b2(root, date, "pBm", ds)
        crop = {}
        for ps in PSEEDS:
            for h in HEADS:
                name = f"cr_pBc_ps{ps}_3M_frozen_{ds}_s{h}"
                crop.setdefault(ps, {})[h] = _record(_checked(root, crop_date, name), name, h)
        inputs += [x for hh in crop.values() for x in hh.values()]
        kin_sm[ds], crop_sm[ds] = seed_means(values(kin)), seed_means(values(crop))
        kin_sm_t[ds], crop_sm_t[ds] = seed_means(values(kin, "test")), seed_means(values(crop, "test"))
        frame = {}
        for split in ("dev", "test"):
            pm, cm = seed_means(values(pixm, split)), seed_means(values(crop, split))
            frame[split] = {"delta_frame": _fmt(arm_mean(pm) - arm_mean(cm)),
                            "Sign-Pix-M seed means range": [_fmt(min(pm.values())), _fmt(max(pm.values()))],
                            "Sign-Pix-C seed means range": [_fmt(min(cm.values())), _fmt(max(cm.values()))]}
        out["datasets"][LABEL[ds]] = {
            "seed_means_dev": _sm_table({"pAm": kin, "pBm": pixm}, "dev") | {"Sign-Pix-C": {str(ps): _fmt(v) for ps, v in crop_sm[ds].items()} | {"arm mean": _fmt(arm_mean(crop_sm[ds]))}},
            "seed_means_test": _sm_table({"pAm": kin, "pBm": pixm}, "test") | {"Sign-Pix-C": {str(ps): _fmt(v) for ps, v in crop_sm_t[ds].items()} | {"arm mean": _fmt(arm_mean(crop_sm_t[ds]))}},
            "B (Comparison 2's)": _fmt(B[ds]["B"]), "B source": B[ds]["source"],
            "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), dev": perm(flat(kin), flat(crop)),
            "run-level permutation Kin-Pix-M vs Sign-Pix-C (9 vs 9), test": perm(flat(kin, "test"), flat(crop, "test")),
            "(b) framing, descriptive (no category)": frame,
        }
    Bv = {ds: B[ds]["B"] for ds in DS}
    cat, per = corpus_rule(kin_sm, crop_sm, Bv, tuple(DS))
    _, per_t = corpus_rule(kin_sm_t, crop_sm_t, Bv, tuple(DS))
    rename = lambda p: {k.replace("pix", "crop"): _fmt(v) for k, v in p.items()}
    out["(a) corpus with the signer filling the frame (dev, decides)"] = {"category": cat, **{LABEL[d]: rename(p) for d, p in per.items()}}
    out["(a) quantities on test (reported, no category)"] = {LABEL[d]: rename(p) for d, p in per_t.items()}
    return out, inputs


def _checked(root, date, name):
    d = _finished(root, date, name)
    _check_config(d, name)
    return d


BLOCKS = {"1a": (("1a",), block_1a), "1b": (("1a", "1b"), block_1b),
          "2": (("1a", "1b", "2"), lambda r, d: _readout_block(r, d, "grid2x2")),
          "3": (("3",), block_3), "4": (("1a", "4"), lambda r, d: _readout_block(r, d, "stage3")),
          "cr": (("1a", "1b"), block_cr)}


def run(root, date, block, crop_date=None):
    needs, fn = BLOCKS[block]
    gate(root, date, needs)
    if block == "cr":
        if not (crop_date and re.fullmatch(r"\d{8}", crop_date)):
            raise ReadError("block cr needs --crop-date YYYYMMDD")
        return fn(root, date, crop_date)
    return fn(root, date)


def _git():
    rev = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", "scripts/b2_stats.py",
                            "scripts/b2_block_complete.py", "scripts/e6_stats.py"], capture_output=True, text=True).stdout.strip()
    return rev, dirty


def _md(block, date, res, inputs, meta):
    lines = [f"# B2 statistics, block {block} (runs of {date})", "",
             f"Written {meta['written']} by scripts/b2_stats.py (sha256 {meta['script_sha256']}), commit {meta['commit']}"
             + (" (DIRTY)" if meta["dirty"] else "") + ".",
             "Registered rules: prereg/b2_matched_settings_OSF.md + Addenda 1-3 (crop arm: Addendum 2). Dev decides; test reported.",
             "Permutation p: robustness to head-seed noise only, no significance level.", "",
             "## Result", "", "```", json.dumps(res, indent=1, ensure_ascii=False), "```", "", "## Input runs", "",
             "| run | dev | test | best epoch | flags |", "|---|---|---|---|---|"]
    lines += [f"| {r['run']} | {r['dev']} | {r['test']} | {r['best_epoch']} | {'; '.join(r['flags'])} |" for r in inputs]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("date"), ap.add_argument("block", choices=sorted(BLOCKS))
    ap.add_argument("--record-root", default=RES)
    ap.add_argument("--crop-date", help="block cr: date of the crop arm's runs (YYYYMMDD)")
    ap.add_argument("--results-root", default=RES, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args()
    if a.results_root == RES:          # the real records: the registered completeness check, exactly as committed
        for b in BLOCKS[a.block][0]:
            if subprocess.run([sys.executable, os.path.join(REPO, "scripts", "b2_block_complete.py"), a.date, b]).returncode:
                sys.exit(f"block {b} is not complete: nothing read")
    if a.block == "cr":                # Addendum 2, section 2: read only after blocks 1a and 1b have been read
        missing = [b for b in ("1a", "1b") if not glob.glob(os.path.join(a.record_root, f"*_b2_stats_block{b}", "record.json"))]
        if missing:
            sys.exit(f"block cr is read only after blocks {', '.join(missing)} have been read: nothing read")
    try:
        res, inputs = run(a.results_root, a.date, a.block, a.crop_date)
    except ReadError as e:
        sys.exit(f"NOT READ: {e}")
    rev, dirty = _git()
    meta = {"written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "commit": rev, "dirty": bool(dirty),
            "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            "run_date": a.date, "block": a.block}
    out_dir = os.path.join(a.record_root, f"{datetime.date.today():%Y%m%d}_b2_stats_block{a.block}")
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists: not overwritten (records are never overwritten)")
    os.makedirs(out_dir)
    json.dump({"meta": meta, "result": res, "inputs": inputs}, open(os.path.join(out_dir, "record.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(out_dir, "record.md"), "w").write(_md(a.block, a.date, res, inputs, meta))
    print(open(os.path.join(out_dir, "record.md")).read())
    print(f"record: {os.path.relpath(out_dir, REPO)}")


if __name__ == "__main__":
    main()
