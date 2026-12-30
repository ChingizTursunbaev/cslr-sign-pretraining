#!/usr/bin/env python3
"""Build every table (.tex) and figure (.pdf) of the journal draft from the result files (CPU only).

New numbers are read from results/journal/*/metrics.json, timing.json (C1) and param_counts.md; the tests are
recomputed with the same tested functions as the stats files (scripts/e6_stats.py, scripts/partC_stats.py), so every
table cell can be traced to a run folder. Published ACCV numbers (runs not in this workspace) are constants in
PUBLISHED below, copied from the camera-ready (paper/accv2026/main_camera_ready.tex), and marked as such.

Output (regenerated on every call; these are paper assets, not results): paper/journal/tex/tables/*.tex,
paper/journal/tex/figures/*.pdf, and paper/journal/tex/tables/sources.md (which folders fed which table).

December 2026 runs (B2, Block E, crop arm) are collected and validated by the functions of scripts/b2_stats.py, the script
of the registered comparisons; thresholds (MARGIN, 0.25 x Delta_obj) come from there too. Derived numbers typed in the
text are written with their formula to paper/journal/LOGGED_VALUES.md.

Usage: python scripts/paper_assets.py
"""
import glob, importlib.util, json, os, re, statistics as st, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "journal")
OUT = os.path.join(REPO, "paper", "journal", "tex")
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e6, pc, c1, b2 = load("e6_stats"), load("partC_stats"), load("c1_summary"), load("b2_stats")
SOURCES = []
PERSEED = []        # (setting label, run folder, seed, dev, test) for the per-seed appendix table
PUBSEEDS = set()    # (setting label, seed) of published conference runs shown in the per-seed table

# Published camera-ready numbers (mean, sample std over seeds 0-2), dev / test. Runs not in this workspace.
PUBLISHED = {
    "csl_ladder": {"none": ((50.40, 0.30), (50.33, 0.21)), "generic": ((53.33, None), (52.83, None)),
                   "sign": ((34.77, 0.23), (34.67, 0.15))},
    "phx_ladder": {"none": ((41.90, None), (42.43, None)), "generic": ((46.23, None), (45.20, None)),
                   "sign": ((32.10, None), (32.53, None))},
    # CSL-Daily dev WER vs labels (camera-ready Table dataeff); 15% SignRep / ResNet18 as published (n = 3).
    "csl_labels": {"signrep": {10: (54.9, 0.56), 15: (49.63, 0.51), 25: (43.7, 0.20), 50: (38.6, 0.06),
                               100: (34.77, 0.23)},
                   "kinetics": {10: (78.7, 0.31), 15: (70.7, 0.53), 25: (64.3, 1.31), 50: (56.7, 0.26),
                                100: (50.40, 0.30)},
                   "resnet18": {10: (58.0, 0.42), 15: (50.07, 0.31), 25: (42.8, 0.40), 50: (35.6, 0.19),
                                100: (29.8, 0.14)}},
    "heads": {"CorrNet": ((34.77, 0.23), (34.67, 0.15), (50.40, 0.30), (50.33, 0.21)),
              "BiLSTM-CTC": ((35.63, 0.12), None, (54.53, 0.45), None)},
    "probe_paper": {"start": 0.1666, "signrep": 0.2421},
    # released SignRep read at its pooled latent, CSL-Daily (camera-ready Table frozen, "pooled, depth-matched")
    "signrep_latent_csl": ((33.67, 0.31), (33.97, 0.49)),
}
B2_DATE, CROP_DATE = "20261130", "20261207"
DS_NAME = {"csl": "CSL-Daily", "phoenix": "PHOENIX-2014"}
MACRO = {"pA": r"\KinPix{}", "pB": r"\SignPix{}", "pD": r"\SignPose{}", "pAm": r"\KinPixM{}", "pBm": r"\SignPixM{}",
         "pBc": r"\SignPixC{}", "pAprime": r"\KinPixP{}", "pC": r"\KinPoseP{}", "pBprime": r"\SignPixP{}", "pDprime": r"\SignPoseP{}"}
PLAIN = {"pA": "Kin-Pix", "pB": "Sign-Pix", "pD": "Sign-Pose", "pAm": "Kin-Pix-M", "pBm": "Sign-Pix-M", "pBc": "Sign-Pix-C",
         "pAprime": "Kin-Pix$'$", "pC": "Kin-Pose$'$", "pBprime": "Sign-Pix$'$", "pDprime": "Sign-Pose$'$"}
# One colour per corpus/framing/target, everywhere: gray = Kinetics, blue = full-frame sign video, orange = cropped sign
# video, aqua = pose targets (three categorical hues + neutral; checked for colour-vision deficiency, all pairs)
GRAY, BLUE, ORANGE, AQUA, INK, MUTED = "#7a7a7a", "#257de0", "#f47230", "#00b894", "#191919", "#666666"


# ------------------------------------------------------------------ helpers
def metrics(rel):
    m = json.load(open(os.path.join(RES, rel, "metrics.json")))
    if m.get("kind") not in (None, "full_run"):
        sys.exit(f"ERROR: {rel} is not a full run ({m.get('kind')})")
    return m


def runs(rels, table, label=None):
    out = []
    for r in rels:
        m = metrics(r)
        out.append((m["best_dev_wer"], m["test_wer"]))
        SOURCES.append((table, f"results/journal/{r}"))
        if label:
            PERSEED.append((label, r, int(re.search(r"_s(\d+)$", r).group(1)), m["best_dev_wer"], m["test_wer"]))
    return out


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else None)


def f(x, d=2):
    if x is None:
        return "--"
    m, s = x
    return f"{m:.{d}f}" + ("" if s is None else rf" $\pm$ {s:.2f}")


def rank_marks(vals, lower=True, underline=True, tie=False):
    """Formatters per value: bold = best, underline = second best (None = not ranked). tie=True: the two best are
    not separated (no detectable difference), so both are bold and nothing is underlined."""
    idx = sorted((i for i, v in enumerate(vals) if v is not None), key=lambda i: vals[i] if lower else -vals[i])
    out = [lambda x: x] * len(vals)
    if not idx:
        return out
    out[idx[0]] = lambda x: rf"\textbf{{{x}}}"
    if len(idx) > 1 and tie:
        out[idx[1]] = lambda x: rf"\textbf{{{x}}}"
    elif len(idx) > 2 and underline:
        out[idx[1]] = lambda x: rf"\underline{{{x}}}"
    return out


def write(name, body):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write("% generated by scripts/paper_assets.py -- do not edit by hand\n" + body)


def pv(p):
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def tidy(ax, grid="y"):
    """Recessive axes: no top/right spine, thin light grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="0.9", lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Table: ladder over three benchmarks
def table_ladder():
    t = "ladder"
    phT = {k: runs([f"20261019_e4_{a}_frozen_phoenixT_s{s}" for s in range(3)], t, f"PHOENIX-2014T, {n}")
           for k, a, n in (("none", "kinetics_latent", "Kinetics-MAE"), ("generic", "kinetics_sup", "Kinetics-sup."),
                           ("sign", "signrep", "SignRep"))}
    lab = {"none": "none (Kinetics-400 MAE)", "generic": "+ generic (Kinetics-400 labels)", "sign": "+ sign (SignRep)"}
    keys, vals, cells = ("none", "generic", "sign"), {}, {}
    for k in keys:
        c, p = PUBLISHED["csl_ladder"][k], PUBLISHED["phx_ladder"][k]
        T = phT[k]
        md, mt = ms([d for d, _ in T]), ms([x for _, x in T])
        vals[k] = [c[0][0], c[1][0], p[0][0], p[1][0], md[0], mt[0]]
        cells[k] = [f"{c[0][0]:.2f}", f"{c[1][0]:.2f}", f"{p[0][0]:.2f}", f"{p[1][0]:.2f}", f(md), f(mt)]
    for col in range(6):
        for k, fm in zip(keys, rank_marks([vals[k][col] for k in keys])):
            cells[k][col] = fm(cells[k][col])
    rows = [f"    {lab[k]} & " + " & ".join(cells[k]) + r" \\" for k in keys]
    write("tab_ladder.tex", r"""\begin{table}[t]
  \caption{Frozen shared-ancestor ladder on CSL-Daily and PHOENIX-2014, replicated on PHOENIX-2014T (WER, mean over 3 seeds; PHOENIX-2014T also $\pm$
    sample std). All arms are Hiera-B initialised from the same Kinetics-400 MAE checkpoint and differ only in
    the second pretraining stage. CSL-Daily and PHOENIX-2014: published~\cite{coldhands2026};
    PHOENIX-2014T: new. Bold: lowest WER per column; underline: second lowest.}
  \label{tab:ladder}
  \centering\small\setlength{\tabcolsep}{4.5pt}
  \begin{tabular}{@{}lcccccc@{}}
    \toprule
    & \multicolumn{2}{c}{CSL-Daily} & \multicolumn{2}{c}{PHOENIX-2014} & \multicolumn{2}{c}{PHOENIX-2014T (new)}\\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
    Second stage & dev & test & dev & test & dev & test\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    return phT


# ------------------------------------------------------------------ All continued-pretraining arms, one collection
def collect_arms():
    """{(arm, dataset, readout): {pretraining seed: {head seed: record}}}; records of scripts/b2_stats.py (run, dev, test,
    best_epoch, flags). Readouts: '' = pooled latent, 'grid2x2', 'stage3' (PHOENIX-2014 only)."""
    A = {}
    orig = b2.collect_orig(RES)
    for ds in b2.DS:
        A[("pA", ds, "")], A[("pB", ds, "")] = orig[("pA", ds)], orig[("pB", ds)]
        A[("pD", ds, "")] = b2.merged_pose(orig, b2.collect_b2(RES, B2_DATE, "pD", ds), ds)
        A[("pAm", ds, "")] = b2.collect_b2(RES, B2_DATE, "pAm", ds)
        A[("pBm", ds, "")] = b2.collect_b2(RES, B2_DATE, "pBm", ds)
        crop = {}
        for ps in b2.PSEEDS:
            for h in b2.HEADS:
                name = f"cr_pBc_ps{ps}_3M_frozen_{ds}_s{h}"
                crop.setdefault(ps, {})[h] = b2._record(b2._checked(RES, CROP_DATE, name), name, h)
        A[("pBc", ds, "")] = crop
        for arm in ("pAprime", "pC", "pBprime", "pDprime"):
            A[(arm, ds, "")] = {0: {}}
            for h in b2.HEADS:
                rel = f"20261112_partC_{arm}_3M_frozen_{ds}_s{h}"
                m = metrics(rel)
                A[(arm, ds, "")][0][h] = {"run": f"results/journal/{rel}", "dev": m["best_dev_wer"], "test": m["test_wer"],
                                          "best_epoch": m["best_epoch"], "flags": []}
    for arm in ("pAm", "pBm", "pD"):
        A[(arm, "phoenix", "grid2x2")] = b2.collect_b2(RES, B2_DATE, arm, "phoenix", "grid2x2_")
    for arm in ("pBm", "pD"):
        A[(arm, "phoenix", "stage3")] = b2.collect_b2(RES, B2_DATE, arm, "phoenix", "stage3_")
    rd = {"": "", "grid2x2": ", grid readout", "stage3": ", third-stage readout"}
    order = ("pA", "pB", "pAm", "pBm", "pBc", "pD")
    for (arm, ds, r), v in sorted(A.items(), key=lambda kv: (kv[0][1], list(rd).index(kv[0][2]),
                                                             order.index(kv[0][0]) if kv[0][0] in order else 9)):
        for ps in sorted(v):
            for h, rec in sorted(v[ps].items()):
                SOURCES.append(("arms", rec["run"]))
                if arm in order:                        # the 13.48 h arms are listed by table_pc
                    PERSEED.append((f"{DS_NAME[ds]}, {MACRO[arm]}{rd[r]} (pretr.\\ seed {ps})", rec["run"], h, rec["dev"], rec["test"]))
    return A


def seed_mean(A, arm, ds, split="dev", readout=""):
    """{pretraining seed: exact mean over head seeds 0-2}"""
    return b2.seed_means(b2.values(A[(arm, ds, readout)], split))


def arm_mean(A, arm, ds, split="dev", readout=""):
    return float(b2.arm_mean(seed_mean(A, arm, ds, split, readout)))


def thresholds(A):
    """{'objective': {ds: M}, 'corpus': {ds: 0.25 x Delta_obj}} (registration, sections 3-4), exact fractions."""
    c1, per, _, _, B = b2._c1(RES, B2_DATE, b2.collect_orig(RES))
    assert c1 == "HOLDS"
    return {"objective": dict(b2.MARGIN), "corpus": {ds: B[ds]["B"] for ds in b2.DS}}


def e10_latent():
    """Released SignRep at its pooled latent, PHOENIX-2014 (three heads): the reference that shares the arms' readout."""
    v = [metrics(f"20261117_e10_signrep_latent_frozen_phoenix_s{h}") for h in (0, 1, 2)]
    return ms([m["best_dev_wer"] for m in v]), ms([m["test_wer"] for m in v])


def references():
    """{ds: {'start' / 'signrep': (dev, test)}} at the pooled latent (means over three heads)."""
    P, e = PUBLISHED, e10_latent()
    return {"csl": {"start": tuple(x[0] for x in P["csl_ladder"]["none"]), "signrep": tuple(x[0] for x in P["signrep_latent_csl"])},
            "phoenix": {"start": tuple(x[0] for x in P["phx_ladder"]["none"]), "signrep": (e[0][0], e[1][0])}}


# ------------------------------------------------------------------ Table 2: the arms
def table_partc(A):
    ref = references()
    cols = [(ds, k) for ds in ("csl", "phoenix") for k in ("dev", "test")]

    def cell(arm, ds, k):
        v = [float(x) for x in seed_mean(A, arm, ds, k).values()]
        return f(ms(v))
    core = [("pAm", "Kinetics-400, full frame", "pixels"), ("pBm", "How2Sign, full frame", "pixels"),
            ("pBc", "How2Sign, cropped to the signer", "pixels"), ("pD", "How2Sign, full frame", "pose")]
    orig = [("pA", "Kinetics-400, full frame", "pixels"), ("pB", "How2Sign, full frame", "pixels")]
    small = [("pC", "Kinetics-400, hand-visible", "pose"), ("pDprime", "How2Sign subset", "pose")]
    marks = [rank_marks([arm_mean(A, a, ds, k) for a, _, _ in core], underline=False) for ds, k in cols]

    def block(spec, mk=None):
        out = []
        for i, (arm, corpus, target) in enumerate(spec):
            cells = [(mk[c][i] if mk else (lambda x: x))(cell(arm, ds, k)) for c, (ds, k) in enumerate(cols)]
            out.append(f"    {MACRO[arm]} & {corpus} & {target} & {len(A[(arm, 'csl', '')])} & " + " & ".join(cells) + r" \\")
        return out
    refrow = lambda lab, key: f"    {lab} & \\multicolumn{{2}}{{l}}{{reference, read at the pooled latent}} & -- & " + \
        " & ".join(f"{ref[ds][key][0 if k == 'dev' else 1]:.2f}" for ds, k in cols) + r" \\"
    head = lambda t: r"    \multicolumn{8}{@{}l}{\emph{" + t + r"}}\\"
    rows = [refrow("Start checkpoint", "start"), refrow("SignRep", "signrep"), r"    \midrule",
            head(r"Matched settings, 53.7\,h (mask ratio 0.8, 16 videos $\times$ 2 windows)")] + block(core, marks) + \
        [r"    \midrule", head(r"Original pixel settings, 53.7\,h (mask ratio 0.9, 32 videos $\times$ 1 window)")] + block(orig) + \
        [r"    \midrule", head(r"Size-matched pose arms, 13.48\,h (mask ratio 0.8, 16 videos $\times$ 2 windows)")] + block(small)
    write("tab_partc.tex", r"""\begin{table*}[t]
  \caption{Pose targets give the lowest frozen WER of all arms on both benchmarks. Every arm continues the same Kinetics-400 MAE
    checkpoint for 3M clips and is read at the pooled latent under one fixed CorrNet head. Values are means over pretraining seeds,
    each the mean of three head seeds ($\pm$: sample std over pretraining seeds, where there is more than one). Within the matched
    block, \SignPixM{} is the reference and each other arm differs from it in one factor: corpus, framing or objective. Bold: best matched
    arm per column. SignRep: pooled latent; see \cref{sec:frozen}. References: CSL-Daily and the start checkpoint as published~\cite{coldhands2026}; SignRep on
    PHOENIX-2014 new.}
  \label{tab:partc}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lllccccc@{}}
    \toprule
    & & & pretr. & \multicolumn{2}{c}{CSL-Daily} & \multicolumn{2}{c}{PHOENIX-2014}\\
    \cmidrule(lr){5-6}\cmidrule(l){7-8}
    Arm & Corpus and framing & Targets & seeds & dev & test & dev & test\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
""")


# ------------------------------------------------------------------ Supplement: registered comparisons
def registered_rows(A):
    """Every registered comparison: dict(name, ds, dev, thr, test, separated, outcome, p, n). Differences are written so that
    positive favours the first-named hypothesis (pose targets / sign video / frozen features losing ground, see 'name')."""
    T, out = thresholds(A), []
    fl = lambda arm, ds, split, r="": b2.flat(A[(arm, ds, r)], split)

    def arms(name, hi, lo, ds, kind, r=""):
        a, b = seed_mean(A, hi, ds, "dev", r), seed_mean(A, lo, ds, "dev", r)
        d = b2.arm_mean(a) - b2.arm_mean(b)
        sep = b2.below_all(b.values(), a.values())
        thr = None if kind is None else T[kind][ds]
        dt = b2.arm_mean(seed_mean(A, hi, ds, "test", r)) - b2.arm_mean(seed_mean(A, lo, ds, "test", r))
        above = None if thr is None else (d >= thr if kind == "objective" else d > thr)
        _, p, _ = e6.exact_permutation_test(fl(hi, ds, "dev", r), fl(lo, ds, "dev", r))
        outcome = ("descriptive" if thr is None else "above the threshold" if above else "below the threshold")
        rng = " / ".join(f"{float(min(v.values())):.1f}--{float(max(v.values())):.1f}" for v in (a, b))
        out.append(dict(name=name, ds=ds, rng=rng, dev=float(d), thr=None if thr is None else float(thr), test=float(dt),
                        separated=sep, outcome=outcome, p=p, n=f"{len(fl(hi, ds, 'dev', r))} vs.\\ {len(fl(lo, ds, 'dev', r))}"))
    for ds in b2.DS:
        arms(r"Objective: \SignPixM{} $-$ \SignPose{}", "pBm", "pD", ds, "objective")
    for ds in b2.DS:
        arms(r"Corpus, full frame: \KinPixM{} $-$ \SignPixM{}", "pAm", "pBm", ds, "corpus")
    for ds in b2.DS:
        arms(r"Corpus, cropped: \KinPixM{} $-$ \SignPixC{}", "pAm", "pBc", ds, "corpus")
    arms(r"Objective at the $2{\times}2$ grid", "pBm", "pD", "phoenix", "objective", "grid2x2")
    arms(r"Corpus, full frame, at the $2{\times}2$ grid", "pAm", "pBm", "phoenix", "corpus", "grid2x2")
    arms(r"Objective at the third stage", "pBm", "pD", "phoenix", "objective", "stage3")
    for ds in b2.DS:
        arms(r"Framing alone: \SignPixM{} $-$ \SignPixC{}", "pBm", "pBc", ds, None)
    for ds in b2.DS:
        arms(r"Original settings: \KinPix{} $-$ \SignPose{}", "pA", "pD", ds, None)
        arms(r"Original settings: \SignPix{} $-$ \SignPose{}", "pB", "pD", ds, None)
    return out


def pval(p):
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def table_registered(A, blk):
    R = registered_rows(A)
    # cross-check against the committed block records (exact means, 4 decimals)
    J = lambda b: json.load(open(glob.glob(os.path.join(RES, f"2026121*_b2_stats_block{b}", "record.json"))[0]))
    txt = {b: json.dumps(J(b)) for b in ("1a", "1b", "2", "4", "cr")}
    for r, b in zip(R[:9], ("1a", "1a", "1b", "1b", "cr", "cr", "2", "2", "4")):
        assert f'"{r["dev"]:.4f} (=' in txt[b], (r["name"], r["dev"], b)
    rows, sg = [], lambda x: "--" if x is None else f"${x:+.2f}$"
    for i, r in enumerate(R):
        if i in (6, 9):
            rows.append(r"    \addlinespace[3pt]")
        rows.append(f"    {r['name']} & {DS_NAME[r['ds']]} & {r['rng']} & {sg(r['dev'])} & {'--' if r['thr'] is None else format(r['thr'], '.2f')} & "
                    f"{sg(r['test'])} & {'yes' if r['separated'] else 'no'} & {r['outcome'].replace(' the threshold', '')} & {pval(r['p'])} ({r['n']})" + r" \\")
    rows.append(r"    \addlinespace[3pt]")
    for fr in (10, 15, 20):
        x = blk[fr]
        rows.append(f"    Labels {fr}\\%: frozen SignRep $-$ rescaled ResNet18 & CSL-Daily & {x['rng']} & {sg(x['d'])} & -- & {sg(x['dt'])} & "
                    f"{'yes' if x['sep'] else 'no'} & {x['outcome']} & {pval(x['p'])} (5 vs.\\ 5)" + r" \\")
    x = blk["pub10"]
    rows.append(f"    Labels 10\\%: frozen SignRep $-$ published ResNet18 & CSL-Daily & {x['rng']} & {sg(x['d'])} & -- & -- & "
                f"{'yes' if x['sep'] else 'no'} & {x['outcome']} & {pval(x['p'])} (5 vs.\\ 3)" + r" \\")
    write("tab_registered.tex", r"""\begin{table*}[t]
  \caption{All registered comparisons that were run (WER differences). Every outcome is decided on dev; test is reported beside it (the
    published 10\% ResNet18 runs have no test WER). A registered pair with both corpora cropped (13.48\,h) was not run. Pretraining arms: the
    difference of arm means over pretraining seeds. Seed range: lowest to highest dev WER over pretraining seeds (label budgets: over training
    runs) of the two arms, in the order of the difference; for the readouts, pixel / pose arm and Kinetics / sign video. Thresholds are one quarter of the objective effect at the original settings,
    fixed before the matched runs; they use the two \SignPose{} seeds available then (12.07 and 6.62) and were not recomputed. For the
    corpus rows the threshold is one quarter of the matched objective effect. ``Separated'': every
    pretraining seed (label budgets: every training run) of one side is better than every one of the other side; for the corpus rows it
    refers to sign video being better. $p$: exact two-sided permutation test on the absolute difference of dev means over individual
    runs (their numbers in brackets); for the pretraining arms it measures head-seed noise only and decides nothing. With unequal
    groups (5 vs.\ 3), no relabeling mirrors the observed split, so the smallest two-sided $p$ is 1/56 = 0.018; the registration lists
    2/56, which doubles the one-sided value. The original-settings rows change objective, mask ratio and batching together. Outcome: position of the dev difference
    relative to its threshold, or which side is ahead.}
  \label{tab:registered}
  \centering\footnotesize\setlength{\tabcolsep}{3.5pt}
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}llccccclc@{}}
    \toprule
    Comparison & Benchmark & seed range & dev & threshold & test & separated & outcome & $p$ (runs)\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
""")
    return R


# ------------------------------------------------------------------ Supplement: readouts per arm
def table_readouts(A):
    rows = []
    for arm in ("pAm", "pBm", "pD"):
        lat = arm_mean(A, arm, "phoenix")
        cells = [f(ms([float(x) for x in seed_mean(A, arm, "phoenix").values()]))]
        for r in ("grid2x2", "stage3"):
            if (arm, "phoenix", r) not in A:
                cells.append("--"); continue
            v = [float(x) for x in seed_mean(A, arm, "phoenix", "dev", r).values()]
            cells.append(f"{f(ms(v))} (${st.mean(v) - lat:+.2f}$)")
        rows.append(f"    {MACRO[arm]} & " + " & ".join(cells) + r" \\")
    d = [arm_mean(A, "pBm", "phoenix", "dev", r) - arm_mean(A, "pD", "phoenix", "dev", r) for r in ("", "grid2x2", "stage3")]
    k = [arm_mean(A, "pAm", "phoenix", "dev", r) - arm_mean(A, "pBm", "phoenix", "dev", r) for r in ("", "grid2x2")]
    dt = [arm_mean(A, "pBm", "phoenix", "test", r) - arm_mean(A, "pD", "phoenix", "test", r) for r in ("", "grid2x2", "stage3")]
    kt = [arm_mean(A, "pAm", "phoenix", "test", r) - arm_mean(A, "pBm", "phoenix", "test", r) for r in ("", "grid2x2")]
    rows += [r"    \midrule", r"    Objective effect (\SignPixM{} $-$ \SignPose{}), dev / test & " + " & ".join(f"{x:.2f} / {y:.2f}" for x, y in zip(d, dt)) + r" \\",
             r"    Corpus difference (\KinPixM{} $-$ \SignPixM{}), dev / test & " + " & ".join(f"${x:+.2f}$ / ${y:+.2f}$" for x, y in zip(k, kt)) + r" & -- \\"]
    write("tab_readouts.tex", r"""\begin{table}[t]
  \caption{The $2{\times}2$ grid helps pixel-trained encoders most. PHOENIX-2014 dev WER at three readouts (mean $\pm$ sample std over
    three pretraining seeds, three heads each; in brackets the change from the pooled latent). \KinPixM{} was not read at the third
    stage. Outcomes are decided on dev, as registered; test is given for the two effects.}
  \label{tab:readouts}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lccc@{}}
    \toprule
    Arm & pooled latent & $2{\times}2$ spatial grid & third stage\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")


# ------------------------------------------------------------------ Supplement: crop rules
def table_crop_rules():
    spec = [("extent of all keypoints, margin 0.5", "20261202_cr_crop_checks_r2"),
            ("extent of all keypoints, margin 0.25", "20261202_cr_crop_checks_r2_sensitivity_margin_0.25"),
            ("extent of all keypoints, margin 0", "20261202_cr_crop_checks_r2_sensitivity_margin_0.0"),
            ("2nd--98th percentile, margin 0.5", "20261202_cr_crop_checks_r2_sensitivity_pct2-98_margin_0.5"),
            (r"\textbf{2nd--98th percentile, margin 0.25 (used)}", "20261203_cr_crop_checks_final")]
    rows, base = [], None
    # all / in-frame shares of hand keypoints outside the square, per record: committed table of scripts/cr_check_table.py
    md = "20261203_cr_crop_check_table_r2.md"
    lost = {m[2]: (float(m[0]), float(m[1])) for m in
            re.findall(r"\| ([\d.]+)% / ([\d.]+)% \|.*\| (2026\w+(?:[\w.-]*)) \|", open(os.path.join(RES, md)).read())}
    SOURCES.append(("crop_rules", f"results/journal/{md}"))
    for lab, rel in spec:
        c = json.load(open(os.path.join(RES, rel, "checks.json")))
        SOURCES.append(("crop_rules", f"results/journal/{rel}"))
        u, k1 = c["check4_mask_unit_overlap"], c["check1_hand_keypoints"]
        b = (u["uncropped"]["mean"], c["check5_rrc_hands_cut"]["uncropped"]["hands_cut_share"])
        assert base in (None, b); base = b
        assert abs(lost[rel][0] - 100 * k1["share"]) < 6e-4, rel
        rows.append(f"    {lab} & {100 * u['cropped']['mean']:.1f} & {lost[rel][0]:.2f} / {lost[rel][1]:.3f} & "
                    f"{100 * c['check5_rrc_hands_cut']['cropped']['hands_cut_share']:.2f} & {100 * c['check2_padded']['share']:.1f}" + r" \\")
    rows.insert(0, f"    full frame (no crop) & {100 * base[0]:.1f} & -- & {100 * base[1]:.2f} & --" + r" \\")
    write("tab_crop_rules.tex", r"""\begin{table}[t]
  \caption{Crop rules checked before the cropped arm was trained. Each rule gives one fixed square per clip around the signer's
    keypoints (shoulders, arms, face, hands), with a margin in units of the shoulder width. Overlap: mean share of the 392 mask units
    that overlap the box of the signer's keypoints in 2{,}000 training windows. A rule had to reach 70\% overlap; of the two that did, the
    one that loses fewer hand keypoints in total was used. Lost keypoints: valid hand keypoints outside the square (all / only
    those inside the video frame; the detector also places points beyond the frame, which no crop can contain), and
    those cut afterwards by the random training crop. All values are percentages.}
  \label{tab:croprules}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    Rule & overlap & hands outside the square & hands cut in training & clips padded\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")
    return base[0], json.load(open(os.path.join(RES, spec[-1][1], "checks.json")))["check4_mask_unit_overlap"]["cropped"]["mean"]


# ------------------------------------------------------------------ Supplement: run handling (last-epoch counts)
def table_last_epoch(A, blk_runs):
    """New runs whose best dev epoch is the last one (flagged and not extended, registration section 5)."""
    last = lambda recs: sum(any("last epoch" in x for x in r["flags"]) for r in recs)
    recs = lambda key, pss=None: [r for ps, h in A[key].items() if pss is None or ps in pss for r in h.values()]
    rows, tot = [], [0, 0]
    spec = [("pAm", None), ("pBm", None), ("pBc", None), ("pD", (2,))]
    for arm, new in spec:
        cells = []
        for key in ((arm, "csl", ""), (arm, "phoenix", ""), (arm, "phoenix", "grid2x2"), (arm, "phoenix", "stage3")):
            if key not in A:
                cells.append("--"); continue
            v = recs(key, new if key[2] == "" else None)
            cells.append(f"{last(v)} of {len(v)}"); tot[0] += last(v); tot[1] += len(v)
        rows.append(f"    {MACRO[arm]} & " + " & ".join(cells) + r" \\")
    lab = []
    for name, key in (("ResNet18, temporal rescaling", "r18"), ("frozen SignRep", "sr")):
        c = []
        for fr in (10, 15, 20):
            v = blk_runs[key].get(fr)
            c.append("--" if not v else f"{fr}\\%: {last(v)} of {len(v)}")
            if v:
                tot[0] += last(v); tot[1] += len(v)
        lab.append(f"    {name} (label budgets) & \\multicolumn{{4}}{{c}}{{" + ", ".join(x for x in c if x != "--") + r"}\\")
    write("tab_last_epoch.tex", r"""\begin{table}[t]
  \caption{Confirmatory runs whose best development epoch is the last of the 40 epochs: """ + f"{tot[0]} of {tot[1]}" + r""". As registered,
    such runs are flagged and not extended. \SignPose{}, pooled latent: the new pretraining seed only. The three third-stage heads of
    \SignPose{}, pretraining seed 0, were rerun with identical configurations after a machine fault; none of them is counted here as a
    last-epoch run.}
  \label{tab:lastepoch}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    & CSL-Daily & \multicolumn{3}{c}{PHOENIX-2014}\\
    \cmidrule(lr){2-2}\cmidrule(l){3-5}
    Runs & pooled & pooled & grid & third stage\\
    \midrule
""" + "\n".join(rows + [r"    \addlinespace[3pt]"] + lab) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")
    return tot


# ------------------------------------------------------------------ Table: size-matched 2x2 at H (seed 0)
def table_pc(A):
    """Size-matched 2x2 at H = 13.48 h (prereg/pc_decision_rule.md): 3M frozen WER of pretraining seed 0 (3 head seeds)
    and the conference-protocol probe; 53.7 h references from the Part C records. Descriptive (Addendum 3: seed 1 not
    run), so no test and no ranking beyond bold for the best of the four arms. Supplement: the two pixel arms use the
    original pixel settings and the two pose arms theirs, so only the corpus contrasts are matched."""
    t = "pc2x2"
    spec = [(r"\KinPixP{} (hand-visible Kinetics, pixel MAE)", "pAprime"), (r"\KinPoseP{} (hand-visible Kinetics, pose objective)", "pC"),
            (r"\SignPixP{} (How2Sign subset, pixel MAE)", "pBprime"), (r"\SignPoseP{} (How2Sign subset, pose objective)", "pDprime")]
    short = {"pAprime": r"\KinPixP{}", "pBprime": r"\SignPixP{}", "pC": r"\KinPoseP{}", "pDprime": r"\SignPoseP{}"}
    cols = [(ds, k) for ds in ("csl", "phoenix") for k in (0, 1)]
    vals, probes = {}, {}
    for _, arm in spec:
        for ds, dsl in (("csl", "CSL-Daily"), ("phoenix", "PHOENIX-2014")):
            vals[(arm, ds)] = runs([f"20261112_partC_{arm}_3M_frozen_{ds}_s{h}" for h in (0, 1, 2)], t,
                                   f"{dsl}, {short[arm]} (13.48\\,h)")
        rel = f"20261112_probe_paper_{arm}_3M"
        probes[arm] = json.load(open(os.path.join(RES, rel, "metrics.json")))
        SOURCES.append((t, f"results/journal/{rel}"))
    marks = [rank_marks([st.mean(v[k] for v in vals[(arm, ds)]) for _, arm in spec], underline=False) for ds, k in cols]
    pmarks = rank_marks([probes[arm]["map"] for _, arm in spec], lower=False, underline=False)
    rows = []
    for ai, (label, arm) in enumerate(spec):
        cells = [marks[ci][ai](f(ms([v[k] for v in vals[(arm, ds)]]))) for ci, (ds, k) in enumerate(cols)]
        p = probes[arm]
        cells.append(pmarks[ai](f"{p['map']:.4f}") + f" [{p['map_gloss_ci95'][0]:.4f}, {p['map_gloss_ci95'][1]:.4f}]")
        rows.append(f"    {label} & " + " & ".join(cells) + r" \\")
    # 53.7 h references: means over all pretraining seeds (same records as tab:partc); probe values of seed 0
    rows.append(r"    \midrule")
    for label, arm, prel in ((r"\SignPix{} (How2Sign 53.7\,h, pixel MAE), 2 pretr.\ seeds", "pB", "20261024_probe_paper_pB_3M"),
                             (r"\SignPose{} (How2Sign 53.7\,h, pose objective), 3 pretr.\ seeds", "pD", "20261026_probe_paper_pD_3M")):
        cells = [f"{arm_mean(A, arm, ds, ('dev', 'test')[k]):.2f}" for ds, k in cols]
        cells.append(f"{json.load(open(os.path.join(RES, prel, 'metrics.json')))['map']:.4f}")
        rows.append(f"    {label} & " + " & ".join(cells) + r" \\")
    P = PUBLISHED
    rows.append(f"    Start checkpoint (Kinetics-400 MAE), published & {P['csl_ladder']['none'][0][0]:.2f} & "
                f"{P['csl_ladder']['none'][1][0]:.2f} & {P['phx_ladder']['none'][0][0]:.2f} & "
                f"{P['phx_ladder']['none'][1][0]:.2f} & {P['probe_paper']['start']:.4f}" + r" \\")
    write("tab_pc.tex", r"""\begin{table*}[t]
  \caption{In a size-matched comparison with one pretraining seed, pose targets give lower WER on sign video than on hand-visible Kinetics.
    Descriptive. Frozen WER after 3M clips on 13.48\,h corpora (one pretraining seed; mean $\pm$ sample std over three head seeds) and the train-split gloss probe (\cref{tab:probe};
    95\% gloss-bootstrap CI). The two pose arms share mask ratio 0.8 and 16 videos $\times$ 2 windows, the two pixel arms mask ratio
    0.9 and 32 $\times$ 1: each corpus contrast is matched, while pose against pixel also changes these settings. Hand-visible Kinetics
    also offers fewer valid hand keypoints than How2Sign, and the design does not separate the two (\cref{app:pc}). Bold: best of the four arms per column. The 53.7\,h
    arms are references (WER: all pretraining seeds; probe: seed 0); at 13.48\,h each clip is seen about 4$\times$ as often.}
  \label{tab:pc}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lccccc@{}}
    \toprule
    & \multicolumn{2}{c}{CSL-Daily} & \multicolumn{2}{c}{PHOENIX-2014} & probe\\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}
    Continued pretraining (13.48\,h, seed 0) & dev & test & dev & test & mAP [95\% CI]\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
""")
    return vals


# ------------------------------------------------------------------ Table: paper-protocol probe
PROBE = {("pA", 0): "20261024_probe_paper_pA_3M", ("pB", 0): "20261024_probe_paper_pB_3M", ("pD", 0): "20261026_probe_paper_pD_3M",
         ("pD", 2): f"{B2_DATE}_probe_paper_b2_pD_ps2_3M",
         **{(a, ps): f"{B2_DATE}_probe_paper_b2_{a}_ps{ps}_3M" for a in ("pAm", "pBm") for ps in (0, 1, 2)},
         **{("pBc", ps): f"{CROP_DATE}_probe_paper_cr_pBc_ps{ps}_3M" for ps in (0, 1, 2)},
         **{(a, 0): f"20261112_probe_paper_{a}_3M" for a in ("pAprime", "pC", "pBprime", "pDprime")}}


def probes():
    """{(arm, pretraining seed): metrics} of the train-split gloss probe at 3M clips, one protocol for all."""
    out = {}
    for k, rel in PROBE.items():
        m = json.load(open(os.path.join(RES, rel, "metrics.json")))
        assert (m["kind"], m["mode"], m["train_clips"], m["ridge_lambda"]) == ("gloss_probe_paper", "paper", 12000, 100.0), rel
        SOURCES.append(("probe", f"results/journal/{rel}"))
        out[k] = m
    return out


def table_probe(Q):
    rows = []
    for title, arms in ((r"Matched settings, 53.7\,h", ("pAm", "pBm", "pBc", "pD")), (r"Original pixel settings, 53.7\,h", ("pA", "pB")),
                        (r"13.48\,h", ("pAprime", "pBprime", "pC", "pDprime"))):
        rows.append(r"    \multicolumn{5}{@{}l}{\emph{" + title + r"}}\\")
        for a in arms:
            ps = sorted(p for x, p in Q if x == a)
            for i, p in enumerate(ps):
                m = Q[(a, p)]
                lo, hi = m["map_gloss_ci95"]
                mean_ = f"{st.mean(Q[(a, x)]['map'] for x in ps):.3f}" if i == 0 else ""
                rows.append(f"    {MACRO[a] if i == 0 else ''} & {p} & {m['map']:.4f} & [{lo:.4f}, {hi:.4f}] & {mean_}" + r" \\")
    P = PUBLISHED["probe_paper"]
    rows.append(r"    \midrule")
    rows.append(f"    Start checkpoint (Kinetics-400 MAE), published & -- & {P['start']:.4f} & & " + r"\\")
    rows.append(f"    SignRep, released projection, published & -- & {P['signrep']:.4f} & & " + r"\\")
    lat = json.load(open(os.path.join(RES, "20261104_probe_paper_signrep_latent", "metrics.json")))
    SOURCES.append(("probe", "results/journal/20261104_probe_paper_signrep_latent"))
    lo, hi = lat["map_gloss_ci95"]
    rows.append(f"    SignRep, pooled latent & -- & {lat['map']:.4f} & [{lo:.4f}, {hi:.4f}] & " + r"\\")
    sh = [m["map_shuffled"] for m in Q.values()] + [lat["map_shuffled"]]
    write("tab_probe.tex", r"""\begin{table}[t]
  \caption{The linear gloss probe is nearly flat across the matched pixel arms and rises with pose targets. Gloss-presence probe on
    CSL-Daily (ridge regression on 12{,}000 training clips, macro-mAP on dev, 1,344 glosses) at the 3M checkpoints, pooled latent.
    CI: 95\% gloss bootstrap. \SignPose{} seed 1 was not probed with this protocol. Prevalence floor 0.0053; with shuffled
    labels all encoders score """ + f"{min(sh):.3f}--{max(sh):.3f}" + r""".}
  \label{tab:probe}
  \centering\small
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    Encoder (frozen) & pretr.\ seed & mAP & 95\% CI & arm mean\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ CSL-Daily labels (table + figure)
def published_p15(arm, label):
    """Published 15% seeds 0-2 (results/journal/p15_published_perseed.json, scripts/record_p15_published.py)."""
    pub = json.load(open(os.path.join(RES, "p15_published_perseed.json")))[arm]
    SOURCES.append(("csl_labels", "results/journal/p15_published_perseed.json"))
    out = []
    for s in (0, 1, 2):
        v = pub[str(s)]
        out.append((v["dev"], v["test"]))
        PERSEED.append((label, "p15_published_perseed.json", s, v["dev"], v["test"]))
        PUBSEEDS.add((label, s))
    return out


def label_runs():
    """CSL-Daily label budgets: {arm: {fraction: [record]}} of runs in this workspace. 'sr_test' are the seeds of the registered
    tests (10%: five new runs; 15%: three new runs + seeds 3-4; 20%: five runs), 'sr15_table' the seeds the registration keeps
    in the table's 15% row (published seeds 0-2 + seeds 3-4)."""
    def rec(rel, h):
        d = os.path.join(RES, rel)
        metrics(rel)                                                                # refuses anything but a full run
        return b2._record(d, rel, h)
    R = {"sr_new": {10: [rec(f"{B2_DATE}_b2e_signrep_frozen_p10_csl_s{h}", h) for h in range(5)],
                    15: [rec(f"{B2_DATE}_b2e_signrep_frozen_p15_csl_s{h}", h) for h in range(3)]},
         "r18": {fr: [rec(f"{B2_DATE}_b2e_resnet18_e2e_rescale_p{fr}_csl_s{h}", h) for h in range(5)] for fr in (10, 15, 20)}}
    old15 = [rec(f"20261017_e1a_signrep_frozen_p15_s{h}", h) for h in (3, 4)]
    R["sr_test"] = {10: R["sr_new"][10], 15: R["sr_new"][15] + old15, 20: [rec(f"20261017_e1c_signrep_frozen_p20_s{h}", h) for h in range(5)]}
    for lab, recs in [(f"CSL-Daily {fr}\\%, SignRep" + (" (new seeds 0--2)" if fr == 15 else ""), v) for fr, v in R["sr_new"].items()] + \
                     [(f"CSL-Daily {fr}\\%, ResNet18 e2e, rescaling", v) for fr, v in R["r18"].items()]:
        for r in recs:
            PERSEED.append((lab, r["run"], int(r["run"][-1]), r["dev"], r["test"]))
            SOURCES.append(("csl_labels", r["run"]))
    return R


def label_tests(R):
    """Registered label-budget comparisons (frozen SignRep minus ResNet18; dev decides) and the published-recipe rule at 10%."""
    out = {}
    def one(a, b):
        sep = "frozen features ahead" if max(a) < min(b) else "end-to-end ahead" if min(a) > max(b) else "seeds overlap"
        d, p, _ = e6.exact_permutation_test(a, b)
        return dict(d=d, p=p, sep=sep != "seeds overlap", outcome=sep, rng=" / ".join(f"{min(v):.1f}--{max(v):.1f}" for v in (a, b)))
    for fr in (10, 15, 20):
        a, b = R["sr_test"][fr], R["r18"][fr]
        out[fr] = one([r["dev"] for r in a], [r["dev"] for r in b])
        out[fr]["dt"] = st.mean(r["test"] for r in a) - st.mean(r["test"] for r in b)
    pub = json.load(open(os.path.join(RES, "p10_published_resnet18_perseed.json")))["dev_wer"]
    SOURCES.append(("csl_labels", "results/journal/p10_published_resnet18_perseed.json"))
    out["pub10"] = one([r["dev"] for r in R["sr_test"][10]], [pub[k] for k in sorted(pub)])
    return out


def csl_labels(L):
    t = "csl_labels"
    s15 = published_p15("signrep", "CSL-Daily 15\\%, SignRep") + \
        runs([f"20261017_e1a_signrep_frozen_p15_s{s}" for s in (3, 4)], t, "CSL-Daily 15\\%, SignRep")
    r15 = published_p15("resnet18", "CSL-Daily 15\\%, ResNet18 e2e") + \
        runs([f"20261017_e1b_resnet18_e2e_p15_s{s}" for s in (3, 4)], t, "CSL-Daily 15\\%, ResNet18 e2e")
    s20 = runs([f"20261017_e1c_signrep_frozen_p20_s{s}" for s in range(5)], t, "CSL-Daily 20\\%, SignRep")
    r20 = runs([f"20261018_e1d_resnet18_e2e_p20_s{s}" for s in range(5)], t, "CSL-Daily 20\\%, ResNet18 e2e")
    P = PUBLISHED["csl_labels"]
    tab = {arm: dict(P[arm]) for arm in P}
    n = {arm: {fr: 3 for fr in P[arm]} for arm in P}
    for arm, five in (("signrep", s15), ("resnet18", r15)):
        assert round(ms([d for d, _ in five[:3]])[0], 2) == P[arm][15][0]       # published seeds 0-2 = camera-ready mean
        tab[arm][15], n[arm][15] = ms([d for d, _ in five]), 5
    tab["signrep"][20], n["signrep"][20] = ms([d for d, _ in s20]), 5
    tab["resnet18"][20], n["resnet18"][20] = ms([d for d, _ in r20]), 5
    dev = lambda recs: [r["dev"] for r in recs]
    tab["signrep"][10], n["signrep"][10] = ms(dev(L["sr_new"][10])), 5            # registered: five new runs replace the published three
    tab["rescaled"] = {fr: ms(dev(v)) for fr, v in L["r18"].items()}
    n["rescaled"] = {fr: 5 for fr in L["r18"]}
    seeds = {("signrep", 10): dev(L["sr_new"][10]), ("signrep", 15): [d for d, _ in s15], ("signrep", 20): [d for d, _ in s20],
             **{("rescaled", fr): dev(v) for fr, v in L["r18"].items()}, ("resnet18", 15): [d for d, _ in r15], ("resnet18", 20): [d for d, _ in r20]}
    d20, p20, _ = e6.exact_permutation_test([d for d, _ in s20], [d for d, _ in r20])
    _, p15, _ = e6.exact_permutation_test([d for d, _ in s15], [d for d, _ in r15])
    d15t, p15t, _ = e6.exact_permutation_test([x for _, x in s15], [x for _, x in r15])
    d20t, p20t, _ = e6.exact_permutation_test([x for _, x in s20], [x for _, x in r20])
    rows, arms = [], ("signrep", "kinetics", "resnet18", "rescaled")
    for fr in (10, 15, 20, 25, 50, 100):
        best = min((a for a in arms if fr in tab[a]), key=lambda a: tab[a][fr][0])
        bold = {best} | {a for a in arms if (a, fr) in seeds and (best, fr) in seeds and a != best
                         and min(seeds[(a, fr)]) <= max(seeds[(best, fr)])}           # seeds overlap with the best arm
        cells = []
        for arm in arms:
            x = tab[arm].get(fr)
            # published cells at camera-ready precision: one decimal at 10/25/50%, and ResNet18 100% (29.8) and
            # Kinetics-MAE 15% (70.7, published seeds only), which the camera-ready gives with one decimal
            d = 1 if (n[arm].get(fr) == 3 and (fr in (10, 25, 50) or (arm, fr) in (("resnet18", 100), ("kinetics", 15)))) else 2
            c = r"\textbf{" + f(x, d) + "}" if arm in bold else f(x, d)
            cells.append(c + ("" if x is None or n[arm][fr] == 3 else r"$^{\ast}$") + (r"$^{\dagger}$" if (arm, fr) == ("signrep", 15) else ""))
        rows.append(f"    {fr}\\% & " + " & ".join(cells) + r" \\")
    a15 = st.mean(dev(L["sr_test"][15]))
    write("tab_csl_labels.tex", r"""\begin{table}[t]
  \caption{Trained with temporal rescaling, end-to-end ResNet18 closely matches frozen SignRep at 10\% of the CSL-Daily labels and is
    ahead at 15\% and 20\%. Dev WER (mean $\pm$ sample std; three seeds, $^{\ast}$five). Recipe of the conference version: CorrNet's
    CSL-Daily recipe for ResNet18, without temporal rescaling; the last column adds the rescaling that CorrNet uses on PHOENIX-2014.
    Three-seed cells are published~\cite{coldhands2026}, at their published precision; the published three-seed value of SignRep
    at 10\% is 54.9 $\pm$ 0.56. Bold: lowest WER per row, and any arm whose seeds overlap with it. $^{\dagger}$Seed sets were fixed in
    the registration. At 15\%, the test uses SignRep runs from one GPU type (""" + f"{a15:.1f}" + r"""); the published seeds give
    """ + f"{tab['signrep'][15][0]:.1f}" + r""" and the same outcome.}
  \label{tab:csllabels}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    & \multicolumn{2}{c}{Frozen features} & \multicolumn{2}{c}{ResNet18, end-to-end}\\
    \cmidrule(lr){2-3}\cmidrule(l){4-5}
    Labels & SignRep & Kinetics-MAE & conference recipe & + temporal rescaling\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")
    assert min(seeds[("signrep", 15)]) > max(seeds[("rescaled", 15)]) and min(dev(L["sr_test"][15])) > max(seeds[("rescaled", 15)])   # "same outcome"
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for arm, lab, mk, col, ls in (("kinetics", "Kinetics-MAE, frozen", "s", GRAY, "-"), ("signrep", "SignRep, frozen", "o", BLUE, "-"),
                                  ("resnet18", "ResNet18, conference recipe", "^", ORANGE, ":"),
                                  ("rescaled", "ResNet18, + temporal rescaling", "^", ORANGE, "-")):
        xs = sorted(tab[arm])
        ax.errorbar(xs, [tab[arm][x][0] for x in xs], yerr=[tab[arm][x][1] or 0 for x in xs], marker=mk, color=col, ls=ls, lw=1.5,
                    ms=5, capsize=2, label=lab, mfc="white" if (arm == "resnet18") else col)
    ax.set_xscale("log"); ax.set_xticks([10, 15, 20, 25, 50, 100]); ax.set_xticklabels(["10", "15", "20", "25", "50", "100"]); ax.minorticks_off()
    ax.set_xlabel("training labels (%)"); ax.set_ylabel("dev WER (%)"); ax.set_ylim(25, 85); tidy(ax)
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_csl_labels.pdf"))
    plt.close(fig)
    return {"p15": p15, "p20": p20, "d20": d20, "p15t": p15t, "d15t": d15t, "p20t": p20t, "d20t": d20t,
            "pub10_mean": st.mean(json.load(open(os.path.join(RES, "p10_published_resnet18_perseed.json")))["dev_wer"].values()),
            "s15": s15, "r15": r15, "s20": s20, "r20": r20, "tab": tab}


# ------------------------------------------------------------------ PHOENIX-2014 labels (table + figure)
def phoenix_labels():
    t = "phx_labels"
    fold = {
        "signrep": {5: [f"20261025_e5e_signrep_frozen_p05_phoenix_s{s}" for s in range(5)],
                    10: [f"20261020_e5_signrep_frozen_p10_phoenix_s{s}" for s in range(3)] +
                        [f"20261020_e5c_signrep_frozen_p10_phoenix_s{s}" for s in (3, 4)],
                    15: [f"20261020_e5_signrep_frozen_p15_phoenix_s{s}" for s in range(3)],
                    25: [f"20261020_e5_signrep_frozen_p25_phoenix_s{s}" for s in range(3)],
                    50: [f"20261020_e5_signrep_frozen_p50_phoenix_s{s}" for s in (0, 1)] +
                        ["20261020_e5_signrep_frozen_p50_phoenix_r2_s2"]},
        "kinetics": {5: [f"20261025_e5e_kinetics_latent_frozen_p05_phoenix_s{s}" for s in range(5)],
                     10: [f"20261020_e5_kinetics_latent_frozen_p10_phoenix_s{s}" for s in range(3)] +
                         [f"20261020_e5c_kinetics_latent_frozen_p10_phoenix_s{s}" for s in (3, 4)],
                     15: [f"20261020_e5_kinetics_latent_frozen_p15_phoenix_s{s}" for s in range(3)],
                     25: [f"20261020_e5_kinetics_latent_frozen_p25_phoenix_s{s}" for s in range(3)],
                     50: [f"20261020_e5_kinetics_latent_frozen_p50_phoenix_r2_s{s}" for s in range(3)]},
        "resnet18": {5: [f"20261025_e5f_resnet18_e2e_p05_phoenix_s{s}" for s in range(5)],
                     **{fr: [f"20261020_e5b_resnet18_e2e_p{fr}_phoenix_s{s}" for s in range(3)] for fr in (10, 15, 25, 50)}},
        # E7 (pre-registered, docs/E7_phoenix_ft_spec.md): the conference 3-block SignRep fine-tuning recipe, 5% and 10% only
        "ft": {fr: [f"20261030_e7_signrep_ft3_p{fr:02d}_phoenix_s{s}" for s in range(3)] for fr in (5, 10)},
    }
    names = {"signrep": "SignRep", "kinetics": "Kinetics-MAE", "resnet18": "ResNet18 e2e", "ft": "SignRep 3-block FT"}
    R = {arm: {fr: runs(v, t, f"PHOENIX-2014 {fr}\\%, {names[arm]}") for fr, v in d.items()} for arm, d in fold.items()}
    _, p5, _ = e6.exact_permutation_test([d for d, _ in R["signrep"][5]], [d for d, _ in R["resnet18"][5]])
    _, p5t, _ = e6.exact_permutation_test([x for _, x in R["signrep"][5]], [x for _, x in R["resnet18"][5]])
    # E7 vs ResNet18 (pre-registered, dev primary)
    pft = {fr: e6.exact_permutation_test([d for d, _ in R["ft"][fr]], [d for d, _ in R["resnet18"][fr]])[1] for fr in (5, 10)}
    rows, arms = [], ("signrep", "kinetics", "resnet18", "ft")
    for fr in (5, 10, 15, 25, 50):
        cells = []
        marks = rank_marks([ms([d for d, _ in R[a][fr]])[0] if fr in R[a] else None for a in arms])
        for arm, fm in zip(arms, marks):
            if fr not in R[arm]:
                cells.append("--")
                continue
            v = R[arm][fr]
            assert len(v) in (3, 5)
            cells.append(fm(f(ms([d for d, _ in v]))) + ("" if len(v) == 3 else r"$^{\ast}$"))
        rows.append(f"    {fr}\\% & " + " & ".join(cells) + r" \\")
    rows.append(r"    100\% (published) & \textbf{32.10} & 41.90 & -- & -- \\")
    write("tab_phx_labels.tex", r"""\begin{table}[t]
  \caption{On PHOENIX-2014, end-to-end training is ahead of frozen SignRep at every budget from 5\% to 50\%. Dev WER (mean $\pm$ sample
    std; three seeds, $^{\ast}$five). ResNet18 uses CorrNet's PHOENIX-2014 recipe, which includes temporal rescaling. Last column:
    SignRep with its last three Hiera blocks fine-tuned, run at 5\% and 10\%. Bold: lowest WER per row; underline: second lowest
    (rows with at least three arms). 100\%: as published~\cite{coldhands2026}; end-to-end ResNet18 was not run there. For reference, the
    released CorrNet checkpoint scores 18.9 / 19.7 dev / test WER with our evaluation~\cite{coldhands2026}.}
  \label{tab:phxlabels}
  \centering\small
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    Labels & \makecell{SignRep\\(frozen)} & \makecell{Kinetics-MAE\\(frozen)} & \makecell{ResNet18\\(end-to-end)}
      & \makecell{SignRep\\(3 blocks tuned)}\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    published_100 = {"signrep": 32.10, "kinetics": 41.90}       # conference version, frozen arms, all labels
    for arm, lab, mk, col in (("kinetics", "Kinetics-MAE, frozen", "s", GRAY), ("signrep", "SignRep, frozen", "o", BLUE),
                              ("ft", "SignRep, 3 blocks tuned", "D", AQUA), ("resnet18", "ResNet18, end-to-end (rescaling)", "^", ORANGE)):
        xs = sorted(R[arm])
        line = ax.errorbar(xs, [ms([d for d, _ in R[arm][x]])[0] for x in xs],
                           yerr=[ms([d for d, _ in R[arm][x]])[1] for x in xs], marker=mk, color=col, lw=1.5, ms=5, capsize=2, label=lab)
        if arm in published_100:                                  # hollow marker, dotted link: published, not re-run
            c = line[0].get_color()
            ax.plot([xs[-1], 100], [ms([d for d, _ in R[arm][xs[-1]]])[0], published_100[arm]], ls=":", color=c)
            ax.plot([100], [published_100[arm]], marker=mk, mfc="none", color=c, ls="none")
    ax.set_xscale("log"); ax.set_xticks([5, 10, 15, 25, 50, 100]); ax.set_xticklabels(["5", "10", "15", "25", "50", "100"]); ax.minorticks_off()
    ax.set_xlabel("training labels (%)"); ax.set_ylabel("dev WER (%)"); ax.set_ylim(20, 95); tidy(ax)
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phx_labels.pdf"))
    plt.close(fig)
    return {"p5": p5, "p5t": p5t, "pft": pft, "R": R}


# ------------------------------------------------------------------ Figure: probe vs pretraining budget
def fig_probe():
    v = json.load(open(os.path.join(RES, "20261021_probe_variance_P1c", "metrics.json")))["probes"]
    SOURCES.append(("fig_probe", "results/journal/20261021_probe_variance_P1c"))

    def one(rel):
        SOURCES.append(("fig_probe", f"results/journal/{rel}"))
        m = json.load(open(os.path.join(RES, rel, "metrics.json")))
        return m["map"], m["map_cv_std"]

    def var(key):
        x = v[key]
        return x["map"], x["map_cv_std"]

    start = var("start_kinetics_mae")
    series = {
        "Kin-Pix (Kinetics, pixel MAE)": [(0, start), (1, var("pA_1M")), (2, var("pA_2M")), (3, var("pA_3M"))],
        "Sign-Pix (How2Sign, pixel MAE)": [(0, start), (0.5, one("20261021_probe_pB_500k")), (1, var("pB_1M")),
                                      (2, var("pB_2M")), (3, var("pB_3M"))],
        "Sign-Pose (How2Sign, pose objective)": [(0, start), (0.5, one("20261022_probe_pD_3Mrun_500k")),
                                              (1, one("20261024_probe_pD_1M")), (2, one("20261024_probe_pD_2M")),
                                              (3, one("20261024_probe_pD_3M"))],
    }
    seed1 = {"Kin-Pix (Kinetics, pixel MAE)": one("20261106_probe_pA_ps1_3M"),
             "Sign-Pix (How2Sign, pixel MAE)": one("20261026_probe_pB_ps1_3M"),
             "Sign-Pose (How2Sign, pose objective)": one("20261026_probe_pD_ps1_3M")}
    # size-matched pose arms at 13.48 h (pretraining seed 0), dashed
    matched = {"Kin-Pose$'$ (hand-visible Kinetics, pose objective)": [(0, start)] + [
                   (x, one(f"20261112_probe_pC_{b}")) for x, b in ((0.5, "500k"), (1, "1M"), (2, "2M"), (3, "3M"))],
               "Sign-Pose$'$ (How2Sign 13.48 h, pose objective)": [(0, start)] + [
                   (x, one(f"20261112_probe_pDprime_{b}")) for x, b in ((0.5, "500k"), (1, "1M"), (2, "2M"), (3, "3M"))]}
    anchor = one("20261021_probe_anchor_signrep_latent")
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for (lab, pts), mk, col in zip(series.items(), ("s", "o", "D"), (GRAY, BLUE, AQUA)):
        line = ax.errorbar([x for x, _ in pts], [y[0] for _, y in pts], yerr=[y[1] for _, y in pts], marker=mk, color=col,
                           capsize=3, label=lab)
        if lab in seed1:
            ax.plot([{"Kin-Pix": 3.16, "Sign-Pix": 3.08}.get(lab.split(" ")[0], 3.08)], [seed1[lab][0]], marker=mk, mfc="none",
                    color=line[0].get_color(), ls="none")
    for (lab, pts), mk, col in zip(matched.items(), ("^", "v"), (GRAY, AQUA)):
        ax.errorbar([x for x, _ in pts], [y[0] for _, y in pts], yerr=[y[1] for _, y in pts], marker=mk, ls="--", color=col, mfc="white",
                    capsize=3, label=lab)
    ax.axhline(anchor[0], color="k", ls="--", lw=1)
    ax.text(0.05, anchor[0] + 0.003, "released SignRep (latent)", fontsize=8)
    ax.set_xlabel("continued-pretraining clips (millions)"); ax.set_ylabel("dev-CV gloss probe mAP")
    ax.set_ylim(0, 0.24); tidy(ax); ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_probe_budget.pdf"), bbox_inches="tight", pad_inches=0.03); plt.close(fig)


# ------------------------------------------------------------------ Figure: 2x2 interaction + gradient-share diagnostic
def fig_pc_diagnostic(vals):
    """(a) Frozen dev WER of the size-matched 2x2 (13.48 h, pretraining seed 0, 3 head seeds; descriptive).
    (b) Encoder gradient norm of the weighted variance / covariance terms relative to the weighted pose terms at 500k
    clips (grad_attribution_500k.json), summed (paper-literal) vs divided by D, and the 500k dev-CV probe of each run."""
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    corp = (("hand-visible Kinetics", ("pAprime", "pC"), GRAY), ("How2Sign subset", ("pBprime", "pDprime"), BLUE))
    inter = {}
    for ds, dsl, ls, mk in (("csl", "CSL-Daily", "-", "o"), ("phoenix", "PHOENIX-2014", "--", "s")):
        mean = {a: st.mean(d for d, _ in vals[(a, ds)]) for a in ("pAprime", "pC", "pBprime", "pDprime")}
        inter[ds] = (mean["pDprime"] - mean["pC"]) - (mean["pBprime"] - mean["pAprime"])
        for cl, (a_pix, a_pose), col in corp:
            y = [ms([d for d, _ in vals[(a, ds)]]) for a in (a_pix, a_pose)]
            axa.errorbar([0, 1], [m for m, _ in y], yerr=[s_ for _, s_ in y], color=col, ls=ls, marker=mk, capsize=3,
                         label=f"{cl}, {dsl}")
    axa.set_xticks([0, 1]); axa.set_xticklabels(["pixel MAE", "pose objective"]); axa.set_xlim(-0.3, 1.3)
    axa.set_ylabel("frozen dev WER (%)")
    axa.set_title("(a) 13.48 h arms; pose and pixel arms\nalso differ in mask ratio and batching", fontsize=9); tidy(axa)
    axa.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
               title=f"interaction: {inter['csl']:+.2f} (CSL-Daily), {inter['phoenix']:+.2f} (PHOENIX-2014) dev WER",
               title_fontsize=7.4)
    runs_ = (("summed (as written)", "20261021_pilot_pD_signrep_500k_s0", "20261021_pD_pilot_500k_comparison", "P-D 500k",
              "tab:red"),
             ("divided by $D$", "20261021_diag1_pD_regmean_500k_s0", "20261022_pD_diag1_500k_comparison",
              "P-D diag1 500k", "tab:green"))
    terms, width = ("var", "cov"), 0.36
    for i, (lab, rel, cmp_, key, col) in enumerate(runs_):
        g = json.load(open(os.path.join(RES, rel, "grad_attribution_500k.json")))["summary"]
        c = json.load(open(os.path.join(RES, cmp_, "metrics.json")))["probes"]
        SOURCES.append(("fig_pc_diagnostic", f"results/journal/{rel}"))
        SOURCES.append(("fig_pc_diagnostic", f"results/journal/{cmp_}"))
        r = [g[t]["encoder_norm_over_recon"] for t in terms]
        x = np.arange(2) + (i - 0.5) * width
        axb.bar(x, r, width, color=col, label=f"{lab}: probe {c[key]['map']:.4f}")
        for xi, ri in zip(x, r):
            axb.text(xi, ri * 1.25, f"{ri:.3g}$\\times$", ha="center", fontsize=7.5)
        LOGGED.append((f"grad ratio {lab}", ", ".join(f"{t} {v:.4f}" for t, v in zip(terms, r)), rel))
        LOGGED.append((f"probe 500k {lab}", f"{c[key]['map']:.4f}", cmp_))
    pb = json.load(open(os.path.join(RES, runs_[0][2], "metrics.json")))["probes"]["P-B 500k"]["map"]
    axb.axhline(1, color="k", lw=0.8, ls=":")
    axb.text(0.32, 1.45, "= pose terms", fontsize=7.2, ha="center")
    axb.set_yscale("log"); axb.set_ylim(0.01, 5e4); axb.set_xticks([0, 1])
    axb.set_xticklabels(["variance term", "covariance term"]); axb.set_ylabel("encoder gradient / pose gradient")
    axb.set_title("(b) regulariser gradient share at 500k clips", fontsize=9)
    axb.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1,
               title=f"500k gloss probe (pixel arm: {pb:.4f})", title_fontsize=7.4)
    LOGGED.append(("probe 500k pixel arm (P-B)", f"{pb:.4f}", runs_[0][2]))
    LOGGED.append(("interaction (13.48 h, dev WER)", f"CSL-Daily {inter['csl']:.2f}, PHOENIX-2014 {inter['phoenix']:.2f}",
                   "20261112_partC_*_3M_frozen_*"))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pc_diagnostic.pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ------------------------------------------------------------------ Supplementary figure: pretraining losses vs probe
LOGGED = []      # (quantity, value, source) of logged values typed in the text -> paper/journal/LOGGED_VALUES.md
PRETRAIN = {("Kin-Pix", 0): "20261019_pretrain_pA_kinetics_3M_s0", ("Kin-Pix", 1): "20261102_pretrain_pA_kinetics_3M_s1",
            ("Sign-Pix", 0): "20261020_pretrain_pB_how2sign_3M_s0", ("Sign-Pix", 1): "20261023_pretrain_pB_how2sign_3M_s1",
            ("Sign-Pose", 0): "20261022_pretrain_pD_how2sign_regmean_3M_s0",
            ("Sign-Pose", 1): "20261023_pretrain_pD_how2sign_regmean_3M_s1", ("Sign-Pose", 2): "20261130_pretrain_pD_how2sign_regmean_3M_s2",
            **{("Kin-Pix-M", p): f"20261130_pretrain_pAm_kinetics_pixelm_3M_s{p}" for p in (0, 1, 2)},
            **{("Sign-Pix-M", p): f"20261130_pretrain_pBm_how2sign_pixelm_3M_s{p}" for p in (0, 1, 2)},
            **{("Sign-Pix-C", p): f"20261207_pretrain_pBc_how2signcrop_pixelm_3M_s{p}" for p in (0, 1, 2)}}


def train_curve(rel, key):
    L = [json.loads(l) for l in open(os.path.join(RES, rel, "train", "train_log.jsonl")) if l.startswith('{"step"')]
    SOURCES.append(("fig_pretrain_loss", f"results/journal/{rel}"))
    return np.array([x["clips"] for x in L], float), np.array([x[key] for x in L], float)


def fig_pretrain_loss():
    """Supplementary figure: training loss of every 53.7 h arm and pretraining seed (solid / dotted / dashed = seeds 0 / 1 / 2). Curves:
    running mean over 50 logged steps (32k clips), dot = first logged step.
    Text values: first logged step (640 clips, learning rate ~2e-7, i.e. the start checkpoint on that corpus) and the
    mean over the last 50k clips."""
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    col = {"Kin-Pix": GRAY, "Kin-Pix-M": GRAY, "Sign-Pix": BLUE, "Sign-Pix-M": BLUE, "Sign-Pix-C": ORANGE, "Sign-Pose": AQUA}
    panel = {"Kin-Pix": 0, "Sign-Pix": 0, "Kin-Pix-M": 1, "Sign-Pix-M": 1, "Sign-Pix-C": 1, "Sign-Pose": 2}
    k = np.ones(50) / 50
    for arm in panel:
        for ps in sorted(p for a, p in PRETRAIN if a == arm):
            c, y = train_curve(PRETRAIN[(arm, ps)], "loss" if arm != "Sign-Pose" else "l_recon_weighted")
            ax = axs[panel[arm]]
            ax.plot(c[49:] / 1e6, np.convolve(y, k, "valid"), color=col[arm], ls=("-", ":", "--")[ps], lw=1, label=arm if ps == 0 else None)
            ax.plot(c[0] / 1e6, y[0], marker="o", ms=3, color=col[arm])
            LOGGED.append((f"{arm} seed {ps} {'pixel' if arm != 'Sign-Pose' else 'weighted pose'} loss: first logged "
                           "step / mean of last 50k clips", f"{y[0]:.6f} / {y[c > c[-1] - 50000].mean():.6f}",
                           PRETRAIN[(arm, ps)]))
    for ax, t in zip(axs, ("(a) pixel loss, mask ratio 0.9", "(b) pixel loss, mask ratio 0.8", "(c) weighted pose loss")):
        ax.set_title(t, fontsize=8.5); ax.set_xlabel("clips (millions)", fontsize=8); tidy(ax); ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("training loss"); axs[0].set_ylim(0, 0.6); axs[1].set_ylim(0, 0.6); axs[2].set_ylim(0, None)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pretrain_loss.pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    with open(os.path.join(REPO, "paper", "journal", "LOGGED_VALUES.md"), "w") as fh:
        fh.write("# Logged values typed in the journal text (generated by scripts/paper_assets.py; do not edit)\n\n"
                 "Read from train_log.jsonl / grad_attribution_500k.json / comparison metrics.json of the run folders "
                 "below (results/journal/). A record for scripts/check_numbers.py.\n\n| quantity | value | source |\n"
                 "|---|---|---|\n")
        for q, val, src in LOGGED:
            fh.write(f"| {q} | {val} | {src} |\n")


# ------------------------------------------------------------------ Table: benchmark context (literature + ours)
# Values reported by each paper for its own full method (dev / test WER), checked against the papers' own tables on
# 2026-11-24: VAC arXiv 2104.02330 (Table 3); TLP arXiv 2207.08734 (Tables 2-3); SEN arXiv 2211.17081 (Tables 6-7);
# CorrNet arXiv 2303.03202 (Tables 8-9); TwoStream-SLR arXiv 2211.01367 (Table 1). None = not reported by that paper.
# SMKD (ICCV 2021): PHOENIX-2014 20.8 / 21.0, CSL-Daily not reported (it evaluates PHOENIX-2014 and PHOENIX-2014T only);
# read from the paper by the authors on 2026-11-24 (the CVF page refused automated access).
LIT = [("VAC~\\cite{vac}", "RGB, end-to-end", (21.2, 22.3), None),
       ("SMKD~\\cite{smkd}", "RGB, end-to-end", (20.8, 21.0), None),
       ("TLP~\\cite{hu2022tlp}", "RGB, end-to-end", (19.7, 20.8), None),
       ("SEN~\\cite{hu2023sen}", "RGB, end-to-end", (19.5, 21.0), (31.1, 30.7)),
       ("CorrNet~\\cite{corrnet}", "RGB, end-to-end", (18.8, 19.4), (30.6, 30.1)),
       ("TwoStream-SLR~\\cite{twostream}", "RGB + keypoints, end-to-end", (18.4, 18.8), (25.4, 25.3)),
       # added 2026-11-30, checked against the papers: C2SLR CVPR 2022 Table 6 (CVF PDF p. 8; no CSL-Daily result);
       # CorrNet+ arXiv 2404.11111 v1 Tables X-XI (published venue not verified: cited as arXiv);
       # Uni-Sign ICLR 2025, arXiv v3 Table 4, RGB+pose (no PHOENIX-2014 CSLR result)
       ("C2SLR~\\cite{c2slr}", "RGB, keypoint-supervised attention", (20.5, 20.4), None),
       ("CorrNet+~\\cite{corrnetplus}", "RGB, end-to-end", (18.0, 18.2), (28.6, 28.2)),
       ("Uni-Sign~\\cite{unisign}", "RGB + pose, sign-video pretraining", None, (26.7, 26.0))]


def table_context():
    def c(x):
        return "-- & --" if x is None else f"{x[0]:.1f} & {x[1]:.1f}"
    A = PUBLISHED
    rows = [f"    {n} & {t} & {c(p)} & {c(d)}" + r" \\" for n, t, p, d in LIT]
    rows += [r"    \midrule",
             r"    CorrNet, released checkpoint (our evaluation) & RGB, end-to-end & 18.9 & 19.7 & 30.6 & 30.1 \\",
             r"    ResNet18 + CorrNet head (ours, published) & RGB, end-to-end & -- & -- & 29.8 & 29.9 \\",
             r"    \midrule",
             f"    Kinetics-MAE (start checkpoint), published & frozen Hiera-B + CorrNet head & "
             f"{A['phx_ladder']['none'][0][0]:.2f} & {A['phx_ladder']['none'][1][0]:.2f} & "
             f"{A['csl_ladder']['none'][0][0]:.2f} & {A['csl_ladder']['none'][1][0]:.2f}" + r" \\",
             f"    SignRep, published & frozen Hiera-B + CorrNet head & {A['phx_ladder']['sign'][0][0]:.2f} & "
             f"{A['phx_ladder']['sign'][1][0]:.2f} & {A['csl_ladder']['sign'][0][0]:.2f} & "
             f"{A['csl_ladder']['sign'][1][0]:.2f}" + r" \\"]
    write("tab_context.tex", r"""\begin{table}[t]
  \caption{Benchmark context, 100\% of the training labels (WER). Upper part: values reported by each paper for its full
    method (-- : not reported there). Middle: the CorrNet release evaluated with our pipeline and our end-to-end
    baseline. Lower part: the frozen encoders studied here, under CorrNet's head. This study attributes the gain of a
    frozen encoder; it makes no state-of-the-art claim.}
  \label{tab:context}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}llcccc@{}}
    \toprule
    & & \multicolumn{2}{c}{PHOENIX-2014} & \multicolumn{2}{c}{CSL-Daily}\\
    \cmidrule(lr){3-4}\cmidrule(lr){5-6}
    Method & Input and front-end & dev & test & dev & test\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")


# ------------------------------------------------------------------ LoRA runs (text of Sec. 8.1; per-seed table only)
def lora_runs():
    for arm, name in (("signrep", "SignRep"), ("kinetics", "Kinetics-MAE")):
        runs([f"20261101_l1b_lora_{arm}_p10_csl_s0"], "lora", f"CSL-Daily 10\\%, {name} + LoRA")


# ------------------------------------------------------------------ E8 runs (Appendix table typed from E8_stats.md; per-seed table)
def e8_runs():
    for fr, seeds in ((5, range(5)), (10, range(3))):
        runs([f"20261102_e8a_resnet18_e2e_norescale_p{fr:02d}_phoenix_s{s}" for s in seeds], "e8",
             f"PHOENIX-2014 {fr}\\%, ResNet18 e2e, no rescaling")
        runs([f"20261102_e8b_signrep_frozen_resample_p{fr:02d}_phoenix_s{s}" for s in seeds], "e8",
             f"PHOENIX-2014 {fr}\\%, SignRep frozen, rescaled features")
        # E9 5% seed 1 is the rerun in _r2_s1 (the first run was killed in epoch 3 and has no metrics.json)
        runs([f"20261117_e9_signrep_ft3_rescale_p{fr:02d}_phoenix_{'r2_s1' if (fr, s) == (5, 1) else f's{s}'}"
              for s in range(3)], "e9", f"PHOENIX-2014 {fr}\\%, SignRep 3-block FT, rescaling")


def text_runs():
    """Runs cited in the text only (no main table), listed in the per-seed table: the pass-matched 1M frozen heads of
    the size-matched pose arms (Sec. 5.4) and the released SignRep pooled latent on PHOENIX-2014 (E10, Sec. 5.3)."""
    runs(["20261016_e0_signrep_frozen_r2_s0"], "validation", "CSL-Daily, SignRep (pipeline validation)")
    for arm, short in (("pC", r"\KinPoseP{}"), ("pDprime", r"\SignPoseP{}")):
        for ds, dsl in (("csl", "CSL-Daily"), ("phoenix", "PHOENIX-2014")):
            runs([f"20261112_partC_{arm}_1M_frozen_{ds}_s{h}" for h in (0, 1, 2)], "pc1M",
                 f"{dsl}, {short} (13.48\\,h, 1M clips)")
    runs([f"20261117_e10_signrep_latent_frozen_phoenix_s{h}" for h in (0, 1, 2)], "e10",
         "PHOENIX-2014, SignRep pooled latent")
    # 2026-11-30: the 500k frozen heads of the mask-ratio control (Appendix table tab:p6, WER column;
    # B1) and the two 60-epoch convergence runs (Appendix C) are new runs too.
    for rel, label in (("pB", r"\SignPix{}"), ("p6a", r"pixel at \SignPose{} settings"),
                       ("p6b", r"\SignPose{}, pose terms only"), ("pDdiag1", r"\SignPose{} (diagnostic run)")):
        runs([f"20261125_b1_{rel}_500k_frozen_phoenix_s{h}" for h in (0, 1, 2)], "b1",
             f"PHOENIX-2014, {label}, 500k clips")
    runs(["20261020_e4c_kinetics_latent_frozen_phoenixT_60ep_s0"], "convergence",
         "PHOENIX-2014T, Kinetics-MAE, 60 epochs")
    runs(["20261022_e5d_resnet18_e2e_p25_phoenix_60ep_s1"], "convergence",
         "PHOENIX-2014 25\\%, ResNet18 e2e, 60 epochs")


# ------------------------------------------------------------------ Table: heads
def table_heads():
    t = "heads"
    hn, an = {"tlp": "TLP", "transformer": "Transformer-CTC"}, {"signrep": "SignRep", "kinetics": "Kinetics-MAE"}
    R = {h: {a: runs([f"20261028_h1_{h}_{a}_frozen_csl_s{s}" for s in range(3)], t, f"CSL-Daily, {hn[h]} head, {an[a]}")
             for a in ("signrep", "kinetics")} for h in ("tlp", "transformer")}
    txt = open(os.path.join(RES, "param_counts.md")).read()
    SOURCES.append((t, "results/journal/param_counts.md"))

    def params(label):
        m = re.search(r"^\| " + re.escape(label) + r" \|[^\n]*?\| ([\d,]+) \([\d.]+M\) \| [\d,]+", txt, re.M)
        return int(m.group(1).replace(",", "")) / 1e6

    prm = {"CorrNet": params("CorrNet frozen head"), "BiLSTM-CTC": params("BiLSTM-CTC frozen head"),
           "TLP": params("TLP frozen head (H1)"), "Transformer-CTC": params("Transformer-CTC frozen head (H1)")}
    rows, out = [], {}
    for name, pub in PUBLISHED["heads"].items():
        sd, stt, kd, kt = pub
        bs, bk = rank_marks([sd[0], kd[0]], underline=False)
        rows.append(f"    {name} (published) & {prm[name]:.1f} & {bs(f(sd))} & {bk(f(kd))} & {kd[0] - sd[0]:+.1f} \\\\")
    for h, name in (("tlp", "TLP"), ("transformer", "Transformer-CTC")):
        sd = ms([d for d, _ in R[h]["signrep"]]); kd = ms([d for d, _ in R[h]["kinetics"]])
        _, p, _ = e6.exact_permutation_test([d for d, _ in R[h]["kinetics"]], [d for d, _ in R[h]["signrep"]])
        sep = max(d for d, _ in R[h]["signrep"]) < min(d for d, _ in R[h]["kinetics"])
        out[name] = (sd, kd, p, sep)
        bs, bk = rank_marks([sd[0], kd[0]], underline=False)
        rows.append(f"    {name} (new) & {prm[name]:.1f} & {bs(f(sd))} & {bk(f(kd))} & {kd[0] - sd[0]:+.1f} \\\\")
    write("tab_heads.tex", r"""\begin{table}[t]
  \caption{Frozen SignRep vs.\ frozen Kinetics-MAE under four recognition heads (CSL-Daily, 100\% labels, dev WER,
    mean $\pm$ sample std over 3 seeds). Params: trainable parameters of the head (millions; identical for both
    feature arms). Under every head we ran, each SignRep seed is below each Kinetics-MAE seed.
    The Transformer-CTC settings were fixed in advance and not
    tuned. Bold: the lower WER of the two feature arms per head.}
  \label{tab:heads}
  \centering\small
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    Head & Params (M) & SignRep & Kinetics-MAE & Gap\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    return out, prm, R


# ------------------------------------------------------------------ Table + figure: cost (C1)
def cost():
    t = "cost"
    pts = c1.load_points(REPO + "/results/journal", False)
    for p in pts.values():
        SOURCES.append((t, p["dir"]))
    full = {}
    for key, p in pts.items():
        if p["kind"] in ("frozen", "e2e"):
            full[key] = (p["epoch0_s"] + (c1.EPOCHS - 1) * p["epoch_s_mean"]) / 3600
    extract = c1.csl_windows() / pts["extract_signrep"]["windows_per_s_wall"] / 3600
    rows, fr_list = [], (10, 15, 20, 25, 50, 100)
    for fr in fr_list:
        fz, e2 = full[f"frozen_signrep_p{fr}"], full[f"e2e_resnet18_p{fr}"]
        rows.append(f"    {fr}\\% & {pts[f'frozen_signrep_p{fr}']['epoch_s_mean']:.1f} & {fz:.2f} & "
                    f"{pts[f'e2e_resnet18_p{fr}']['epoch_s_mean']:.1f} & {e2:.2f} & {e2 / fz:.1f}$\\times$ & "
                    f"{extract / (e2 - fz):.1f}" + r" \\")
    # GPU-h = first epoch + (EPOCHS - 1) x mean of the later timed epochs (state it in the caption)
    write("tab_cost.tex", r"""\begin{table}[t]
  \caption{Training cost on CSL-Daily, measured on one unshared A100 80GB (one job at a time). Each setting was timed
    for its first epoch and the following epochs (2 for end-to-end, 5 for frozen heads); an epoch includes the dev
    evaluation and checkpoint saving. s/epoch: mean of the timed epochs after the first. GPU-h: wall-clock hours
    projected to the full 40-epoch schedule as the first epoch plus 39 $\times$ s/epoch, so it differs slightly from
    40 $\times$ s/epoch. The frozen pipeline also needs a one-time feature extraction of """ + f"{extract:.1f}" + r""" GPU-h
    (all windows of the three splits at the measured windows per second); break-even: the number of training runs
    after which extraction plus frozen runs cost less than the same number of end-to-end runs. The end-to-end
    recipe is the one without temporal rescaling. Ratios and break-even are computed from unrounded values.}
  \label{tab:cost}
  \centering\small
  \begin{tabular}{@{}lcccccc@{}}
    \toprule
    & \multicolumn{2}{c}{SignRep frozen head} & \multicolumn{2}{c}{ResNet18 end-to-end} & & \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}
    Labels & s/epoch & GPU-h & s/epoch & GPU-h & ratio & break-even (runs)\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(fr_list, [full[f"frozen_signrep_p{x}"] for x in fr_list], "o-", label="frozen head (per run)")
    ax.plot(fr_list, [full[f"e2e_resnet18_p{x}"] for x in fr_list], "^-", label="ResNet18 end-to-end (per run)")
    ax.axhline(extract, color="k", ls="--", lw=1)
    ax.text(10.5, extract * 1.08, "one-time extraction", fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(fr_list); ax.set_xticklabels([str(x) for x in fr_list])
    ax.set_xlabel("training labels (%)"); ax.set_ylabel("GPU-h (A100, 40 epochs, projected)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_cost.pdf"))
    plt.close(fig)
    return full, extract


# ------------------------------------------------------------------ Appendix: per-seed results of every new run
def table_perseed():
    groups = {}
    for label, rel, seed, dev, test in PERSEED:
        groups.setdefault(label, {})[seed] = (dev, test)
    seeds = range(max(s for _, _, s, _, _ in PERSEED) + 1)
    rows = []
    for label, v in groups.items():
        for k, name in ((0, "dev"), (1, "test")):
            cells = [f"{v[s][k]:.1f}" + (r"$^\dagger$" if (label, s) in PUBSEEDS else "") if s in v else ""
                     for s in seeds]
            rows.append(f"    {label if k == 0 else ''} & {name} & " + " & ".join(cells) + r" \\")
        rows.append(r"    \addlinespace[2pt]")
    head = " & ".join(f"seed {s}" for s in seeds)
    write("tab_perseed.tex", r"""{\footnotesize\setlength{\tabcolsep}{3pt}\setlength{\LTcapwidth}{\linewidth}
\begin{longtable}{@{}ll""" + "c" * len(seeds) + r"""@{}}
  \caption{Per-seed WER of every new full-length run in this article (best dev epoch and its test WER, from the run records; the four-epoch LoRA
    pilots are not listed), and of the published 15\% runs used in the five-seed tests. Frozen-head rows: the seed is the head-training seed on fixed features; for the continued-pretraining arms it is
    the head seed for the given pretraining seed. The OSF registration uses the arm names of this article; in the released code, configurations and dated analysis rules
    the arms are indexed as P-A through P-D$'$ (\KinPix{}, \SignPix{}, \SignPose{}: P-A, P-B, P-D; \KinPixP{}, \KinPoseP{},
    \SignPixP{}, \SignPoseP{}: P-A$'$, P-C, P-B$'$, P-D$'$; \KinPixM{}, \SignPixM{}, \SignPixC{}: P-A-M, P-B-M, P-B-C). Empty cells: seed not run. $^\dagger$: published conference runs
    (CSL-Daily 15\%, seeds 0--2), listed for the 5-seed tests; frozen SignRep 15\% seeds 0--2 ran on an RTX 4090, all
    other 15\% runs on an A100.}\label{tab:perseed}\\
  \toprule
  Setting & split & """ + head + r"""\\
  \midrule
  \endfirsthead
  \toprule
  Setting & split & """ + head + r"""\\
  \midrule
  \endhead
""" + "\n".join(rows) + r"""
  \bottomrule
\end{longtable}}
""")
    return len(groups), len(PERSEED)


# ------------------------------------------------------------------ Table 1: the phenomenon (ladder + heads)
def table_phenomenon(phT, heads):
    keys = (("none", "none (start checkpoint)"), ("generic", "+ Kinetics-400 labels"), ("sign", "+ sign video (SignRep)"))
    P, cells = PUBLISHED, {}
    for k, _ in keys:
        T = phT[k]
        cells[k] = [P["csl_ladder"][k][0][0], P["csl_ladder"][k][1][0], P["phx_ladder"][k][0][0], P["phx_ladder"][k][1][0],
                    st.mean(d for d, _ in T), st.mean(x for _, x in T)]
    top = []
    for k, lab in keys:
        top.append(f"    {lab} & " + " & ".join((r"\textbf{%.2f}" if v == min(cells[q][i] for q, _ in keys) else "%.2f") % v
                                               for i, v in enumerate(cells[k])) + r" \\")
    top.append(r"    \addlinespace[2pt]")
    top.append(r"    Gain of SignRep over the start & " + " & ".join(f"{a - b:.1f}" for a, b in zip(cells["none"], cells["sign"])) + r" \\")
    H = {"CorrNet": (P["heads"]["CorrNet"][0][0], P["heads"]["CorrNet"][2][0]),
         "BiLSTM-CTC": (P["heads"]["BiLSTM-CTC"][0][0], P["heads"]["BiLSTM-CTC"][2][0]),
         "TLP": (heads["TLP"][0][0], heads["TLP"][1][0]), "Transformer-CTC": (heads["Transformer-CTC"][0][0], heads["Transformer-CTC"][1][0])}
    hr = [f"    {lab} & " + " & ".join(fmt(H[h]) for h in H) + r" \\" for lab, fmt in
          (("Start checkpoint", lambda v: f"{v[1]:.2f}"), ("SignRep", lambda v: rf"\textbf{{{v[0]:.2f}}}"), ("Gain", lambda v: f"{v[1] - v[0]:.1f}"))]
    write("tab_phenomenon.tex", r"""\begin{table}[t]
  \caption{SignRep's frozen features beat the checkpoint they start from on every benchmark and under every head. WER, means over three
    seeds. (a) Three encoders with the same Hiera-B backbone and the same Kinetics-400 MAE start, which differ in their second
    pretraining stage; CorrNet head. (b) The same comparison under four recognition heads, CSL-Daily dev. CSL-Daily and PHOENIX-2014 in
    (a) and the first two heads in (b) are published~\cite{coldhands2026}; the rest is new. SignRep is read at its released
    projection; \cref{tab:partc} reads it at the pooled latent. Bold: lowest WER per column.}
  \label{tab:phenomenon}\label{tab:ladder}\label{tab:heads}
  \centering\small\setlength{\tabcolsep}{4.5pt}
  \begin{tabular}{@{}lcccccc@{}}
    \toprule
    (a) Second pretraining & \multicolumn{2}{c}{CSL-Daily} & \multicolumn{2}{c}{PHOENIX-2014} & \multicolumn{2}{c}{PHOENIX-2014T}\\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
    stage & dev & test & dev & test & dev & test\\
    \midrule
""" + "\n".join(top) + r"""
    \bottomrule
  \end{tabular}

  \medskip
  \begin{tabular}{@{}lcccc@{}}
    \toprule
    (b) Head & """ + " & ".join(H) + r"""\\
    \midrule
""" + "\n".join(hr) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Supplement: supporting tests (not part of the OSF registration)
def table_supporting(A, csl, phx, HR):
    get = lambda rels: [(metrics(r)["best_dev_wer"], metrics(r)["test_wer"]) for r in rels]
    e8a = {fr: get([f"20261102_e8a_resnet18_e2e_norescale_p{fr:02d}_phoenix_s{s}" for s in q]) for fr, q in ((5, range(5)), (10, range(3)))}
    e8b = {fr: get([f"20261102_e8b_signrep_frozen_resample_p{fr:02d}_phoenix_s{s}" for s in q]) for fr, q in ((5, range(5)), (10, range(3)))}
    e9 = {fr: get([f"20261117_e9_signrep_ft3_rescale_p{fr:02d}_phoenix_{'r2_s1' if (fr, s) == (5, 1) else f's{s}'}" for s in range(3)])
          for fr in (5, 10)}
    R, rows = phx["R"], []

    def row(name, a, b, dated):
        (d, p, _), (dt, pt, _) = (e6.exact_permutation_test([x[k] for x in a], [x[k] for x in b]) for k in (0, 1))
        va, vb = [x[0] for x in a], [x[0] for x in b]
        sep = max(va) < min(vb) or min(va) > max(vb)
        rows.append(f"    {name} & {len(a)} vs.\\ {len(b)} & ${d:+.2f}$ & {pval(p)} & ${dt:+.2f}$ & {pval(pt)} & "
                    f"{'yes' if sep else 'no'} & {dated if isinstance(dated, str) else 'yes' if dated else 'no'}" + r" \\")
    head = lambda t: rows.append(r"    \multicolumn{8}{@{}l}{\emph{" + t + r"}}\\")
    head("PHOENIX-2014 label budgets, against end-to-end ResNet18 (with rescaling)")
    row(r"5\%: frozen SignRep", R["signrep"][5], R["resnet18"][5], True)
    row(r"10\%: frozen SignRep", R["signrep"][10], R["resnet18"][10], False)
    for fr in (5, 10):
        row(f"{fr}\\%: SignRep, 3 blocks fine-tuned", R["ft"][fr], R["resnet18"][fr], True)
    for fr in (5, 10):
        row(f"{fr}\\%: SignRep, 3 blocks fine-tuned with rescaling", e9[fr], R["resnet18"][fr], True)
    for fr in (5, 10):
        row(f"{fr}\\%: frozen SignRep, rescaled features", e8b[fr], R["resnet18"][fr], True)
    head("PHOENIX-2014 label budgets, frozen SignRep against ResNet18 without rescaling")
    for fr in (5, 10):
        row(f"{fr}\\%: frozen SignRep", R["signrep"][fr], e8a[fr], True)
    head("CSL-Daily label budgets, frozen SignRep against ResNet18 without rescaling (conference recipe)")
    row(r"15\%", csl["s15"], csl["r15"], False)
    row(r"20\%", csl["s20"], csl["r20"], False)
    head("CSL-Daily, all labels, frozen SignRep against the start checkpoint")
    row("TLP head", HR["tlp"]["signrep"], HR["tlp"]["kinetics"], True)
    row("Transformer-CTC head", HR["transformer"]["signrep"], HR["transformer"]["kinetics"], True)
    head(r"Corpus at the original pixel settings, \SignPix{} against \KinPix{}")
    pair = lambda arm, ds: list(zip(b2.flat(A[(arm, ds, "")]), b2.flat(A[(arm, ds, "")], "test")))
    for ds in b2.DS:
        row(DS_NAME[ds] + r"$^{\ddagger}$", pair("pB", ds), pair("pA", ds), "partly")
    write("tab_supporting.tex", r"""\begin{table*}[t]
  \caption{Supporting comparisons that are not part of the OSF registration. WER difference, first-named minus second-named arm (negative:
    the first is better), with exact two-sided permutation $p$ over training runs. ``Separated'': every dev run of one side is
    better than every dev run of the other. ``Dated rule'': comparison and reading were written down before the runs of the new arm
    (yes) or afterwards (no: post hoc). With three runs per side, $p$ cannot be lower than 0.10. $^{\ddagger}$The rule was fixed before the
    second \KinPix{} pretraining seed, when the other three seeds were known. The six runs per arm are three heads for each of two
    pretraining seeds, so $p$ treats nested runs as independent and reflects head-seed noise.}
  \label{tab:supporting}
  \centering\footnotesize
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{@{}lccccccc@{}}
    \toprule
    Comparison & runs & dev & $p$ & test & $p$ & separated & dated rule\\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table*}
""")


# ------------------------------------------------------------------ Figure 1: design
H2S_ROOT = os.path.join(REPO, "data")       # How2Sign keypoints (not in git; configs/machine/lab1.yaml host)
# Example window of the schematic: one of 1,500 clips drawn with default_rng(0), with shares near the corpus means and both hands
# well tracked. Only OpenPose keypoints are drawn, no video frame (How2Sign frames are CC BY-NC 4.0).
EXAMPLE = ("0FrdEk0KBzg_4-1-rgb_front.mp4", 36)
HAND = [(0, f) for f in (1, 5, 9, 13, 17)] + [(b + k, b + k + 1) for b in (1, 5, 9, 13, 17) for k in range(3)]
BONES = [(0, 3), (0, 1), (1, 2), (3, 4), (4, 5)] + [(19 + a, 19 + b) for a, b in HAND] + [(40 + a, 40 + b) for a, b in HAND]


def framing_panels():
    """[(keypoints (61, 3) in 7x7 grid units, 7x7 mask of cells overlapping the signer's keypoint box, box)] for the full frame
    (centre square) and the registered crop. The box is that of the two frames of one mask-unit time slot, as in the check."""
    import csv
    name, t = EXAMPLE
    box = next(r for r in csv.DictReader(open(os.path.join(RES, "20261203_cr_crop_checks_final", "boxes.tsv")), delimiter="\t")
               if r["name"] == name)
    kp = np.load(os.path.join(H2S_ROOT, "how2sign_kp61", name[:-4] + ".npy"))[t:t + 2]
    p = kp[:, np.r_[0:6, 8:19, 19:61]].reshape(-1, 3); p = p[p[:, 2] >= 0.5][:, :2]
    w, h = int(box["raw_w"]), int(box["raw_h"])
    out = []
    for x0, y0, side in (((w - h) // 2, 0, h), (int(box["x0"]), int(box["y0"]), int(box["side"]))):
        k = kp[0].copy(); k[:, :2] = (k[:, :2] - [x0, y0]) * 7 / side
        q = np.clip((p - [x0, y0]) * 7 / side, 0, 7)
        (a0, b0), (a1, b1) = q.min(0), q.max(0)
        m = np.zeros((7, 7), bool)
        m[int(np.floor(b0)):int(np.ceil(b1)), int(np.floor(a0)):int(np.ceil(a1))] = True
        out.append((k, m, (a0, b0, a1, b1)))
    return out


def fig_design(overlap):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig = plt.figure(figsize=(7.3, 4.7))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 73); ax.set_ylim(0, 47); ax.axis("off")

    def box(x, y, w, h, fc="white", ec="0.6", lw=0.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=lw, ls=ls))
    arrow = lambda x0, y0, x1, y1: ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.9, shrinkA=0, shrinkB=0))
    T = lambda x, y, t, **k: ax.text(x, y, t, **{"ha": "center", "va": "center", "fontsize": 7.6, "color": INK, **k})
    box(18, 42.4, 37, 3.6, fc="0.95"); T(36.5, 44.2, "Kinetics-400 MAE, Hiera-B (start checkpoint)", weight="bold")
    T(36.5, 40.7, "continued for 3M clips: mask ratio 0.8, 16 videos $\\times$ 2 windows, 3 pretraining seeds per arm", fontsize=7, color=MUTED)
    cards = [("pAm", GRAY, "Kinetics-400", "full frame", "pixels", 0, "corpus"), ("pBm", BLUE, "How2Sign", "full frame", "pixels", None, "reference arm"),
             ("pBc", ORANGE, "How2Sign", "signer crop", "pixels", 1, "framing"), ("pD", AQUA, "How2Sign", "full frame", "pose", 2, "objective")]
    xs = [1.5, 19.5, 37.5, 55.5]
    ax.plot([xs[0] + 8, xs[-1] + 8], [39, 39], color="0.35", lw=0.9); ax.plot([36.5, 36.5], [39.9, 39], color="0.35", lw=0.9)
    for x, (arm, col, c, fr_, tg, diff, what) in zip(xs, cards):
        arrow(x + 8, 39, x + 8, 37.2)
        box(x, 24.6, 16, 12.6)
        ax.add_patch(Rectangle((x + 0.6, 35.9), 14.8, 0.7, fc=col, ec="none"))
        T(x + 8, 34.2, PLAIN[arm], weight="bold", fontsize=8.6)
        for i, (k, v) in enumerate((("corpus", c), ("framing", fr_), ("targets", tg))):
            y = 32.2 - 2.1 * i
            if diff == i:
                ax.add_patch(Rectangle((x + 0.6, y - 1.0), 14.8, 2.0, fc=col, alpha=0.22, ec="none"))
            ax.text(x + 1.0, y, k, fontsize=6.6, color=MUTED, va="center"); ax.text(x + 6.1, y, v, fontsize=7.2, color=INK, va="center",
                                                                                 weight="bold" if diff == i else "normal")
        T(x + 8, 25.7, "changes the " + what if diff is not None else what, fontsize=7, style="italic", color=MUTED)
    # framing panel
    T(18.5, 22.6, "What pixel targets cover: 7 $\\times$ 7 mask units per time step", fontsize=7.6, weight="bold")
    for (k, m, bb), x, col, lab, share in zip(framing_panels(), (1.5, 19.5), (BLUE, ORANGE), ("full frame", "cropped to signer"), overlap):
        a = fig.add_axes([x / 73, 3.6 / 47, 16 / 73, 16 / 47]); a.set_facecolor("0.94"); a.set_xticks([]); a.set_yticks([])
        for r in range(7):
            for c in range(7):
                if m[r, c]:
                    a.add_patch(Rectangle((c, r), 1, 1, fc=col, alpha=0.24, ec="none"))
        for g in range(1, 7):
            a.axhline(g, color="white", lw=0.9); a.axvline(g, color="white", lw=0.9)
        v = k[:, 2] >= 0.5
        for p, q in BONES:
            if v[p] and v[q]:
                a.plot(k[[p, q], 0], k[[p, q], 1], color=INK, lw=2.0 if max(p, q) < 6 else 0.8, solid_capstyle="round", zorder=3)
        a.plot(k[8:19][v[8:19], 0], k[8:19][v[8:19], 1], ls="none", marker="o", ms=2.0, color=INK, zorder=3)
        a.plot(k[0:6][v[0:6], 0], k[0:6][v[0:6], 1], ls="none", marker="o", ms=3.0, color=INK, zorder=3)
        a.add_patch(Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fc="none", ec=col, lw=1.6, zorder=4))
        a.set_xlim(0, 7); a.set_ylim(7, 0)
        for sp in a.spines.values():
            sp.set_color(col); sp.set_linewidth(1.2)
        T(x + 8, 20.6, lab, fontsize=7.2)
        T(x + 8, 2.3, f"{100 * share:.0f}% overlap the signer", fontsize=7.8, weight="bold")
        T(x + 8, 0.9, "(corpus mean)", fontsize=6.4, color=MUTED)
    # contrasts and evaluation
    box(37.5, 12.8, 34, 9.6); T(54.5, 21.0, "Further arms", weight="bold")
    for i, t in enumerate(("settings: Kin-Pix, Sign-Pix (mask ratio 0.9, 32 videos $\\times$ 1 window)",
                           "corpus under pose targets: Kin-Pose$'$, Sign-Pose$'$",
                           "    (13.48 h; Kinetics-400 clips with a visible hand, How2Sign subset)")):
        ax.text(38.5, 18.8 - 2.0 * i, t, fontsize=6.7, va="center", color=INK)
    box(37.5, 1.4, 34, 10.2); T(54.5, 10.2, "Frozen evaluation, one protocol", weight="bold")
    for i, t in enumerate(("readouts: pooled latent (default), 2 $\\times$ 2 grid, third stage",
                           "CorrNet head, 3 seeds per checkpoint", "CSL-Daily and PHOENIX-2014 (WER)", "linear gloss probe on CSL-Daily (mAP)")):
        ax.text(38.5, 8.2 - 1.9 * i, t, fontsize=6.9, va="center", color=INK)
    fig.savefig(os.path.join(FIG, "fig_design.pdf"), dpi=250); plt.close(fig)
    SOURCES.append(("fig_design", "results/journal/20261203_cr_crop_checks_final"))


# ------------------------------------------------------------------ Figure 2: anatomy of the advantage
def fig_anatomy(A):
    ref, T = references(), thresholds(A)
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 4.6), gridspec_kw={"height_ratios": [1.45, 1]}, sharey="row")
    rows = [("start", None, GRAY, "Start checkpoint"), ("pAm", "pA", GRAY, "Kin-Pix-M\n(Kinetics, pixels)"), ("pBm", "pB", BLUE, "Sign-Pix-M\n(sign video, pixels)"),
            ("pBc", None, ORANGE, "Sign-Pix-C\n(cropped, pixels)"), ("pD", None, AQUA, "Sign-Pose\n(sign video, pose)"), ("signrep", None, INK, "SignRep")]
    for c, ds in enumerate(("csl", "phoenix")):
        ax = axs[0, c]
        for y, (arm, orig, col, lab) in enumerate(rows):
            if arm in ("start", "signrep"):
                v = ref[ds][arm][0]
                ax.axvline(v, color="0.55", lw=0.8, ls=(0, (4, 3)), zorder=1)
                ax.plot(v, y, marker="|", ms=13, mew=2.4, color=INK, zorder=3)
                ax.annotate(f"{v:.1f}", (v, y), xytext=(6, 0), textcoords="offset points", fontsize=7.5, va="center")
                continue
            sm = [float(x) for x in seed_mean(A, arm, ds).values()]
            if orig:
                so = [float(x) for x in seed_mean(A, orig, ds).values()]
                ax.plot(so, [y + 0.27] * len(so), "o", ms=5, mfc="white", mec=col, mew=1.1, zorder=3)
            ax.plot([st.mean(sm)] * 2, [y - 0.32, y + 0.12], color=col, lw=2.4, zorder=2)
            ax.plot(sm, [y - 0.1] * len(sm), "o", ms=6, color=col, mec="white", mew=0.7, zorder=3)
            ax.annotate(f"{st.mean(sm):.1f}", (min(sm), y - 0.1), xytext=(-6, 0), textcoords="offset points", fontsize=7.5, va="center", ha="right")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[3] for r in rows], fontsize=7.5); ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_title(DS_NAME[ds], fontsize=9); ax.set_xlabel("frozen dev WER (%), pooled latent"); tidy(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(*((31, 56) if ds == "csl" else (29.5, 47)))
    d = lambda a, b, ds: arm_mean(A, a, ds) - arm_mean(A, b, ds)
    eff = [("Objective: pose instead of pixels", "pBm", "pD", AQUA, "objective"), ("Corpus: cropped sign video vs. Kinetics", "pAm", "pBc", ORANGE, "corpus"),
           ("Corpus: full-frame sign video vs. Kinetics", "pAm", "pBm", BLUE, "corpus"), ("Settings (sign video): matched instead of original", "pB", "pBm", "0.75", None),
           ("Framing: cropped instead of full frame", "pBm", "pBc", "0.75", None)]
    for c, ds in enumerate(("csl", "phoenix")):
        ax = axs[1, c]
        for y, (lab, hi, lo, col, kind) in enumerate(eff):
            v = d(hi, lo, ds)
            ax.barh(y, v, height=0.58, color=col, zorder=2)
            right = v
            if kind:
                t = float(T[kind][ds]); right = max(v, t)
                ax.plot([t, t], [y - 0.4, y + 0.4], color=INK, lw=1.6, zorder=4)
            ax.annotate(f"{v:.1f}", (right, y), xytext=(4, 0), textcoords="offset points", fontsize=7.5, va="center")
        ax.axvline(0, color="0.4", lw=0.8); ax.set_yticks(range(len(eff))); ax.set_yticklabels([e[0] for e in eff], fontsize=7.5)
        ax.set_ylim(len(eff) - 0.45, -0.55); ax.set_xlabel("WER reduction (points)"); tidy(ax, "x"); ax.tick_params(axis="y", length=0)
        ax.set_xlim(*((-0.6, 8.6) if ds == "csl" else (-0.32, 4.6)))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="none", color=MUTED, ms=6), Line2D([], [], marker="o", ls="none", mfc="white", mec=MUTED, ms=5),
         Line2D([], [], marker="|", ls="none", color=INK, ms=9, mew=1.8)]
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.2)
    fig.legend(h, ["one pretraining seed, matched settings", "one pretraining seed, original pixel settings", "registered threshold"], loc="lower center",
               ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(os.path.join(FIG, "fig_anatomy.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Figure 3: readouts
def fig_readouts(A):
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    pos = {"stage3": 0, "": 1, "grid2x2": 2}
    for arm, col, mk, lab in (("pBm", BLUE, "o", "Sign-Pix-M"), ("pAm", GRAY, "s", "Kin-Pix-M"), ("pD", AQUA, "D", "Sign-Pose")):
        pts = [(pos[r], [float(x) for x in seed_mean(A, arm, "phoenix", "dev", r).values()]) for r in pos if (arm, "phoenix", r) in A]
        dx = {"pBm": -0.03, "pAm": 0.03, "pD": 0}[arm]
        ax.plot([x + dx for x, _ in pts], [st.mean(v) for _, v in pts], color=col, lw=1.8, marker=mk, ms=6.5, mec="white", mew=0.7, label=lab, zorder=3)
        for x, v in pts:
            ax.plot([x + dx] * len(v), v, marker=mk, ls="none", ms=3.2, color=col, alpha=0.55, zorder=2)
    for r, x in pos.items():
        a, b = arm_mean(A, "pBm", "phoenix", "dev", r), arm_mean(A, "pD", "phoenix", "dev", r)
        ax.annotate("", (x + 0.13, b), (x + 0.13, a), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(x + 0.17, (a + b) / 2, f"{a - b:.1f}", fontsize=8, va="center", color=INK)
    ax.set_xticks(list(pos.values())); ax.set_xticklabels(["third stage", "pooled latent\n(default)", "2 $\\times$ 2 grid"]); ax.set_xlim(-0.3, 2.45)
    ax.set_ylabel("frozen dev WER (%), PHOENIX-2014"); ax.set_ylim(36, 46); tidy(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_readouts.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Figure 4: gloss probe against WER
def fig_probe_wer(A, Q):
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    ref = references()["csl"]
    lat = json.load(open(os.path.join(RES, "20261104_probe_paper_signrep_latent", "metrics.json")))["map"]
    style = {"pAm": (GRAY, "s", True), "pBm": (BLUE, "o", True), "pBc": (ORANGE, "^", True), "pD": (AQUA, "D", True), "pA": (GRAY, "s", False),
             "pB": (BLUE, "o", False), "pAprime": (GRAY, "P", False), "pBprime": (BLUE, "P", False), "pC": (GRAY, "X", False), "pDprime": (AQUA, "X", False)}
    group = {"pA": "original settings", "pB": "original settings"}
    for arm, (col, mk, fill) in style.items():
        ps = sorted(p for a, p in Q if a == arm)
        y = [float(seed_mean(A, arm, "csl")[p]) for p in ps]
        lab = PLAIN[arm] + {"pA": " (original settings)", "pB": " (original settings)", "pAprime": " (13.48 h)", "pBprime": " (13.48 h)",
                            "pC": " (13.48 h)", "pDprime": " (13.48 h)"}.get(arm, "")
        ax.plot([Q[(arm, p)]["map"] for p in ps], y, ls="none", marker=mk, ms=7 if fill else 6, color=col, mfc=col if fill else "white",
                mec="white" if fill else col, mew=0.7 if fill else 1.2, label=lab, zorder=3 if fill else 2)
    ax.plot(PUBLISHED["probe_paper"]["start"], ref["start"][0], marker="*", ms=10, color=INK, ls="none", zorder=4)
    ax.annotate("start checkpoint", (PUBLISHED["probe_paper"]["start"], ref["start"][0]), xytext=(0.121, 47.3), textcoords="data", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=5))
    ax.plot(lat, ref["signrep"][0], marker="*", ms=10, color=INK, ls="none", zorder=4)
    ax.annotate("SignRep", (lat, ref["signrep"][0]), xytext=(-7, 0), textcoords="offset points", fontsize=7.5, ha="right", va="center")
    ax.set_xlabel("linear gloss probe (macro-mAP)"); ax.set_ylabel("frozen dev WER (%), CSL-Daily"); ax.set_xlim(0.115, 0.325); ax.set_xticks([0.15, 0.20, 0.25, 0.30]); tidy(ax, "both")
    ax.legend(frameon=False, fontsize=7, loc="upper right"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_probe_wer.pdf")); plt.close(fig)


# ------------------------------------------------------------------ Derived numbers typed in the text
def derived(A, Q, reg, csl, blk, tot, overlap, cost_):
    """Every derived number of the text with its formula -> LOGGED_VALUES.md (second table)."""
    D, ref, T = [], references(), thresholds(A)
    add = lambda q, v, how: D.append((q, v, how))
    two = lambda fn, d=2: " / ".join(f"{fn(ds):.{d}f}" for ds in ("csl", "phoenix"))
    m = lambda arm, ds, split="dev", r="": arm_mean(A, arm, ds, split, r)
    for arm in ("pAm", "pBm", "pBc", "pD", "pA", "pB", "pAprime", "pBprime", "pC", "pDprime"):
        for sp in ("dev", "test"):
            add(f"{PLAIN[arm]} {sp} WER", two(lambda ds: m(arm, ds, sp)), "mean over pretraining seeds of the mean over head seeds 0-2")
    for name, hi, lo in (("objective, matched settings", "pBm", "pD"), ("corpus, full frame, matched settings", "pAm", "pBm"), ("corpus, cropped sign video", "pAm", "pBc"),
                         ("crop alone", "pBm", "pBc"), ("settings effect on sign video", "pB", "pBm"), ("settings effect on Kinetics", "pA", "pAm"),
                         ("objective, original settings", "pB", "pD"), ("corpus, original settings", "pA", "pB"), ("corpus under pose targets, 13.48 h", "pC", "pDprime"),
                         ("corpus size, pose targets (13.48 h -> 53.7 h)", "pDprime", "pD"), ("corpus size, pixel targets, original settings", "pBprime", "pB")):
        for sp in ("dev", "test"):
            add(f"{name}, {sp}", two(lambda ds: m(hi, ds, sp) - m(lo, ds, sp)), f"{PLAIN[hi]} - {PLAIN[lo]}")
    add("threshold, objective", two(lambda ds: float(T["objective"][ds])), "registered constants")
    add("threshold, corpus", two(lambda ds: float(T["corpus"][ds])), "0.25 x matched objective effect (dev)")
    gap = lambda ds: ref[ds]["start"][0] - ref[ds]["signrep"][0]
    add("start checkpoint / SignRep at the pooled latent, dev", ", ".join(f"{DS_NAME[ds]} {ref[ds]['start'][0]:.2f} / {ref[ds]['signrep'][0]:.2f}" for ds in b2.DS), "camera-ready; PHOENIX-2014 SignRep: E10 runs")
    add("SignRep's frozen advantage at the pooled latent", two(gap), "start - SignRep, pooled latent")
    add("SignRep's frozen advantage at the released projection", f"{50.40 - 34.77:.2f} / {41.90 - 32.10:.2f}", "camera-ready: 50.40 - 34.77, 41.90 - 32.10")
    add("recovery, whole pose arm (%)", two(lambda ds: 100 * (ref[ds]["start"][0] - m("pD", ds)) / gap(ds), 1), "(start - Sign-Pose) / (start - SignRep pooled)")
    share = lambda v, ds: 100 * (ref[ds]["start"][0] - v) / gap(ds)
    add("recovery per Sign-Pose pretraining seed 0, 1, 2 (%)", " / ".join(", ".join(f"{share(float(x), ds):.0f}" for _, x in sorted(seed_mean(A, "pD", ds).items())) for ds in b2.DS), "same formula, seed means")
    add("recovery, Sign-Pose' at 13.48 h (%)", two(lambda ds: share(m("pDprime", ds), ds), 1), "same formula")
    add("objective as share of the distance from the matched pixel arm to SignRep (%)", two(lambda ds: 100 * (m("pBm", ds) - m("pD", ds)) / (m("pBm", ds) - ref[ds]["signrep"][0]), 1), "(Sign-Pix-M - Sign-Pose) / (Sign-Pix-M - SignRep pooled)")
    for arm in ("pAm", "pBm", "pBc", "pA", "pB", "pAprime", "pBprime", "pC", "pDprime"):
        add(f"{PLAIN[arm]} against the start checkpoint, dev", " / ".join(f"{m(arm, ds) - ref[ds]['start'][0]:+.2f}" for ds in b2.DS), f"{PLAIN[arm]} - start")
    lat_ = json.load(open(os.path.join(RES, "20261104_probe_paper_signrep_latent", "metrics.json")))["map"]
    pose_ = st.mean(Q[("pD", p)]["map"] for p in (0, 2))
    add("probe: share of the start-to-SignRep distance reached by Sign-Pose (%)", f"{100 * (pose_ - PUBLISHED['probe_paper']['start']) / (lat_ - PUBLISHED['probe_paper']['start']):.0f}", "mean of the two probed seeds, SignRep at the pooled latent")
    for nm, a_, b_ in (("pose against pixel on How2Sign, 13.48 h (settings differ)", "pBprime", "pDprime"), ("pose against pixel on hand-visible Kinetics, 13.48 h (settings differ)", "pAprime", "pC"),
                       ("corpus under pixel targets, 13.48 h", "pAprime", "pBprime")):
        add(nm + ", dev", two(lambda ds: m(a_, ds) - m(b_, ds)), f"{PLAIN[a_]} - {PLAIN[b_]}")
    add("objective alone as share of the same distance (%)", two(lambda ds: 100 * (m("pBm", ds) - m("pD", ds)) / gap(ds), 1), "(Sign-Pix-M - Sign-Pose) / (start - SignRep pooled)")
    add("distance left between Sign-Pose and SignRep", two(lambda ds: m("pD", ds) - ref[ds]["signrep"][0]), "Sign-Pose - SignRep pooled")
    add("settings share of the original objective gap (%)", two(lambda ds: 100 * (m("pB", ds) - m("pBm", ds)) / (m("pB", ds) - m("pD", ds)), 1), "(Sign-Pix - Sign-Pix-M) / (Sign-Pix - Sign-Pose)")
    P1 = {ds: st.mean(metrics(f"20261112_partC_pDprime_1M_frozen_{ds}_s{h}")["best_dev_wer"] for h in (0, 1, 2)) for ds in b2.DS}
    add("corpus size at approximately matched passes, pose targets", two(lambda ds: P1[ds] - m("pD", ds)), "Sign-Pose' at 1M clips - Sign-Pose at 3M clips (20.6 vs 15.5 windows per second of video, ratio 1.33)")
    for r, lab in (("grid2x2", "2x2 grid"), ("stage3", "third stage")):
        for sp in ("dev", "test"):
            add(f"objective at the {lab} (PHOENIX-2014 {sp})", f"{m('pBm', 'phoenix', sp, r) - m('pD', 'phoenix', sp, r):.2f}", "Sign-Pix-M - Sign-Pose")
        for arm in ("pAm", "pBm", "pD"):
            if (arm, "phoenix", r) in A:
                add(f"{PLAIN[arm]} at the {lab}: WER, change from the pooled latent", f"{m(arm, 'phoenix', 'dev', r):.2f}, {m(arm, 'phoenix', 'dev', r) - m(arm, 'phoenix'):+.2f}", "PHOENIX-2014 dev")
    add("corpus at the 2x2 grid (PHOENIX-2014 dev)", f"{m('pAm', 'phoenix', 'dev', 'grid2x2') - m('pBm', 'phoenix', 'dev', 'grid2x2'):.2f}", "Kin-Pix-M - Sign-Pix-M")
    for arm in ("pAm", "pBm", "pBc", "pD", "pA", "pB", "pAprime", "pBprime", "pC", "pDprime"):
        v = [Q[k]["map"] for k in sorted(Q) if k[0] == arm]
        add(f"gloss probe {PLAIN[arm]}", f"{st.mean(v):.3f} ({', '.join(f'{x:.4f}' for x in v)})", "train-split probe, mean over the probed pretraining seeds")
    add("mask units overlapping the signer's keypoint box (%)", f"{100 * overlap[0]:.1f} full frame, {100 * overlap[1]:.1f} cropped", "20261203_cr_crop_checks_final, check 4 means")
    for fr in (10, 15, 20):
        x = blk[fr]
        a, b = (st.mean(r["dev"] for r in LAB[k][fr]) for k in ("sr_test", "r18"))
        add(f"CSL-Daily {fr}% labels, registered test: frozen SignRep / rescaled ResNet18", f"{a:.2f} / {b:.2f}, difference {x['d']:+.2f} dev, {x['dt']:+.2f} test, {x['outcome']}", "five seeds each")
        base = {10: csl["pub10_mean"], 15: csl["tab"]["resnet18"][15][0], 20: csl["tab"]["resnet18"][20][0]}[fr]
        add(f"CSL-Daily {fr}% labels, gain of ResNet18 from rescaling", f"{base - b:.2f}", "conference recipe - rescaled (10%: mean of the published per-seed values, 58.03)")
    add("encoder gap at 10% CSL-Daily labels", f"{78.7 - csl['tab']['signrep'][10][0]:.2f}", "published Kinetics-MAE 78.7 - frozen SignRep, five new runs")
    add("new runs whose best epoch is the last one", f"{tot[0]} of {tot[1]}", "tables/tab_last_epoch.tex")
    ang = json.load(open(os.path.join(RES, "20261224_b2_pose_seed2_loss_check", "record.json")))["result"]
    add("Sign-Pose loss over the first 50k clips, seeds 0 / 1 / 2", " / ".join(f"{ang[f'seed {k}']['mean total loss']:.2f}" for k in (0, 1, 2)), "20261224_b2_pose_seed2_loss_check")
    with open(os.path.join(REPO, "paper", "journal", "LOGGED_VALUES.md"), "a") as fh:
        fh.write("\n## Derived numbers (CSL-Daily / PHOENIX-2014 unless named; WER points unless named)\n\n| quantity | value | formula |\n|---|---|---|\n")
        for q, v, how in D:
            fh.write(f"| {q} | {v} | {how} |\n")
    return D


LAB = {}


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    phT = table_ladder()
    A = collect_arms()
    table_partc(A)
    pcvals = table_pc(A)
    text_runs()
    Q = probes()
    table_probe(Q)
    LAB.update(label_runs())
    blk = label_tests(LAB)
    csl = csl_labels(LAB)
    phx = phoenix_labels()
    reg = table_registered(A, blk)
    table_readouts(A)
    overlap = table_crop_rules()
    tot = table_last_epoch(A, {"r18": LAB["r18"], "sr": LAB["sr_new"]})
    if os.path.exists(os.path.join(H2S_ROOT, "how2sign_kp61", EXAMPLE[0][:-4] + ".npy")):
        fig_design(overlap)
    else:
        print("fig_design.pdf skipped: it needs the How2Sign keypoints (scripts/build_how2sign_kp61.py)")
    fig_anatomy(A)
    fig_readouts(A)
    fig_probe_wer(A, Q)
    fig_probe()
    fig_pc_diagnostic(pcvals)
    fig_pretrain_loss()
    table_context()
    heads, prm, HR = table_heads()
    table_phenomenon(phT, heads)
    table_supporting(A, csl, phx, HR)
    full, extract = cost()
    lora_runs()
    e8_runs()
    n_settings, n_runs = table_perseed()
    D = derived(A, Q, reg, csl, blk, tot, overlap, (full, extract))
    with open(os.path.join(TAB, "sources.md"), "w") as fh:
        fh.write("# Sources of the generated tables and figures (scripts/paper_assets.py)\n\n")
        for t, rel in dict.fromkeys(SOURCES):
            fh.write(f"- {t}: {rel}\n")
    for q, v, how in D:
        print(f"{q}: {v}")
    print(f"extraction {extract:.2f} GPU-h; per-seed table: {n_settings} settings, {n_runs} runs")
    print("wrote", os.path.relpath(TAB, REPO), os.path.relpath(FIG, REPO), f"({len(dict.fromkeys(SOURCES))} source entries)")


if __name__ == "__main__":
    main()
