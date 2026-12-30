#!/usr/bin/env python3
"""Linear gloss-presence probe (paper Fig. 3a protocol) on cached frozen CSL-Daily features.

Math identical to the (L) linear-ridge readout of scripts/mech_probe_nonlinear.py, which produced the
published Fig. 3a values (0.2421 SignRep, 0.1666 Kinetics; results/mech_probe_nonlinear_out.md on
LAB2/UNI). NOT scripts/mech_analysis.py, which uses 5000 train clips and no truncation and gives
0.1794 / 0.1152. Protocol: keep each clip's first 250 feature rows, mean-pool the
(N, 768) features, standardize with the training rows' mean/std (+1e-6), ridge readout
W = (X'X + 100 I)^-1 X'Y on multi-hot gloss presence (2001 classes), threshold-free AP per gloss
(ranking of dev clips), macro-mAP over glosses with >= 1 positive dev clip.
Calibration (as in the paper): shuffled-label control (training labels permuted, seed 0) and the
prevalence floor (mean positive rate over the evaluated glosses).

Modes
  paper   train rows = 12000 random train clips (random.seed(0) then one random.sample over the sorted
          train files: the same subset for every encoder), evaluated on all dev clips. Needs --train.
  dev-cv  dev clips only: 5-fold cross-validation (folds from np.random.default_rng(0)), each
          fold scored by a readout fit on the other 4 folds; macro-mAP over the pooled held-out
          scores. Used by loop/run_probe.sh (dev features only). Absolute values differ from the
          paper mode; compare checkpoints within one mode, against dev-cv anchors.
Output: one JSON line (mAP, shuffled mAP, prevalence floor, #glosses, #clips, mode).
Variance estimates (the headline "map" is unchanged):
  map_gloss_ci95 / map_gloss_se  95% CI and standard error of the macro mean over glosses (1000 bootstrap
                                 resamples of the per-gloss APs, seed 0); both modes
  map_cv_repeats / _mean / _std  dev-cv only: the pooled mAP for 10 different fold splits (seeds 0-9;
                                 seed 0 = the headline), i.e. the noise of the probe procedure itself
  Per-fold mAPs are NOT reported: AP depends on the number of ranked clips (215 per fold vs 1077), so
  per-fold values are on a different scale (~2.5x). Clips are NOT bootstrapped: duplicated positives
  inflate AP for the many glosses with 1-2 positives.
--scores-out saves the (dev clips x 2001) score matrix + labels, for a paired per-gloss comparison of
two checkpoints on the same clips (scripts/probe_compare.py).
"""
import argparse, glob, json, os, random, sys
# CPU budget (shared host, >= 16 cores stay free): cap BLAS threads before numpy loads, unless the caller set them
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np

NCLS, LAM, TRAIN_SUB, FOLDS, TCAP = 2001, 100.0, 12000, 5, 250
BOOT_REPS, CV_REPEATS = 1000, 10


def load_pooled(d, files=None):
    fs = files if files is not None else sorted(glob.glob(f"{d}/*_features.npy"))
    X, L = [], []
    for f in fs:
        o = np.load(f, allow_pickle=True).item()
        ft = o["features"]; ft = ft.numpy() if hasattr(ft, "numpy") else np.asarray(ft)
        X.append(ft.astype(np.float32)[:TCAP].mean(0)); L.append(o.get("label", []))
    return np.asarray(X, np.float64), L


def multihot(labels):
    Y = np.zeros((len(labels), NCLS), np.float64)
    for i, lab in enumerate(labels):
        for g in lab:
            if 0 <= int(g) < NCLS:
                Y[i, int(g)] = 1.0
    return Y


def ap(scores, y):
    o = np.argsort(-scores); y = y[o]; n = y.sum()
    if n == 0:
        return None
    cum = np.cumsum(y); prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / n)


def fit_predict(Xtr, Ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = np.linalg.solve(Xtr.T @ Xtr + LAM * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    return Xte @ W


def macro_map(S, Y):
    aps = [ap(S[:, g], Y[:, g]) for g in range(NCLS)]
    aps = [a for a in aps if a is not None]
    return float(np.mean(aps)), len(aps)


def prevalence(Y):
    pos = Y.sum(0)
    return float((pos[pos > 0] / Y.shape[0]).mean())


def ap_matrix(S, Y):
    """Vectorized AP of every gloss (column) with >= 1 positive; same definition as ap()."""
    keep = Y.sum(0) > 0
    S, Y = S[:, keep], Y[:, keep]
    Yo = np.take_along_axis(Y, np.argsort(-S, axis=0, kind="stable"), axis=0)
    prec = np.cumsum(Yo, 0) / np.arange(1, len(Yo) + 1)[:, None]
    return (prec * Yo).sum(0) / Yo.sum(0)


def gloss_bootstrap(aps, reps=BOOT_REPS, seed=0):
    """95% percentile CI and standard error of a macro mean of per-gloss values (APs, or per-gloss AP
    differences of two checkpoints), resampling GLOSSES with replacement. (Resampling clips is biased upward
    for AP: most glosses have 1-2 positive dev clips, and duplicated positives with tied scores inflate AP.)"""
    rng = np.random.default_rng(seed)
    vals = aps[rng.integers(0, len(aps), (reps, len(aps)))].mean(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), float(vals.std(ddof=1))


def cv_scores(X, Y, seed):
    """dev-cv held-out scores with the fold split drawn from np.random.default_rng(seed)."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(X)), FOLDS)
    S = np.zeros_like(Y)
    for k in range(FOLDS):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(FOLDS) if j != k])
        S[te] = fit_predict(X[tr], Y[tr], X[te])
    return S


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--mode", choices=["paper", "dev-cv"], required=True)
    ap_.add_argument("--dev", required=True, help="folder with dev *_features.npy")
    ap_.add_argument("--train", help="folder with train *_features.npy (paper mode)")
    ap_.add_argument("--out-dir", help="NEW folder (refused if it exists) for metrics.json (Part C P1g)")
    ap_.add_argument("--scores-out", help="NEW .npz file: per-clip dev scores + labels (for paired comparisons)")
    a = ap_.parse_args()
    if a.out_dir and os.path.exists(a.out_dir):
        sys.exit(f"ERROR: {a.out_dir} exists; results are never overwritten")
    if a.scores_out and os.path.exists(a.scores_out):
        sys.exit(f"ERROR: {a.scores_out} exists; results are never overwritten")
    Xde, Lde = load_pooled(a.dev)
    Yde = multihot(Lde)
    if len(Xde) < FOLDS * 2:
        sys.exit(f"ERROR: only {len(Xde)} dev clips in {a.dev}")
    shuf = np.random.default_rng(0)
    if a.mode == "paper":
        if not a.train:
            sys.exit("ERROR: --train is required in paper mode")
        fs = sorted(glob.glob(f"{a.train}/*_features.npy"))
        r = random.Random(0)
        pick = sorted(r.sample(range(len(fs)), TRAIN_SUB)) if len(fs) > TRAIN_SUB else list(range(len(fs)))
        Xtr, Ltr = load_pooled(None, [fs[i] for i in pick])
        Ytr = multihot(Ltr)
        S = fit_predict(Xtr, Ytr, Xde)
        S_sh = fit_predict(Xtr, Ytr[shuf.permutation(len(Ytr))], Xde)
        n_train = len(Xtr)
    else:
        folds = np.array_split(np.random.default_rng(0).permutation(len(Xde)), FOLDS)
        S, S_sh = np.zeros_like(Yde), np.zeros_like(Yde)
        Ysh = Yde[shuf.permutation(len(Yde))]
        for k in range(FOLDS):
            te = folds[k]; tr = np.concatenate([folds[j] for j in range(FOLDS) if j != k])
            S[te] = fit_predict(Xde[tr], Yde[tr], Xde[te])
            S_sh[te] = fit_predict(Xde[tr], Ysh[tr], Xde[te])
        n_train = None
        # repeated CV: the whole 5-fold procedure with CV_REPEATS fold splits (seed 0 = the headline split)
        cv_maps = [float(ap_matrix(S, Yde).mean())] + [float(ap_matrix(cv_scores(Xde, Yde, s), Yde).mean())
                                                       for s in range(1, CV_REPEATS)]
    m, ng = macro_map(S, Yde)
    msh, _ = macro_map(S_sh, Yde)
    lo, hi, se = gloss_bootstrap(ap_matrix(S, Yde))
    res = {"mode": a.mode, "map": m, "map_shuffled": msh, "prevalence_floor": prevalence(Yde),
           "glosses_evaluated": ng, "dev_clips": len(Xde), "train_clips": n_train,
           "ridge_lambda": LAM, "rows_per_clip_cap": TCAP, "folds": FOLDS if a.mode == "dev-cv" else None,
           # variance estimates (added 2026-10-21; P1c had none): (1) sampling error of the macro mean over
           # glosses (gloss bootstrap), (2) dev-cv only: spread of the pooled mAP over CV_REPEATS fold splits
           "map_gloss_ci95": [lo, hi], "map_gloss_se": se, "bootstrap_reps": BOOT_REPS,
           "map_cv_repeats": cv_maps if a.mode == "dev-cv" else None,
           "map_cv_mean": float(np.mean(cv_maps)) if a.mode == "dev-cv" else None,
           "map_cv_std": float(np.std(cv_maps, ddof=1)) if a.mode == "dev-cv" else None}
    if a.out_dir:
        os.makedirs(a.out_dir)                                       # FileExistsError if it exists: never overwrite
    if a.scores_out:                                                 # may lie inside --out-dir
        names = [os.path.basename(f) for f in sorted(glob.glob(f"{a.dev}/*_features.npy"))]
        with open(a.scores_out, "xb") as fh:                         # never overwrite
            np.savez_compressed(fh, scores=S.astype(np.float32), labels=Yde.astype(bool), files=np.array(names),
                                mode=a.mode)
        res["scores_file"] = a.scores_out
    if a.out_dir:
        meta = {"kind": f"gloss_probe_{a.mode.replace('-', '_')}", "dev_features": a.dev, "train_features": a.train,
                **res,
                "published_fig3a_paper_protocol": {"SignRep": 0.2421, "Kinetics-MAE (= Part C start checkpoint)": 0.1666,
                                                   "source": "camera-ready Fig. 3a / mech_probe_nonlinear.py (L) linear ridge"}}
        json.dump(meta, open(os.path.join(a.out_dir, "metrics.json"), "x"), indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
