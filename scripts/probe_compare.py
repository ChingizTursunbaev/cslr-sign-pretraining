#!/usr/bin/env python3
"""Paired comparison of two gloss probes on the same dev clips (score files from gloss_probe.py --scores-out).

Per gloss (>= 1 positive dev clip): AP under A and under B, same clips, same labels, same probe mode (for
dev-cv: the same seed-0 fold split). Reports macro-mAP of each, the mean per-gloss difference B - A with a
95% gloss-bootstrap CI (1000 resamples, seed 0; gloss_probe.gloss_bootstrap) and the share of glosses where B
beats / ties / loses to A. A difference whose CI excludes 0 is not explained by which glosses happen to be in
CSL-Daily dev; it does not cover the probe's split noise (see map_cv_std in each probe's output).
Usage: probe_compare.py A.npz B.npz   -> one JSON line
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gloss_probe import ap_matrix, gloss_bootstrap  # noqa: E402


def compare(a, b):
    if not (np.array_equal(a["files"], b["files"]) and np.array_equal(a["labels"], b["labels"])):
        raise ValueError("score files are not on the same clips/labels")
    if str(a["mode"]) != str(b["mode"]):
        raise ValueError(f"probe modes differ: {a['mode']} vs {b['mode']}")
    Y = a["labels"].astype(np.float64)
    ap_a, ap_b = ap_matrix(a["scores"].astype(np.float64), Y), ap_matrix(b["scores"].astype(np.float64), Y)
    d = ap_b - ap_a
    lo, hi, se = gloss_bootstrap(d)
    return {"mode": str(a["mode"]), "glosses": int(len(d)), "map_a": float(ap_a.mean()), "map_b": float(ap_b.mean()),
            "diff_b_minus_a": float(d.mean()), "diff_ci95": [lo, hi], "diff_se": se,
            "share_b_better": float((d > 0).mean()), "share_tie": float((d == 0).mean()),
            "share_b_worse": float((d < 0).mean())}


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: probe_compare.py A.npz B.npz")
    print(json.dumps(compare(np.load(sys.argv[1]), np.load(sys.argv[2]))))


if __name__ == "__main__":
    main()
