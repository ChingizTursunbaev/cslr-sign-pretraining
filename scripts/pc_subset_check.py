#!/usr/bin/env python3
"""500k checks of the size-matched 2x2 (prereg/pc_decision_rule.md sections 7 and 8), from the dev-cv probe records.

  early check  (section 7): P-C seed 0 above P-A' seed 0 at 500k: lower bound of the 95% gloss-bootstrap interval of the
                            paired difference P-C - P-A' > 0 (results/journal/<date>_pc_early_check.json, probe_compare.py)
  subset check (section 8): P-A' 500k mAP inside P-A's 500k 95% gloss-bootstrap interval, and P-B' 500k inside P-B's
                            (P-B 500k: results/journal/20261021_probe_pB_500k; P-A 500k: <date>_probe_pA_500k, the existing
                            P-A seed-0 checkpoint). A miss smaller than |mAP(P-A seed 0, 1M) - mAP(P-A seed 1, 1M)|
                            (20261021_probe_pA_1M; <date>_probe_pA_ps1_1M) reads "within pretraining-seed noise".
                            Readings as worded in the prereg. Prints one JSON object.
"""
import argparse, json, os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results/journal")


def probe(name, res=RES):
    m = json.load(open(os.path.join(res, name, "metrics.json")))
    return m["map"], m.get("map_gloss_ci95")      # the 2026-10-21 1M records predate the interval


def checks(date, res=RES):
    out = {}
    noise = abs(probe("20261021_probe_pA_1M", res)[0] - probe(f"{date}_probe_pA_ps1_1M", res)[0])
    out["pretraining_seed_noise_pA_1M"] = noise
    for prime, ref in (("pAprime", f"{date}_probe_pA_500k"), ("pBprime", "20261021_probe_pB_500k")):
        mp, _ = probe(f"{date}_probe_{prime}_500k", res)
        mr, (lo, hi) = probe(ref, res)
        inside = lo <= mp <= hi
        miss = 0.0 if inside else (lo - mp if mp < lo else mp - hi)
        reading = ("the subset is inert under pixel reconstruction" if inside else
                   "within pretraining-seed noise" if miss < noise else
                   "the subset itself changes the features under the pixel objective")
        out[f"subset_check_{prime}"] = {"map": mp, "reference": ref, "reference_map": mr, "reference_ci95": [lo, hi],
                                        "inside": inside, "miss": miss, "reading": reading}
    ec = os.path.join(res, f"{date}_pc_early_check.json")
    if os.path.exists(ec):
        e = json.loads(open(ec).read().strip().splitlines()[-1])
        out["early_check"] = {"diff_pC_minus_pAprime": e["diff_b_minus_a"], "ci95": e["diff_ci95"],
                              "passed": e["diff_ci95"][0] > 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    print(json.dumps(checks(a.date), indent=1))


if __name__ == "__main__":
    main()
