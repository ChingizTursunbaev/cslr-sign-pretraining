#!/usr/bin/env python3
"""Hand-visible Kinetics: the corpus of P-A' and P-C (option A, human decision 2026-11-12; docs/PC_spec.md,
prereg/pc_decision_rule.md). Selection takes EVERY passing clip of the widened pool; its total duration is H, the
duration the How2Sign subset of P-B'/P-D' is matched to (scripts/make_how2sign_subset.py).

Pool: pc_screen_kinetics.WIDENED_CLASSES (89 + 86 classes, "sign language interpreting" never included) on K400 train,
val and test. Screening files: data/subsets/kinetics_pC_screening_seed0.csv (the 89 classes on train, 2026-11-11/12)
and data/subsets/kinetics_handvisible_screening_seed0.csv (everything else of the pool). The script first checks that
the two files together hold every clip of the pool exactly once.
Rule (fixed before any P-C run): readable, at least one 64/30 s window long, and on the 16 screened frames both
shoulders valid AND at least one hand with >= 11 of 21 keypoints valid (conf >= 0.5) in more than 50% of the frames.

Output (refuses to overwrite; default is a dry run that prints H): data/subsets/kinetics_handvisible_seed0.tsv in the
P-A list format (path label youtube_id time_start time_end frames fps duration_s), name-sorted, with '#' provenance
lines, plus <list>.summary.json (exact H, counts per split and class, visibility of the selected clips).
"""
import argparse, collections, csv, json, os, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_kinetics_subset as mk  # noqa: E402
import pc_screen_kinetics as ps  # noqa: E402

OUT = "data/subsets/kinetics_handvisible_seed0.tsv"
SCREENING = ["data/subsets/kinetics_pC_screening_seed0.csv", "data/subsets/kinetics_handvisible_screening_seed0.csv",
             "data/subsets/kinetics_handvisible_screening_seed0_part2.csv"]   # widened pool in 2 parallel slices
WINDOW_S = 64 / 30
RULE = 0.5


def passes(s):
    return int(s["frames"]) > 0 and float(s["duration_s"]) >= WINDOW_S and float(s["frac_rule"]) > RULE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out)
    if a.apply and os.path.exists(out):
        sys.exit(f"ERROR: {a.out} exists; subsets are never regenerated")
    scr = {}
    for f in SCREENING:
        for r in csv.DictReader(l for l in open(os.path.join(REPO, f)) if not l.startswith("#")):
            if r["path"] in scr:
                sys.exit(f"ERROR: {r['path']} screened twice")
            scr[r["path"]] = r
    pool = {ps.clip_path(n, r) for split in ps.SPLITS for n, r in mk.k400_eligible(ps.WIDENED_CLASSES, split)[0]}
    missing, extra = pool - set(scr), set(scr) - pool
    if missing or extra:
        sys.exit(f"ERROR: screening does not cover the pool exactly: {len(missing)} unscreened, {len(extra)} outside the pool")
    sel = sorted((s for s in scr.values() if passes(s)), key=lambda s: os.path.basename(s["path"]))
    assert len({os.path.basename(s["path"]) for s in sel}) == len(sel)          # cache files are keyed by clip name
    assert mk.EXCLUDE not in {s["label"] for s in sel}
    sec = sum(float(s["duration_s"]) for s in sel)
    split_of = lambda s: s["path"].split("/")[-2]
    readable = [s for s in scr.values() if int(s["frames"]) > 0]
    summ = {"clips": len(sel), "H_seconds": round(sec, 3), "H_hours": round(sec / 3600, 4),
            "frames": int(sum(int(s["frames"]) for s in sel)),
            "pool_clips": len(pool), "readable": len(readable), "pass_rate_readable": round(len(sel) / len(readable), 5),
            "per_split": dict(collections.Counter(split_of(s) for s in sel)),
            "per_class": dict(collections.Counter(s["label"] for s in sel).most_common()),
            "selected_screened_frames": {k: float(np.average([float(s[k]) for s in sel], weights=[int(s["screened"]) for s in sel]))
                                         for k in ("frac_shoulders", "frac_rhand", "frac_lhand", "frac_anyhand", "frac_rule")},
            "height_counts": dict(sorted(collections.Counter(int(s["height"]) for s in sel).items())),
            "repetition_vs_53.707h": round(193346.26 / sec, 3)}
    print(json.dumps({k: v for k, v in summ.items() if k != "per_class"}, indent=1))
    if not a.apply:
        print("(dry run - re-run with --apply to write the list)")
        return
    with open(out, "x", newline="") as f:
        f.write(f"# Hand-visible Kinetics (P-A' and P-C), written by scripts/pc_select_subset.py\n"
                f"# pool: K400 train/val/test, {len(ps.WIDENED_CLASSES)} classes (pc_screen_kinetics.WIDENED_CLASSES); "
                f"'{mk.EXCLUDE}' excluded; screening: {', '.join(SCREENING)}\n"
                f"# rule: readable, >= one {WINDOW_S:.4f} s window, frac_rule > {RULE} (both shoulders and >= 11/21 "
                f"keypoints of one hand at conf >= 0.5, 16 frames); ALL passing clips taken\n"
                f"# result: {len(sel)} clips, H = {sec:.3f} s = {sec / 3600:.4f} h; {summ['frames']} frames\n")
        w = csv.writer(f, delimiter="\t")
        w.writerow(["path", "label", "youtube_id", "time_start", "time_end", "frames", "fps", "duration_s"])
        for s in sel:
            w.writerow([s["path"], s["label"], s["youtube_id"], s["time_start"], s["time_end"], s["frames"], s["fps"], s["duration_s"]])
    json.dump(summ, open(out + ".summary.json", "x"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
