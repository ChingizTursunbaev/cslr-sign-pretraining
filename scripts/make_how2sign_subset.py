#!/usr/bin/env python3
"""The How2Sign subset of P-B' and P-D' (option A, human decision 2026-11-12; docs/PC_spec.md): a seeded random subset
of the usable How2Sign train list (data/subsets/how2sign_pB_train_usable.tsv, the P-B/P-D corpus) whose duration is
matched to H, the duration of hand-visible Kinetics (data/subsets/kinetics_handvisible_seed0.tsv.summary.json).
ONE list, shared by P-B' (pixel) and P-D' (pose); keypoints and resized clips are the existing How2Sign caches.

Method (the P-A walk, make_kinetics_subset.take_until, on How2Sign rows): visit the usable list in
np.random.default_rng(--seed).permutation order and take clips until the summed duration_s reaches H. Every usable
clip is at least one window long already, so nothing is skipped.
Output (refuses to overwrite; default is a dry run): data/subsets/how2sign_matched-handvisible-duration_seed0.tsv in the
usable-list format (name frames fps duration_s), in walk order, with '#' provenance lines.
"""
import argparse, csv, json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_kinetics_subset as mk  # noqa: E402

SRC = "data/subsets/how2sign_pB_train_usable.tsv"
HV_SUMMARY = "data/subsets/kinetics_handvisible_seed0.tsv.summary.json"
OUT = "data/subsets/how2sign_matched-handvisible-duration_seed0.tsv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-seconds", type=float, default=None, help="tests only; default: H from the hand-visible summary")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out)
    if a.apply and os.path.exists(out):
        sys.exit(f"ERROR: {a.out} exists; subsets are never regenerated")
    target = a.target_seconds if a.target_seconds is not None else json.load(open(os.path.join(REPO, HV_SUMMARY)))["H_seconds"]
    rows = [r for r in csv.DictReader((l for l in open(os.path.join(REPO, SRC)) if not l.startswith("#")), delimiter="\t")]
    items = [(r["name"], dict(r, label="how2sign", youtube_id="", time_start="", time_end="")) for r in rows]
    chosen, unreadable, short, _, total = mk.take_until(
        items, a.seed, target, lambda b: [(n, int(r["frames"]), float(r["fps"])) for n, r in b], 0.0)
    assert not unreadable and not short and total >= target
    print(json.dumps({"clips": len(chosen), "seconds": round(total, 3), "hours": round(total / 3600, 4),
                      "target_seconds": round(target, 3), "overshoot_s": round(total - target, 3),
                      "of_usable_clips": len(rows)}, indent=1))
    if not a.apply:
        print("(dry run - re-run with --apply to write the list)")
        return
    with open(out, "x", newline="") as f:
        f.write(f"# How2Sign subset for P-B' and P-D', written by scripts/make_how2sign_subset.py --seed {a.seed}\n"
                f"# source: {SRC} ({len(rows)} usable clips); order np.random.default_rng({a.seed}).permutation, taken until "
                f">= H = {target:.3f} s (hand-visible Kinetics, {HV_SUMMARY})\n"
                f"# result: {len(chosen)} clips, {total:.3f} s = {total / 3600:.4f} h\n")
        w = csv.writer(f, delimiter="\t")
        w.writerow(["name", "frames", "fps", "duration_s"])
        for c in chosen:
            w.writerow([c[0], c[5], f"{c[6]:.4f}", f"{c[7]:.3f}"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
