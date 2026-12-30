#!/usr/bin/env python3
"""Completeness check of a B2 block BEFORE it is read (prereg/b2_matched_settings.md section 8). Read only.

scripts/b2_run.sh runs heads in the background and its final `wait` does not propagate a failed run, so a crashed or
OOM head would not stop the chain and the block marker would still be written. This check lists, for every config the
block needs, whether its run folder exists and holds a finished record. It reads only the presence of
metrics.json and its "kind" field (never a WER or any other value) and prints nothing else from it.

Usage: python scripts/b2_block_complete.py <YYYYMMDD> <block>     block: 1a | 1b | 2 | 3 | 4
Exit 0 if every run is complete; 1 otherwise (missing runs are infrastructure failures: rerun as _r2, section 8).
"""
import glob, json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def expected(block):
    lat = lambda arms: [f"b2_{a}_ps{p}_3M_frozen_{d}_s{h}" for a, ps in arms for p in ps
                        for d in ("csl", "phoenix") for h in range(3)]
    ro = lambda kind, arms: [f"b2_{a}_ps{p}_3M_{kind}_frozen_phoenix_s{h}" for a in arms for p in range(3) for h in range(3)]
    if block == "1a":
        return lat([("pBm", range(3)), ("pD", (2,))])
    if block == "1b":
        return lat([("pAm", range(3))])
    if block == "2":
        return ro("grid2x2", ("pBm", "pD", "pAm"))
    if block == "3":
        return sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(REPO, "configs/journal/b2e_*.yaml")))
    if block == "4":
        return ro("stage3", ("pBm", "pD"))
    sys.exit(f"unknown block {block}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    date, block = sys.argv[1], sys.argv[2]
    names = expected(block)
    missing_cfg = [n for n in names if not os.path.isfile(os.path.join(REPO, "configs/journal", n + ".yaml"))]
    if missing_cfg:
        sys.exit(f"ERROR: expected configs missing: {missing_cfg[:3]} (check the name pattern)")
    bad = []
    for n in names:
        runs = sorted(glob.glob(os.path.join(REPO, "results/journal", f"{date}_{n}"))
                      + glob.glob(os.path.join(REPO, "results/journal", f"{date}_{n[:-3]}_r*_s{n[-1]}")))
        done = []
        for r in runs:
            f = os.path.join(r, "metrics.json")
            if os.path.isfile(f):
                kind = json.load(open(f)).get("kind")
                done.append((os.path.basename(r), kind))
        if not any(k in (None, "full_run") for _, k in done):
            bad.append((n, [os.path.basename(r) for r in runs], done))
    print(f"block {block}: {len(names)} runs expected, {len(names) - len(bad)} complete, {len(bad)} not complete")
    for n, runs, done in bad:
        print(f"  NOT COMPLETE {n}: folders {runs or 'none'}; finished records {done or 'none'}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
