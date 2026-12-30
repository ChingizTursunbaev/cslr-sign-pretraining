#!/usr/bin/env python3
"""Write the P7 frozen-head configs (P-A pretraining seed 1; docs/P7_pA_seed1_spec.md; STATUS_partC.md P7).

Each config is the P-A pretraining-seed-0 config of the same dataset and head seed
(configs/journal/partC_pA_3M_frozen_<ds>_s<h>.yaml) with ONLY feature_root (data/partC_pA_ps1_3M_<ds>) and work_dir
changed, exactly as the P-B / P-D seed-1 configs (partC_<pB|pD>_ps1_3M_frozen_*) relate to their seed-0 configs.
--phoenix also writes the PHOENIX-2014 configs (optional part of P7). Never overwrites; default dry run.
"""
import argparse, os, re, sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(REPO, "configs", "journal")


def sub(text, pattern, repl):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    assert n == 1, f"{pattern}: expected exactly one match, found {n}"
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phoenix", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = {}
    for ds in ("csl",) + (("phoenix",) if a.phoenix else ()):
        for h in (0, 1, 2):
            src = os.path.join(J, f"partC_pA_3M_frozen_{ds}_s{h}.yaml")
            name = f"partC_pA_ps1_3M_frozen_{ds}_s{h}"
            t = open(src).read()
            t = sub(t, r"^work_dir: .*$", f"work_dir: ./work_dir/{name}/")
            t = sub(t, r"^  feature_root: /path/to/repo/data/partC_pA_3M_" + ds + "$",
                    f"  feature_root: /path/to/repo/data/partC_pA_ps1_3M_{ds}")
            x, y = yaml.safe_load(open(src)), yaml.safe_load(t)
            x["work_dir"], x["feeder_args"]["feature_root"] = y["work_dir"], y["feeder_args"]["feature_root"]
            assert x == y, name
            out[os.path.join(J, name + ".yaml")] = t
    bad = [p for p, t in out.items() if os.path.exists(p) and open(p).read() != t]
    if bad:
        sys.exit("ERROR: refusing to overwrite:\n  " + "\n  ".join(bad))
    for p, t in out.items():
        if os.path.exists(p):
            continue
        print(("write " if a.apply else "would write ") + os.path.relpath(p, REPO))
        if a.apply:
            with open(p, "x") as f:
                f.write(t)
    if not a.apply:
        print("(dry run - re-run with --apply)")


if __name__ == "__main__":
    main()
