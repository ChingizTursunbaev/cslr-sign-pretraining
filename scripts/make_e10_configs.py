#!/usr/bin/env python3
"""Write the E10 configs (docs/E10_signrep_latent_phoenix_spec.md): configs/journal/e10_signrep_latent_frozen_phoenix_s<seed>.yaml.

Frozen CorrNet head on the released SignRep read at its POOLED LATENT (768-d, pre-projection) on PHOENIX-2014 100%:
the readout of the Part C arms, so it is the readout-matched PHOENIX-2014 anchor (CSL-Daily has one, 33.67, the
camera-ready depth-matched row). Each config is configs/journal/partC_pD_3M_frozen_phoenix_s<seed>.yaml (the head the
Part C arms used on PHOENIX-2014) with ONLY feature_root (data/signrep_latent_features_phoenix) and work_dir changed.
The script checks this on the parsed YAML and refuses to overwrite an existing file.

Usage: python scripts/make_e10_configs.py [--dry-run]
"""
import argparse, copy, os, sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (0, 1, 2)
CACHE = "/path/to/repo/data/signrep_latent_features_phoenix"


def render(text, seed):
    name = "e10_signrep_latent_frozen_phoenix"
    out, n = [], 0
    for line in text.splitlines():
        if line.startswith("work_dir:"):
            line = f"work_dir: ./work_dir/{name}_s{seed}/"
        elif line.strip().startswith("feature_root:"):
            line, n = f"  feature_root: {CACHE}", n + 1
        out.append(line)
    if n != 1:
        sys.exit(f"ERROR: expected one feature_root line, found {n}")
    hdr = (f"# E10 frozen head on the released SignRep POOLED LATENT, PHOENIX-2014 100%, head seed {seed} "
           f"(docs/E10_signrep_latent_phoenix_spec.md; written by scripts/make_e10_configs.py from "
           f"partC_pD_3M_frozen_phoenix_s{seed}.yaml; run with loop/run_experiment.sh)")
    return f"{name}_s{seed}", hdr + "\n" + "\n".join(out[1:] if out[0].startswith("#") else out) + "\n"


def check(src, new, seed):
    want = copy.deepcopy(src)
    want["work_dir"] = new["work_dir"]
    want["feeder_args"]["feature_root"] = CACHE
    if want != new or new["random_seed"] != seed:
        diff = sorted(k for k in set(want) | set(new) if want.get(k) != new.get(k))
        sys.exit(f"ERROR: config differs from the Part C PHOENIX-2014 head outside the E10 keys: {diff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for seed in SEEDS:
        text = open(os.path.join(REPO, "configs", "journal", f"partC_pD_3M_frozen_phoenix_s{seed}.yaml")).read()
        name, body = render(text, seed)
        check(yaml.safe_load(text), yaml.safe_load(body), seed)
        path = os.path.join(REPO, "configs", "journal", f"{name}.yaml")
        if a.dry_run:
            print(f"would write {os.path.relpath(path, REPO)}")
            continue
        with open(path, "x") as f:
            f.write(body)
        print(f"wrote {os.path.relpath(path, REPO)}")


if __name__ == "__main__":
    main()
