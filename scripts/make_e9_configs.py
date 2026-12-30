#!/usr/bin/env python3
"""Write the E9 configs (docs/E9_phoenix_ft_rescale_spec.md): configs/journal/e9_signrep_ft3_rescale_<frac>_phoenix_s<seed>.yaml.

Each E9 config is its E7 config (configs/journal/e7_signrep_ft3_<frac>_phoenix_s<seed>.yaml: the conference 3-block
SignRep fine-tuning recipe on PHOENIX-2014) with ONLY feeder_args.temporal_rescale switched on (CorrNet's
TemporalRescale(0.2), training transform only: the augmentation of the ResNet18 end-to-end recipe) and work_dir
renamed. The script checks this on the parsed YAML and refuses to overwrite an existing file.

Usage: python scripts/make_e9_configs.py [--dry-run]
"""
import argparse, copy, os, sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRACS = ("p05", "p10")
SEEDS = (0, 1, 2)


def render(text, frac, seed):
    name = f"e9_signrep_ft3_rescale_{frac}_phoenix"
    out, n_rescale = [], 0
    for line in text.splitlines():
        if line.startswith("work_dir:"):
            line = f"work_dir: ./work_dir/{name}_s{seed}/"
        elif line.strip() == "temporal_rescale: False":
            line, n_rescale = line.replace("False", "True"), n_rescale + 1
        out.append(line)
    if n_rescale != 1:
        sys.exit(f"ERROR: expected one 'temporal_rescale: False' line in the E7 config, found {n_rescale}")
    hdr = (f"# E9 SignRep 3-block fine-tuning WITH temporal rescaling, PHOENIX-2014 {frac[1:]}% labels, seed {seed} "
           f"(docs/E9_phoenix_ft_rescale_spec.md; written by scripts/make_e9_configs.py from the E7 config; "
           f"run with loop/run_ft_experiment.sh)")
    return f"{name}_s{seed}", hdr + "\n" + "\n".join(out[1:] if out[0].startswith("#") else out) + "\n"


def check(src, new):
    want = copy.deepcopy(src)
    want["work_dir"] = new["work_dir"]
    want["feeder_args"]["temporal_rescale"] = True
    if want != new:
        diff = sorted(k for k in set(want) | set(new) if want.get(k) != new.get(k))
        sys.exit(f"ERROR: config differs from its E7 config outside the E9 keys: {diff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for frac in FRACS:
        for seed in SEEDS:
            src_path = os.path.join(REPO, "configs", "journal", f"e7_signrep_ft3_{frac}_phoenix_s{seed}.yaml")
            text = open(src_path).read()
            name, body = render(text, frac, seed)
            check(yaml.safe_load(text), yaml.safe_load(body))
            path = os.path.join(REPO, "configs", "journal", f"{name}.yaml")
            if a.dry_run:
                print(f"would write {os.path.relpath(path, REPO)}")
                continue
            with open(path, "x") as f:
                f.write(body)
            print(f"wrote {os.path.relpath(path, REPO)}")


if __name__ == "__main__":
    main()
