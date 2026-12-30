#!/usr/bin/env python3
"""Write the E7 configs (docs/E7_phoenix_ft_spec.md): configs/journal/e7_signrep_ft3_<frac>_phoenix_s<seed>.yaml.

Template: configs/signrep_finetune_deep_csl.yaml, the conference paper's 3-block SignRep fine-tuning recipe (Hiera
last 3 blocks + fc + CorrNet head; Adam lr 5e-5, wd 1e-4, x0.5 at epochs 18 and 26, 30 epochs, batch 1, beam
decoding). Changed ONLY: model (ft_slr.SignRepFTSLRModel, = slr_network.SLRModel + LAB1 paths), dataset
(phoenix2014-p05 / phoenix2014-p10: the same nested subsets as E5/E5b/E5e/E5f; no video is CTC-infeasible under
the stride-2 pipeline, scripts/make_phoenix_srft_subsets.py), model_args.num_classes (1296, PHOENIX-2014),
random_seed and work_dir. The script checks this on the parsed YAML and refuses to overwrite an existing file.

Usage: python scripts/make_e7_configs.py [--dry-run]
"""
import argparse, copy, os, sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = "configs/signrep_finetune_deep_csl.yaml"
FRACS = ("p05", "p10")
SEEDS = (0, 1, 2)


def render(text, frac, seed):
    name = f"e7_signrep_ft3_{frac}_phoenix"
    out = []
    for line in text.splitlines():
        if line.startswith("work_dir:"):
            line = f"work_dir: ./work_dir/{name}_s{seed}/"
        elif line.startswith("random_seed:"):
            line = f"random_seed: {seed}"
        elif line.startswith("dataset:"):
            line = f"dataset: phoenix2014-{frac}"
        elif line.startswith("model: "):
            line = "model: ft_slr.SignRepFTSLRModel"
        elif line.strip().startswith("num_classes:"):
            line = "  num_classes: 1296"
        out.append(line)
    hdr = (f"# E7 SignRep 3-block fine-tuning, PHOENIX-2014 {frac[1:]}% labels, seed {seed} (docs/E7_phoenix_ft_spec.md; "
           f"written by scripts/make_e7_configs.py from {TEMPLATE}; run with loop/run_ft_experiment.sh)")
    return f"{name}_s{seed}", hdr + "\n" + "\n".join(out[1:] if out[0].startswith("#") else out) + "\n"


def check(tpl, new, frac, seed):
    want = copy.deepcopy(tpl)
    want.update(work_dir=new["work_dir"], random_seed=seed, dataset=f"phoenix2014-{frac}",
                model="ft_slr.SignRepFTSLRModel")
    want["model_args"]["num_classes"] = 1296
    if want != new:
        diff = sorted(k for k in set(want) | set(new) if want.get(k) != new.get(k))
        sys.exit(f"ERROR: config differs from the template outside the E7 keys: {diff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    text = open(os.path.join(REPO, TEMPLATE)).read()
    tpl = yaml.safe_load(text)
    for frac in FRACS:
        for seed in SEEDS:
            name, cfg = render(text, frac, seed)
            check(tpl, yaml.safe_load(cfg), frac, seed)
            path = os.path.join(REPO, "configs", "journal", name + ".yaml")
            if a.dry_run:
                print("would write", os.path.relpath(path, REPO))
                continue
            with open(path, "x") as f:
                f.write(cfg)
            print("wrote", os.path.relpath(path, REPO))


if __name__ == "__main__":
    main()
