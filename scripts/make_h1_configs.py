#!/usr/bin/env python3
"""Write the H1 configs (docs/H1_heads_spec.md): configs/journal/h1_<head>_<arm>_frozen_csl_s<seed>.yaml.

  head  tlp          model h1_heads.TLPSLRModel, conv_type 2, loss_weights + Cu 0.001, Cp 0.001 (TLP's official weights)
        transformer  model h1_heads.TransformerSLRModel, loss_weights SeqCTC only, model_args + the fixed Transformer
                     settings (d_model 512, 4 layers, 8 heads, feed-forward 2048, dropout 0.1)
  arm   signrep      template configs/signrep_frozen_csl.yaml          (the published frozen SignRep 100% config)
        kinetics     template configs/kinetics_latent_frozen_csl.yaml  (the published frozen Kinetics-MAE 100% config)
  seed  0, 1, 2      random_seed

Everything else is the template's (data, optimizer, lr 1e-4, 40 epochs, batch 2, beam decoding). The script checks, by
loading both YAMLs, that each config differs from its template ONLY in the keys listed above (+ work_dir), and refuses
to overwrite an existing file.

Usage: python scripts/make_h1_configs.py [--dry-run]
"""
import argparse, copy, os, sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = {"signrep": "configs/signrep_frozen_csl.yaml", "kinetics": "configs/kinetics_latent_frozen_csl.yaml"}
TF_ARGS = {"d_model": 512, "num_layers": 4, "nhead": 8, "dim_feedforward": 2048, "dropout": 0.1}
SEEDS = (0, 1, 2)


def render(text, head, arm, seed):
    name = f"h1_{head}_{arm}_frozen_csl_s{seed}"
    out, in_loss = [], False
    for line in text.splitlines():
        if line.startswith("loss_weights:"):
            in_loss = True
            out.append(line)
            continue
        if in_loss and not line.startswith("  "):
            if head == "tlp":
                out += ["  Cu: 0.001", "  Cp: 0.001"]
            in_loss = False
        if in_loss and head == "transformer" and line.strip().split(":")[0] in ("ConvCTC", "Dist"):
            continue
        if line.startswith("work_dir:"):
            line = f"work_dir: ./work_dir/{name}/"
        elif line.startswith("random_seed:"):
            line = f"random_seed: {seed}"
        elif line.startswith("model: "):
            line = "model: h1_heads." + ("TLPSLRModel" if head == "tlp" else "TransformerSLRModel")
        elif line.strip().startswith("conv_type:") and head == "tlp":
            line = "  conv_type: 2"
        out.append(line)
    if head == "transformer":
        out += [f"  {k}: {v}" for k, v in TF_ARGS.items()]
    hdr = (f"# H1 {head} head, {arm} frozen features, CSL-Daily 100%, seed {seed} (docs/H1_heads_spec.md; written by "
           f"scripts/make_h1_configs.py from {TEMPLATES[arm]}; run with loop/run_h1_experiment.sh)")
    return name, hdr + "\n" + "\n".join(out) + "\n"


def check(tpl, new, head, seed):
    want = copy.deepcopy(tpl)
    want["work_dir"], want["random_seed"] = new["work_dir"], seed
    if head == "tlp":
        want["model"] = "h1_heads.TLPSLRModel"
        want["model_args"]["conv_type"] = 2
        want["loss_weights"].update(Cu=0.001, Cp=0.001)
    else:
        want["model"] = "h1_heads.TransformerSLRModel"
        want["loss_weights"] = {"SeqCTC": tpl["loss_weights"]["SeqCTC"]}
        want["model_args"].update(TF_ARGS)
    if want != new:
        diff = sorted(k for k in set(want) | set(new) if want.get(k) != new.get(k))
        sys.exit(f"ERROR: config differs from the template outside the H1 keys: {diff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for head in ("tlp", "transformer"):
        for arm, tpath in TEMPLATES.items():
            text = open(os.path.join(REPO, tpath)).read()
            tpl = yaml.safe_load(text)
            for seed in SEEDS:
                name, cfg = render(text, head, arm, seed)
                check(tpl, yaml.safe_load(cfg), head, seed)
                path = os.path.join(REPO, "configs", "journal", name + ".yaml")
                if a.dry_run:
                    print("would write", os.path.relpath(path, REPO))
                    continue
                with open(path, "x") as f:
                    f.write(cfg)
                print("wrote", os.path.relpath(path, REPO))


if __name__ == "__main__":
    main()
