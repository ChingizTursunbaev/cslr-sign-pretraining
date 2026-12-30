#!/usr/bin/env python3
"""B2 sampler dry run (prereg/b2_matched_settings.md, Part B): CPU only, no GPU, no training step, no optimiser.

For each new pretraining run it builds the exact dataset / sampler / DataLoader of scripts/pretrain_continue.py
(main(): same classes, BudgetSampler(len(files), steps * per_step, seed), batch_size per_step, drop_last) with the
arguments loop/run_pretrain.sh passes, draws the first 2 batches (workers 0) and reports:
  - videos per batch and windows per video (expected 16 x 2, flattened to 32 windows as the training loop does);
  - that both windows of a pair come from the same clip, with their frame indices (re-drawn with the same RNG stream);
  - the mask the training step draws: official Hiera get_random_mask(x, mask_ratio) on the flattened batch, after
    torch.manual_seed(seed) as in main(); kept / total mask units and the realised mask ratio.
Runs: pBm (Sign-Pix-M, how2sign, pixel-m) seed 0, pAm (Kin-Pix-M, kinetics, pixel-m) seed 0, and, for comparison,
P-D seed 2 (how2sign, signrep-regmean: PairClipDataset with keypoint targets). Writes <out>/dryrun.json and dryrun.md;
refuses to overwrite.
Usage: python scripts/b2_sampler_dryrun.py --out results/journal/<date>_b2_sampler_dryrun
"""
import argparse, importlib.util, json, os, sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("pc", os.path.join(REPO, "scripts", "pretrain_continue.py"))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

# argv exactly as loop/run_pretrain.sh builds it (OBJ_ARGS + fixed flags); workers 0 here (CPU dry run only)
COMMON = ["--budget-clips", "3000000", "--batch", "32", "--schedule", "constant", "--save-every-clips", "500000",
          "--workers", "0", "--log-every", "20", "--out", "/nonexistent/train"]
RUNS = {"pBm seed 0 (Sign-Pix-M)": ["--corpus", "how2sign", "--objective", "pixel", "--mask-ratio", "0.8", "--pixel-pairs",
                                    "--seed", "0"],
        "pAm seed 0 (Kin-Pix-M)": ["--corpus", "kinetics", "--objective", "pixel", "--mask-ratio", "0.8", "--pixel-pairs",
                                   "--seed", "0"],
        "P-D seed 2 (Sign-Pose)": ["--corpus", "how2sign", "--objective", "signrep", "--reg-norm", "mean", "--seed", "2"]}


def dry(argv, model, n_batches=2):
    a = pc.build_parser().parse_args(argv + COMMON)
    signrep = a.objective == "signrep"
    mask_ratio = a.mask_ratio if a.mask_ratio is not None else (0.8 if signrep else 0.9)
    steps = a.budget_clips // a.batch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    files = pc.corpus_files(a.corpus)
    if signrep:
        per_step, ds = a.batch // 2, pc.PairClipDataset(files, a.seed, a.kp_conf, kp_root=pc.KP_ROOT[a.corpus], frames=a.frames)
    elif a.pixel_pairs:
        per_step, ds = a.batch // 2, pc.PixelPairDataset(files, a.seed, a.frames)
    else:
        per_step, ds = a.batch, pc.ClipDataset(files, a.seed, a.frames)
    sampler = pc.BudgetSampler(len(files), steps * per_step, a.seed)
    keys = iter(sampler)
    loader = torch.utils.data.DataLoader(ds, batch_size=per_step, sampler=sampler, num_workers=0, drop_last=True)
    out = {"argv": argv, "corpus_clips": len(files), "steps": steps, "videos_per_batch": per_step,
           "mask_ratio_arg": mask_ratio, "batches": []}
    for b, batch in zip(range(n_batches), loader):
        x = batch[0] if signrep else batch                     # (16, 2, 3, 16, 224, 224)
        flat = x.flatten(0, 1)                                 # what the training loop feeds the model
        bk = [next(keys) for _ in range(per_step)]             # the (clip index, draw) pairs of this batch
        pairs = []
        for (i, draw), v in zip(bk, x):
            rng = np.random.default_rng([a.seed, draw])
            idx = [pc.load_clip(files[i], rng, a.frames)[1] for _ in range(2)]
            rng = np.random.default_rng([a.seed, draw])
            same = all(torch.equal(pc.load_clip(files[i], rng, a.frames)[0], v[w]) for w in range(2))
            pairs.append({"clip": os.path.basename(files[i]), "draw": draw, "frames_w0": [int(t) for t in idx[0]],
                          "frames_w1": [int(t) for t in idx[1]], "windows_equal_redraw": same})
        mask = model.get_random_mask(flat, mask_ratio)         # 1 = keep
        kept = mask.sum(1)
        out["batches"].append({
            "batch_tensor_shape": list(x.shape), "flattened_shape": list(flat.shape),
            "distinct_clips": len({p["clip"] for p in pairs}), "pairs": pairs,
            "flatten_order": "window 2k and 2k+1 = the two windows of video k",
            "mask_units_total": int(mask.shape[1]), "mask_units_kept_per_window": sorted({int(k) for k in kept}),
            "realised_mask_ratio": float(1 - kept.float().mean() / mask.shape[1])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; not overwriting")
    torch.manual_seed(0)
    model = pc.load_model().eval()                             # CPU; only get_random_mask is used
    res = {name: dry(argv, model) for name, argv in RUNS.items()}
    os.makedirs(a.out)
    json.dump(res, open(os.path.join(a.out, "dryrun.json"), "w"), indent=1)
    L = ["# B2 sampler dry run (CPU, first 2 batches per run; scripts/b2_sampler_dryrun.py)", ""]
    for name, r in res.items():
        L.append(f"## {name}")
        L.append(f"argv (+ fixed runner flags): `{' '.join(r['argv'])}`; corpus clips {r['corpus_clips']}; "
                 f"steps {r['steps']}; videos per batch {r['videos_per_batch']}; mask ratio argument {r['mask_ratio_arg']}")
        for k, b in enumerate(r["batches"]):
            p0 = b["pairs"][0]
            L.append(f"- batch {k}: tensor {b['batch_tensor_shape']} -> flattened {b['flattened_shape']}; "
                     f"{b['distinct_clips']} distinct clips x 2 windows; both windows re-drawn identically: "
                     f"{all(p['windows_equal_redraw'] for p in b['pairs'])}; mask units kept "
                     f"{b['mask_units_kept_per_window']} of {b['mask_units_total']} per window -> realised mask ratio "
                     f"{b['realised_mask_ratio']:.4f}; e.g. clip {p0['clip']} (draw {p0['draw']}): window 0 frames "
                     f"{p0['frames_w0'][0]}..{p0['frames_w0'][-1]}, window 1 frames {p0['frames_w1'][0]}..{p0['frames_w1'][-1]}")
        L.append("")
    open(os.path.join(a.out, "dryrun.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
