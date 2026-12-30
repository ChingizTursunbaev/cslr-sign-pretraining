#!/usr/bin/env python3
"""phoenix2014-srft-p05 / -p10: the PHOENIX-2014 5% and 10% label subsets for the fine-tuning (signrep_ft) video
pipeline (E7, docs/E7_phoenix_ft_spec.md).

The fine-tuning pipeline reads 16-frame windows at stride 2 and CorrNet's conv_type 0 head, so a video of T frames
gives feat_len(T) = max(4, (max(T,16)-16)//2 + 1) - 2 steps; videos with fewer steps than glosses are CTC-infeasible
and are dropped, exactly as CSL-Daily-srft / CSL-Daily-srft-p10 were built (scripts/make_csl_srft_p10_subset.py).
Applied to the EXISTING nested subsets, nothing is re-drawn:
    srft-pXX train = [s for s in phoenix2014-pXX train (same order) if feat_len(num_frames) >= #glosses]
Frame counts come from the info files' num_frames (verified 2026-10-17 to match the 256x256 frame trees).
Dev/test/gloss_dict are copied byte-identical from phoenix2014-pXX. The info files carry a 'prefix' key, which is
kept, so the effective size equals the file count.

Writes (never overwrites; refuses if any target exists):
    data/subsets/phoenix2014-srft-pXX/{train,dev,test}_info.npy, gloss_dict.npy
    CorrNet/preprocess/phoenix2014-srft-pXX -> ../../data/subsets/phoenix2014-srft-pXX   (symlink)
    CorrNet/configs/phoenix2014-srft-pXX.yaml                                             (dataset info)
Default is a dry run; pass --apply to write.
"""
import argparse, filecmp, os, shutil, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = f"{REPO}/CorrNet/preprocess"
SUBSETS = f"{REPO}/data/subsets"
W, S = 16, 2                              # Hiera window and the fine-tuning pipeline's signrep_stride
FRACTIONS = ("p05", "p10")


def load(p):
    return np.load(p, allow_pickle=True).item()


def feat_len(t):
    return max(4, (max(t, W) - W) // S + 1) - 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    plans = []
    for fr in FRACTIONS:
        src, new = f"phoenix2014-{fr}", f"phoenix2014-srft-{fr}"
        info = load(f"{PRE}/{src}/train_info.npy")
        keys = sorted(k for k in info if isinstance(k, int))
        keep = [info[k] for k in keys if feat_len(info[k]["num_frames"]) >= len(info[k]["label"].split())]
        dropped = [info[k]["fileid"] for k in keys if feat_len(info[k]["num_frames"]) < len(info[k]["label"].split())]
        sub = {i: fi for i, fi in enumerate(keep)}
        sub["prefix"] = info["prefix"]
        ok = [fi["fileid"] for fi in keep] == [info[k]["fileid"] for k in keys if info[k]["fileid"] not in set(dropped)]
        print(f"{new}: {len(keep)} train sentences ({src} {len(keys)} minus {len(dropped)} CTC-infeasible"
              f"{': ' + ', '.join(dropped) if dropped else ''}); order kept: {ok}")
        if not ok:
            sys.exit("ERROR: order check failed; nothing written")
        d, link, cfg = f"{SUBSETS}/{new}", f"{PRE}/{new}", f"{REPO}/CorrNet/configs/{new}.yaml"
        exist = [t for t in (d, link, cfg) if os.path.lexists(t)]
        if exist:
            sys.exit("ERROR: refusing to overwrite:\n  " + "\n  ".join(exist))
        plans.append((src, new, sub, d, link, cfg))
    if not a.apply:
        print("\n(dry run - nothing written; re-run with --apply)")
        return
    for src, new, sub, d, link, cfg in plans:
        os.makedirs(d)
        np.save(f"{d}/train_info.npy", sub)
        for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
            shutil.copy2(f"{PRE}/{src}/{fn}", f"{d}/{fn}")
            assert filecmp.cmp(f"{d}/{fn}", f"{PRE}/{src}/{fn}", shallow=False), fn
        os.symlink(f"../../data/subsets/{new}", link)
        with open(f"{REPO}/CorrNet/configs/{src}.yaml") as f:
            src_cfg = f.read()
        with open(cfg, "x") as f:
            f.write(src_cfg.replace(f"./preprocess/{src}/", f"./preprocess/{new}/"))
        back = load(f"{link}/train_info.npy")
        assert [back[k]["fileid"] for k in sorted(k for k in back if isinstance(k, int))] == \
               [sub[k]["fileid"] for k in sorted(k for k in sub if isinstance(k, int))]
        print(f"wrote {new} (read back OK; dev/test/gloss identical to {src}'s)")


if __name__ == "__main__":
    main()
