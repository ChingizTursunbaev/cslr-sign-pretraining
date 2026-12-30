#!/usr/bin/env python3
"""PHOENIX-2014 low-label subsets p10/p15/p25/p50 for E5/E5b, made exactly like the CSL-Daily ones.

Method (scripts/make_lowlabel_subsets.py + scripts/add_p15.py, used for data/subsets/CSL-Daily-p*):
    order = np.random.default_rng(0).permutation(n)     # ONE fixed seed-0 shuffle
    m     = int(round(n * frac))
    keep  = sorted(order[:m])                           # prefix of that shuffle -> nested
    sub   = {i: full[keep[i]] for i in range(m)}        # re-indexed 0..m-1
    dev_info / test_info / gloss_dict copied unchanged from the full dataset.
Before writing anything, this script re-derives the four existing CSL-Daily subsets with that
code and requires them to match data/subsets/CSL-Daily-p* exactly (same fileids, same order).

One PHOENIX difference, stated so nobody trips on it: n counts samples (integer keys, 5671),
not len(dict). The PHOENIX info files carry a 'prefix' key (CSL-Daily's do not); it is copied
into every subset, so CorrNet's `len(inputs_list) - 1` (dataloader_video.py:193) drops nothing
here: effective train sizes = file counts, unlike CSL-Daily.

Writes (never overwrites; refuses if any target exists):
    data/subsets/phoenix2014-pNN/{train,dev,test}_info.npy, gloss_dict.npy
    CorrNet/preprocess/phoenix2014-pNN -> ../../data/subsets/phoenix2014-pNN   (symlink)
    CorrNet/configs/phoenix2014-pNN.yaml                                        (dataset info)
Default is a dry run; pass --apply to write.
"""
import argparse, os, shutil, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = f"{REPO}/CorrNet/preprocess"
SUBSETS = f"{REPO}/data/subsets"
FRACS = [("p10", 0.10), ("p15", 0.15), ("p25", 0.25), ("p50", 0.50)]
FRAMES_256 = f"{REPO}/CorrNet/dataset/phoenix2014/features/fullFrame-256x256px"
CACHES = [f"{REPO}/data/signrep_features_phoenix", f"{REPO}/data/kinetics_latent_features_phoenix"]


def load(p):
    return np.load(p, allow_pickle=True).item()


def make(full, frac):
    keys = sorted(k for k in full if isinstance(k, int))
    n = len(keys)
    assert keys == list(range(n)), "sample keys must be 0..n-1"
    order = np.random.default_rng(0).permutation(n)
    m = int(round(n * frac))
    keep = sorted(int(x) for x in order[:m])
    sub = {i: full[keep[i]] for i in range(m)}
    return sub, n


def fileids(info):
    return [info[k]["fileid"] for k in sorted(k for k in info if isinstance(k, int))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ok = True

    # 1) the method reproduces the existing CSL-Daily subsets exactly
    csl = load(f"{PRE}/CSL-Daily/train_info.npy")
    print(f"method check against data/subsets/CSL-Daily-p* (CSL-Daily n = {len(csl)}):")
    for name, fr in FRACS:
        sub, _ = make(csl, fr)
        have = load(f"{SUBSETS}/CSL-Daily-{name}/train_info.npy")
        same = fileids(sub) == fileids(have) and len(have) == len(sub)
        ok &= same
        print(f"  CSL-Daily-{name}: re-derived {len(sub)}, on disk {len(have)}, identical: {same}")
    if not ok:
        sys.exit("ERROR: method does not reproduce the CSL-Daily subsets; nothing written")

    # 2) PHOENIX-2014 subsets
    full = load(f"{PRE}/phoenix2014/train_info.npy")
    subs = {}
    for name, fr in FRACS:
        sub, n = make(full, fr)
        sub["prefix"] = full["prefix"]
        subs[name] = sub
    print(f"\nPHOENIX-2014 (n = {n} train samples; 'prefix' key copied):")
    ids = {name: fileids(s) for name, s in subs.items()}
    full_ids = set(fileids(full))
    for name, fr in FRACS:
        s = ids[name]
        print(f"  phoenix2014-{name}: {len(s)} sentences ({len(s) / n:.4f} of {n}), "
              f"unique {len(set(s)) == len(s)}, in full train {set(s) <= full_ids}")
        ok &= len(set(s)) == len(s) and set(s) <= full_ids
    for (n1, _), (n2, _) in zip(FRACS, FRACS[1:]):
        nested = set(ids[n1]) <= set(ids[n2])
        ok &= nested
        print(f"  {n1} subset of {n2}: {nested}")
    # every subset sentence must have frames (E5b) and both cached features (E5)
    need = sorted(set(ids["p50"]))
    folders = {v["fileid"]: v["folder"] for k, v in full.items() if isinstance(k, int)}
    no_frames = [f for f in need if not os.path.isdir(os.path.join(FRAMES_256, os.path.dirname(folders[f])))]
    print(f"  p50 sentences without 256x256 frames: {len(no_frames)}")
    ok &= not no_frames
    for c in CACHES:
        miss = [f for f in need if not os.path.exists(f"{c}/train/{f}_features.npy")]
        print(f"  p50 sentences missing from {os.path.relpath(c, REPO)}: {len(miss)}")
        ok &= not miss
    if not ok:
        sys.exit("ERROR: checks failed; nothing written")

    # 3) write
    targets = []
    for name, _ in FRACS:
        targets += [f"{SUBSETS}/phoenix2014-{name}", f"{PRE}/phoenix2014-{name}",
                    f"{REPO}/CorrNet/configs/phoenix2014-{name}.yaml"]
    exist = [t for t in targets if os.path.lexists(t)]
    if exist:
        sys.exit("ERROR: refusing to overwrite existing subset files:\n  " + "\n  ".join(exist))
    if not a.apply:
        print("\n(dry run - nothing written; re-run with --apply)")
        return
    for name, _ in FRACS:
        d = f"{SUBSETS}/phoenix2014-{name}"
        os.makedirs(d)
        np.save(f"{d}/train_info.npy", subs[name])
        for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
            shutil.copy2(f"{PRE}/phoenix2014/{fn}", f"{d}/{fn}")
        os.symlink(f"../../data/subsets/phoenix2014-{name}", f"{PRE}/phoenix2014-{name}")
        with open(f"{REPO}/CorrNet/configs/phoenix2014-{name}.yaml", "x") as f:
            f.write("dataset_root: ./dataset/phoenix2014/phoenix-2014-multisigner\n"
                    f"dict_path: ./preprocess/phoenix2014-{name}/gloss_dict.npy\n"
                    "evaluation_dir: ./evaluation/slr_eval\n"
                    "evaluation_prefix: phoenix2014-groundtruth\n")
        back = load(f"{PRE}/phoenix2014-{name}/train_info.npy")
        assert fileids(back) == ids[name] and back["prefix"] == full["prefix"]
        print(f"  wrote phoenix2014-{name}: {len(ids[name])} train sentences (read back OK)")


if __name__ == "__main__":
    main()
