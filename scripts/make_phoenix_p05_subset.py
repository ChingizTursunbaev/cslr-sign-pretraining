#!/usr/bin/env python3
"""PHOENIX-2014 5% label subset (phoenix2014-p05) for E5e/E5f, the next fraction BELOW 10%.

Same method and the SAME seed-0 shuffle as scripts/make_phoenix_lowlabel_subsets.py (p10/p15/p25/p50):
    order = np.random.default_rng(0).permutation(n);  m = int(round(n * frac));  keep = sorted(order[:m])
so p05 is the FIRST m = round(5671 * 0.05) = 284 positions of that shuffle and p05 < p10 < p15 < p25 < p50
holds by construction. Before writing, this script
  - re-derives the four existing PHOENIX-2014 subsets with that method and requires them to equal
    data/subsets/phoenix2014-p* on disk (same fileids, same order, same 'prefix' key),
  - checks p05 is unique, inside the full train split, and a subset of every existing fraction,
  - checks every p05 sentence has 256x256 frames (E5f) and both cached features (E5e).
The 'prefix' key is copied (see the p10 script): effective train size = file count = 284.

Writes (never overwrites; refuses if any target exists):
    data/subsets/phoenix2014-p05/{train,dev,test}_info.npy, gloss_dict.npy
    CorrNet/preprocess/phoenix2014-p05 -> ../../data/subsets/phoenix2014-p05   (symlink)
    CorrNet/configs/phoenix2014-p05.yaml                                        (dataset info)
Default is a dry run; pass --apply to write.
"""
import argparse, importlib.util, os, shutil, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("lowlabel", f"{REPO}/scripts/make_phoenix_lowlabel_subsets.py")
low = importlib.util.module_from_spec(spec)
spec.loader.exec_module(low)
NAME, FRAC = "p05", 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ok = True
    full = low.load(f"{low.PRE}/phoenix2014/train_info.npy")

    print("method check against data/subsets/phoenix2014-p* on disk:")
    disk = {}
    for name, fr in low.FRACS:
        sub, n = low.make(full, fr)
        have = low.load(f"{low.SUBSETS}/phoenix2014-{name}/train_info.npy")
        disk[name] = low.fileids(have)
        same = (low.fileids(sub) == disk[name] and len(have) == len(sub) + 1
                and have.get("prefix") == full["prefix"])
        ok &= same
        print(f"  phoenix2014-{name}: re-derived {len(sub)}, on disk {len(disk[name])}, identical: {same}")
    if not ok:
        sys.exit("ERROR: method does not reproduce the existing PHOENIX-2014 subsets; nothing written")

    sub, n = low.make(full, FRAC)
    sub["prefix"] = full["prefix"]
    ids = low.fileids(sub)
    order = np.random.default_rng(0).permutation(n)
    first = sorted(int(x) for x in order[:len(ids)])
    is_prefix = ids == [full[k]["fileid"] for k in first]
    unique, inside = len(set(ids)) == len(ids), set(ids) <= set(low.fileids(full))
    print(f"\nphoenix2014-{NAME}: {len(ids)} sentences ({len(ids) / n:.4f} of {n}) = first {len(ids)} positions "
          f"of the seed-0 shuffle: {is_prefix}; unique {unique}; in full train {inside}")
    ok &= is_prefix and unique and inside
    for name, _ in low.FRACS:
        nested = set(ids) <= set(disk[name])
        ok &= nested
        print(f"  {NAME} subset of {name} (on disk): {nested}")
    folders = {v["fileid"]: v["folder"] for k, v in full.items() if isinstance(k, int)}
    no_frames = [f for f in ids if not os.path.isdir(os.path.join(low.FRAMES_256, os.path.dirname(folders[f])))]
    print(f"  {NAME} sentences without 256x256 frames: {len(no_frames)}")
    ok &= not no_frames
    for c in low.CACHES:
        miss = [f for f in ids if not os.path.exists(f"{c}/train/{f}_features.npy")]
        print(f"  {NAME} sentences missing from {os.path.relpath(c, REPO)}: {len(miss)}")
        ok &= not miss
    if not ok:
        sys.exit("ERROR: checks failed; nothing written")

    d = f"{low.SUBSETS}/phoenix2014-{NAME}"
    targets = [d, f"{low.PRE}/phoenix2014-{NAME}", f"{REPO}/CorrNet/configs/phoenix2014-{NAME}.yaml"]
    exist = [t for t in targets if os.path.lexists(t)]
    if exist:
        sys.exit("ERROR: refusing to overwrite existing subset files:\n  " + "\n  ".join(exist))
    if not a.apply:
        print("\n(dry run - nothing written; re-run with --apply)")
        return
    os.makedirs(d)
    np.save(f"{d}/train_info.npy", sub)
    for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
        shutil.copy2(f"{low.PRE}/phoenix2014/{fn}", f"{d}/{fn}")
    os.symlink(f"../../data/subsets/phoenix2014-{NAME}", f"{low.PRE}/phoenix2014-{NAME}")
    with open(f"{REPO}/CorrNet/configs/phoenix2014-{NAME}.yaml", "x") as f:
        f.write("dataset_root: ./dataset/phoenix2014/phoenix-2014-multisigner\n"
                f"dict_path: ./preprocess/phoenix2014-{NAME}/gloss_dict.npy\n"
                "evaluation_dir: ./evaluation/slr_eval\n"
                "evaluation_prefix: phoenix2014-groundtruth\n")
    back = low.load(f"{low.PRE}/phoenix2014-{NAME}/train_info.npy")
    assert low.fileids(back) == ids and back["prefix"] == full["prefix"]
    print(f"  wrote phoenix2014-{NAME}: {len(ids)} train sentences (read back OK)")


if __name__ == "__main__":
    main()
