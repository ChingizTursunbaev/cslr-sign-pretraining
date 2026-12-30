#!/usr/bin/env python3
"""CSL-Daily 20% label subset (CSL-Daily-p20) for E1c/E1d: the next prefix of the SAME shuffle.

Method (scripts/make_lowlabel_subsets.py + scripts/add_p15.py, used for data/subsets/CSL-Daily-p*):
    order = np.random.default_rng(0).permutation(n)     # ONE fixed seed-0 shuffle, n = 18401
    m     = int(round(n * frac))                        # 0.20 -> 3680
    keep  = sorted(order[:m])                           # prefix of that shuffle -> nested
    sub   = {i: full[keep[i]] for i in range(m)}        # re-indexed 0..m-1
    dev_info / test_info / gloss_dict copied unchanged from CSL-Daily.
Before writing, the script re-derives the four existing subsets (p10/p15/p25/p50) with that code
and requires them to match data/subsets/CSL-Daily-p* exactly (same fileids, same order), then
checks p10 < p15 < p20 < p25 < p50 (all subset relations) against the files on disk.

Effective size: the CSL-Daily info files have no 'prefix' key, so CorrNet's
`len(inputs_list) - 1` (dataloader_video.py:193) drops the last sentence: 3,680 files, 3,679 used.

Writes (never overwrites; refuses if any target exists):
    data/subsets/CSL-Daily-p20/{train,dev,test}_info.npy, gloss_dict.npy
    CorrNet/preprocess/CSL-Daily-p20 -> ../../data/subsets/CSL-Daily-p20   (symlink)
    CorrNet/configs/CSL-Daily-p20.yaml                                      (dataset info)
Default is a dry run; pass --apply to write.
"""
import argparse, filecmp, os, shutil, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = f"{REPO}/CorrNet/preprocess"
SUBSETS = f"{REPO}/data/subsets"
EXISTING = [("p10", 0.10), ("p15", 0.15), ("p25", 0.25), ("p50", 0.50)]
NEW, NEW_FRAC = "p20", 0.20
FRAMES = f"{REPO}/data/CSL-Daily_256x256px"               # E1d (end-to-end) reads frames
CACHE = f"{REPO}/data/signrep_features"                    # E1c (frozen SignRep) reads this cache


def load(p):
    return np.load(p, allow_pickle=True).item()


def make(full, frac):
    n = len(full)
    assert sorted(full) == list(range(n)), "CSL-Daily train keys must be 0..n-1"
    order = np.random.default_rng(0).permutation(n)
    m = int(round(n * frac))
    keep = sorted(int(x) for x in order[:m])
    return {i: full[keep[i]] for i in range(m)}


def fileids(info):
    return [info[k]["fileid"] for k in sorted(k for k in info if isinstance(k, int))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ok = True

    full = load(f"{PRE}/CSL-Daily/train_info.npy")
    n = len(full)
    print(f"CSL-Daily train n = {n}")
    print("method check against data/subsets/CSL-Daily-p*:")
    on_disk = {}
    for name, fr in EXISTING:
        have = load(f"{SUBSETS}/CSL-Daily-{name}/train_info.npy")
        on_disk[name] = fileids(have)
        same = fileids(make(full, fr)) == on_disk[name]
        ok &= same
        print(f"  CSL-Daily-{name}: on disk {len(have)}, re-derived identical: {same}")
    if not ok:
        sys.exit("ERROR: method does not reproduce the existing subsets; nothing written")

    sub = make(full, NEW_FRAC)
    ids = fileids(sub)
    print(f"\nCSL-Daily-{NEW}: {len(ids)} files ({len(ids) / n:.4f} of {n}), effective {len(ids) - 1}")
    uniq = len(set(ids)) == len(ids)
    ok &= uniq and len(ids) == 3680
    print(f"  unique: {uniq}, in full train: {set(ids) <= set(fileids(full))}")
    ok &= set(ids) <= set(fileids(full))
    chain = [("p10", on_disk["p10"]), ("p15", on_disk["p15"]), (NEW, ids),
             ("p25", on_disk["p25"]), ("p50", on_disk["p50"])]
    for (n1, s1), (n2, s2) in zip(chain, chain[1:]):
        nested = set(s1) < set(s2)
        ok &= nested
        print(f"  {n1} ({len(s1)}) strict subset of {n2} ({len(s2)}): {nested}")
    # 'next prefix of the same shuffle': p20 adds exactly order[2760:3680] to p15
    order = np.random.default_rng(0).permutation(n)
    added = set(ids) - set(on_disk["p15"])
    want = {full[int(i)]["fileid"] for i in order[int(round(n * 0.15)):3680]}
    ok &= added == want
    print(f"  p20 minus p15 = shuffle positions 2760..3679 ({len(added)} sentences): {added == want}")
    no_frames = [f for f in ids if not os.path.isdir(f"{FRAMES}/{f}")]
    no_feat = [f for f in ids if not os.path.exists(f"{CACHE}/train/{f}_features.npy")]
    ok &= not no_frames and not no_feat
    print(f"  sentences without frames in {os.path.relpath(FRAMES, REPO)}: {len(no_frames)}; "
          f"without {os.path.relpath(CACHE, REPO)} features: {len(no_feat)}")
    if not ok:
        sys.exit("ERROR: checks failed; nothing written")

    d = f"{SUBSETS}/CSL-Daily-{NEW}"
    link = f"{PRE}/CSL-Daily-{NEW}"
    cfg = f"{REPO}/CorrNet/configs/CSL-Daily-{NEW}.yaml"
    exist = [t for t in (d, link, cfg) if os.path.lexists(t)]
    if exist:
        sys.exit("ERROR: refusing to overwrite:\n  " + "\n  ".join(exist))
    if not a.apply:
        print("\n(dry run - nothing written; re-run with --apply)")
        return
    os.makedirs(d)
    np.save(f"{d}/train_info.npy", sub)
    for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
        shutil.copy2(f"{PRE}/CSL-Daily/{fn}", f"{d}/{fn}")
        # same bytes as the copies inside the existing subsets
        assert filecmp.cmp(f"{d}/{fn}", f"{SUBSETS}/CSL-Daily-p15/{fn}", shallow=False), fn
    os.symlink(f"../../data/subsets/CSL-Daily-{NEW}", link)
    with open(cfg, "x") as f:
        f.write("dataset_root: ./dataset/CSL-Daily\n"
                f"dict_path: ./preprocess/CSL-Daily-{NEW}/gloss_dict.npy\n"
                "evaluation_dir: ./evaluation/slr_eval\n"
                "evaluation_prefix: CSL-Daily-groundtruth\n")
    assert fileids(load(f"{link}/train_info.npy")) == ids
    print(f"wrote CSL-Daily-{NEW}: {len(ids)} train sentences (read back OK; dev/test/gloss identical "
          f"to CSL-Daily-p15's copies)")


if __name__ == "__main__":
    main()
