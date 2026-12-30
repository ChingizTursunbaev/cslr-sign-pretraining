#!/usr/bin/env python3
"""CSL-Daily-srft-p10: the 10% label subset for the fine-tuning (signrep_ft) video pipeline (L1).

CSL-Daily-srft is the training set the paper's fine-tuned Hiera arms used (scripts/make_srft_dataset.py):
CSL-Daily train minus the videos whose stride-2 clip sequence is shorter than their gloss label, which
would make CTC infeasible (feat_len(T) = max(4, (max(T,16)-16)//2 + 1) - 2 < #glosses). This script
applies the SAME filter to the existing 10% subset, so the subset stays the prefix-nested p10 of the
seed-0 shuffle (nothing is re-drawn):
    srft-p10 train = [s for s in CSL-Daily-p10 train (same order) if s survives the srft filter]
Checks before writing: the filter re-derived from the LAB1 frames reproduces CorrNet/preprocess/
CSL-Daily-srft exactly; srft-p10 is a subset of both CSL-Daily-p10 and CSL-Daily-srft.
Effective size: no 'prefix' key, so dataloader_video.py:193 drops the last sentence (files - 1).

Writes (never overwrites; refuses if any target exists):
    data/subsets/CSL-Daily-srft-p10/{train,dev,test}_info.npy, gloss_dict.npy
    CorrNet/preprocess/CSL-Daily-srft-p10 -> ../../data/subsets/CSL-Daily-srft-p10   (symlink)
    CorrNet/configs/CSL-Daily-srft-p10.yaml                                            (dataset info)
Default is a dry run; pass --apply to write.
"""
import argparse, filecmp, os, shutil, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = f"{REPO}/CorrNet/preprocess"
SUBSETS = f"{REPO}/data/subsets"
FRAMES = f"{REPO}/data/CSL-Daily_256x256px"
NEW = "CSL-Daily-srft-p10"
W, S = 16, 2                              # Hiera window and the fine-tuning pipeline's signrep_stride


def load(p):
    return np.load(p, allow_pickle=True).item()


def fileids(info):
    return [info[k]["fileid"] for k in sorted(k for k in info if isinstance(k, int))]


def feat_len(t):
    return max(4, (max(t, W) - W) // S + 1) - 2


def ctc_feasible(fi):
    return feat_len(len(os.listdir(f"{FRAMES}/{fi['fileid']}"))) >= len(fi["label"].split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    full = load(f"{PRE}/CSL-Daily/train_info.npy")
    srft = load(f"{PRE}/CSL-Daily-srft/train_info.npy")
    p10 = load(f"{PRE}/CSL-Daily-p10/train_info.npy")
    keep_full = [fi["fileid"] for k, fi in sorted(full.items()) if ctc_feasible(fi)]
    same = keep_full == fileids(srft)
    print(f"CSL-Daily train {len(full)}: srft filter on LAB1 frames keeps {len(keep_full)} "
          f"(drops {len(full) - len(keep_full)}); identical to CSL-Daily-srft ({len(srft)}): {same}")
    if not same:
        sys.exit("ERROR: the filter does not reproduce CSL-Daily-srft; nothing written")

    ok_ids = set(keep_full)
    sub_list = [p10[k] for k in sorted(p10) if p10[k]["fileid"] in ok_ids]
    sub = {i: fi for i, fi in enumerate(sub_list)}
    ids = fileids(sub)
    dropped = [f for f in fileids(p10) if f not in ok_ids]
    print(f"{NEW}: {len(ids)} files (CSL-Daily-p10 {len(p10)} minus {len(dropped)} CTC-infeasible: "
          f"{', '.join(dropped)}), effective {len(ids) - 1}")
    ok = set(ids) <= set(fileids(p10)) and set(ids) <= ok_ids and len(set(ids)) == len(ids)
    ok &= [f for f in fileids(p10) if f in ok_ids] == ids          # p10's order kept
    print(f"  subset of CSL-Daily-p10 and of CSL-Daily-srft, unique, p10 order kept: {ok}")
    if not ok:
        sys.exit("ERROR: checks failed; nothing written")

    d, link, cfg = f"{SUBSETS}/{NEW}", f"{PRE}/{NEW}", f"{REPO}/CorrNet/configs/{NEW}.yaml"
    exist = [t for t in (d, link, cfg) if os.path.lexists(t)]
    if exist:
        sys.exit("ERROR: refusing to overwrite:\n  " + "\n  ".join(exist))
    if not a.apply:
        print("\n(dry run - nothing written; re-run with --apply)")
        return
    os.makedirs(d)
    np.save(f"{d}/train_info.npy", sub)
    for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
        shutil.copy2(f"{PRE}/CSL-Daily-srft/{fn}", f"{d}/{fn}")
        assert filecmp.cmp(f"{d}/{fn}", f"{PRE}/CSL-Daily-p10/{fn}", shallow=False), fn   # same bytes as p10's
    os.symlink(f"../../data/subsets/{NEW}", link)
    with open(cfg, "x") as f:
        f.write("dataset_root: ./dataset/CSL-Daily\n"
                f"dict_path: ./preprocess/{NEW}/gloss_dict.npy\n"
                "evaluation_dir: ./evaluation/slr_eval\n"
                "evaluation_prefix: CSL-Daily-groundtruth\n")
    assert fileids(load(f"{link}/train_info.npy")) == ids
    print(f"wrote {NEW}: {len(ids)} train sentences (read back OK; dev/test/gloss identical to CSL-Daily-p10's)")


if __name__ == "__main__":
    main()
