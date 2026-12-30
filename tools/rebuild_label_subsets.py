#!/usr/bin/env python3
"""Rebuild the low-label training subsets from the ID lists in data/subsets/ids/ and CorrNet's official info files.

The lists hold video IDs only, in training order; the gloss annotations come from the CorrNet checkout made by
setup_third_party.sh. Each list of a budget is a prefix of the next larger one (one seed-0 shuffle). Existing subsets are kept.
    python tools/rebuild_label_subsets.py
"""
import glob, os, shutil
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = os.path.join(REPO, "CorrNet", "preprocess")
for lst in sorted(glob.glob(os.path.join(REPO, "data/subsets/ids/*.txt"))):
    name = os.path.basename(lst)[:-4]
    base = os.path.join(PRE, "CSL-Daily" if name.startswith("CSL-Daily") else "phoenix2014")
    out = os.path.join(REPO, "data/subsets", name)
    link = os.path.join(PRE, name)
    if not os.path.lexists(link): os.symlink(os.path.relpath(out, PRE), link)
    if os.path.exists(out): print("exists, kept:", name); continue
    full = np.load(os.path.join(base, "train_info.npy"), allow_pickle=True).item()
    by_id = {v["fileid"]: v for v in full.values() if isinstance(v, dict)}
    ids = open(lst).read().split()
    info = {i: by_id[k] for i, k in enumerate(ids)}
    info.update({k: v for k, v in full.items() if not isinstance(v, dict)})      # PHOENIX-2014's 'prefix' entry
    os.makedirs(out)
    np.save(os.path.join(out, "train_info.npy"), info)
    for f in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"): shutil.copyfile(os.path.join(base, f), os.path.join(out, f))
    print(f"{name}: {len(ids)} training videos")
