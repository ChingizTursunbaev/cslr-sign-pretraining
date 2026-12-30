"""Build the phoenix2014-T-smoke dataset variant for the runner's smoke step (E4).

Same recipe as scripts/make_smoke_subset.py (which built phoenix2014-smoke):
  - CorrNet/preprocess/phoenix2014-T-smoke/{train,dev,test}_info.npy: the FIRST 50 / 20 / 20
    sentences of CorrNet/preprocess/phoenix2014-T (plus the 'prefix' key, so the feeder's
    len - 1 drops nothing), gloss_dict.npy copied unchanged (num_classes stays 1116)
  - CorrNet/evaluation/slr_eval/phoenix2014-T-smoke-groundtruth-{split}.stm, filtered from the
    shipped phoenix2014-T STMs (where wer_calculation.py reads them)
  - CorrNet/configs/phoenix2014-T-smoke.yaml (dataset_info file)

Deterministic: no sampling. Refuses to overwrite anything that already exists.
"""
import os
import shutil
import sys

import numpy as np

CORRNET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "CorrNet")
SRC = os.path.join(CORRNET, "preprocess", "phoenix2014-T")
DST = os.path.join(CORRNET, "preprocess", "phoenix2014-T-smoke")
EVAL = os.path.join(CORRNET, "evaluation", "slr_eval")
CFG = os.path.join(CORRNET, "configs", "phoenix2014-T-smoke.yaml")
N = {"train": 50, "dev": 20, "test": 20}

outputs = [DST, CFG] + [os.path.join(EVAL, f"phoenix2014-T-smoke-groundtruth-{s}.stm") for s in N]
existing = [p for p in outputs if os.path.lexists(p)]
if existing:
    sys.exit("refusing to overwrite: " + ", ".join(os.path.relpath(p, CORRNET) for p in existing))

os.makedirs(DST)
for split, n in N.items():
    info = np.load(os.path.join(SRC, f"{split}_info.npy"), allow_pickle=True).item()
    sub = {k: v for k, v in info.items() if not isinstance(k, int)}  # keep 'prefix'
    for i in range(n):
        sub[i] = info[i]
    np.save(os.path.join(DST, f"{split}_info.npy"), sub)

    kept = {info[i]["fileid"] for i in range(n)}
    matched = 0
    with open(os.path.join(EVAL, f"phoenix2014-T-groundtruth-{split}.stm")) as f, \
         open(os.path.join(EVAL, f"phoenix2014-T-smoke-groundtruth-{split}.stm"), "w") as out:
        for line in f:
            if line.split()[0] in kept:
                out.write(line)
                matched += 1
    print(f"{split}: {n} sentences, stm lines matched={matched}")
    assert matched == n, f"{split}: expected {n} stm lines, matched {matched}"

shutil.copy2(os.path.join(SRC, "gloss_dict.npy"), os.path.join(DST, "gloss_dict.npy"))
with open(CFG, "w") as f:
    f.write("dataset_root: ./dataset/phoenix2014-T\n"
            "dict_path: ./preprocess/phoenix2014-T-smoke/gloss_dict.npy\n"
            "evaluation_dir: ./evaluation/slr_eval\n"
            "evaluation_prefix: phoenix2014-T-smoke-groundtruth\n")
print("wrote CorrNet/configs/phoenix2014-T-smoke.yaml")
