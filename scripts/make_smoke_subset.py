"""Build the phoenix2014-smoke dataset variant for pipeline smoke tests.

Creates CorrNet/preprocess/phoenix2014-smoke/ with:
  - train_info.npy (first 50 sentences), dev_info.npy / test_info.npy (first 20 each)
  - gloss_dict.npy copied unchanged (so num_classes stays 1296)
plus truncated groundtruth STMs in CorrNet/evaluation/slr_eval/ (where wer_calculation.py
actually reads them from: {evaluation_dir}/{evaluation_prefix}-{mode}.stm), filtered from
the SHIPPED evaluation STMs so format/case matches exactly,
and CorrNet/configs/phoenix2014-smoke.yaml (dataset_info file).

Deterministic: takes the FIRST N entries, no sampling.
"""
import numpy as np
import shutil
import os

CORRNET = os.path.join(os.path.dirname(__file__), "..", "CorrNet")
SRC = os.path.join(CORRNET, "preprocess", "phoenix2014")
DST = os.path.join(CORRNET, "preprocess", "phoenix2014-smoke")
N = {"train": 50, "dev": 20, "test": 20}

os.makedirs(DST, exist_ok=True)

for split, n in N.items():
    info = np.load(os.path.join(SRC, f"{split}_info.npy"), allow_pickle=True).item()
    sub = {k: v for k, v in info.items() if not isinstance(k, int)}  # keep 'prefix' etc.
    kept_ids = []
    for i in range(n):
        sub[i] = info[i]
        kept_ids.append(info[i]["fileid"])
    np.save(os.path.join(DST, f"{split}_info.npy"), sub)

    # filter the evaluation copy of the STM (the one sclite actually uses),
    # matching ids case-insensitively to be safe
    kept = {k.lower() for k in kept_ids}
    eval_dir = os.path.join(CORRNET, "evaluation", "slr_eval")
    src_stm = os.path.join(eval_dir, f"phoenix2014-groundtruth-{split}.stm")
    dst_stm = os.path.join(eval_dir, f"phoenix2014-smoke-groundtruth-{split}.stm")
    matched = 0
    with open(src_stm) as f, open(dst_stm, "w") as out:
        for line in f:
            if line.split()[0].lower() in kept:
                out.write(line)
                matched += 1
    print(f"{split}: {n} sentences, stm lines matched={matched}")
    assert matched == n, f"{split}: expected {n} stm lines, matched {matched}"

shutil.copy2(os.path.join(SRC, "gloss_dict.npy"), os.path.join(DST, "gloss_dict.npy"))

cfg = """dataset_root: ./dataset/phoenix2014/phoenix-2014-multisigner
dict_path: ./preprocess/phoenix2014-smoke/gloss_dict.npy
evaluation_dir: ./evaluation/slr_eval
evaluation_prefix: phoenix2014-smoke-groundtruth
"""
with open(os.path.join(CORRNET, "configs", "phoenix2014-smoke.yaml"), "w") as f:
    f.write(cfg)
print("wrote CorrNet/configs/phoenix2014-smoke.yaml")
