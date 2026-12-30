"""Build CSL-Daily-signrep-smoke subset for the SignRep frozen-feature smoke test.

Takes the FIRST N (sorted) CSL-Daily videos per split (same ordering the extraction
--limit uses, so the cached features line up), writes subset info dicts + subset
groundtruth STMs, and a dataset config. Deterministic.
"""
import numpy as np, shutil, os

CORRNET = os.path.join(os.path.dirname(__file__), "..", "CorrNet")
SRC = os.path.join(CORRNET, "preprocess", "CSL-Daily")
DST = os.path.join(CORRNET, "preprocess", "CSL-Daily-signrep-smoke")
EVAL = os.path.join(CORRNET, "evaluation", "slr_eval")
N = {"train": 24, "dev": 8, "test": 8}
os.makedirs(DST, exist_ok=True)

for split, n in N.items():
    info = np.load(os.path.join(SRC, f"{split}_info.npy"), allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))[:n]
    sub = {i: info[k] for i, k in enumerate(keys)}
    np.save(os.path.join(DST, f"{split}_info.npy"), sub)
    kept = {info[k]["fileid"] for k in keys}
    src_stm = os.path.join(EVAL, f"CSL-Daily-groundtruth-{split}.stm")
    dst_stm = os.path.join(EVAL, f"CSL-Daily-signrep-smoke-groundtruth-{split}.stm")
    m = 0
    with open(src_stm) as f, open(dst_stm, "w") as out:
        for line in f:
            if line.split()[0] in kept:
                out.write(line); m += 1
    print(f"{split}: {n} videos, stm matched {m}")
    assert m == n, f"{split}: stm matched {m} != {n}"

shutil.copy2(os.path.join(SRC, "gloss_dict.npy"), os.path.join(DST, "gloss_dict.npy"))
cfg = """dataset_root: ./dataset/CSL-Daily
dict_path: ./preprocess/CSL-Daily-signrep-smoke/gloss_dict.npy
evaluation_dir: ./evaluation/slr_eval
evaluation_prefix: CSL-Daily-signrep-smoke-groundtruth
"""
open(os.path.join(CORRNET, "configs", "CSL-Daily-signrep-smoke.yaml"), "w").write(cfg)
print("wrote CSL-Daily-signrep-smoke.yaml")
