"""Build CSL-Daily-srft: CSL-Daily for SignRep fine-tuning, with the 21 train videos
whose stride-2 clip feat_len < gloss-label dropped (they would crash CTC). dev/test
unchanged (eval unaffected). Reuses CSL-Daily gloss dict + groundtruth STMs.
"""
import numpy as np, glob, shutil, os

CORRNET = os.path.join(os.path.dirname(__file__), "..", "CorrNet")
SRC = os.path.join(CORRNET, "preprocess", "CSL-Daily")
DST = os.path.join(CORRNET, "preprocess", "CSL-Daily-srft")
FRAMES = "/path/to/repo/data/CSL-Daily_256x256px"
S, W = 2, 16
os.makedirs(DST, exist_ok=True)


def feat_len(T):
    n = max(4, (max(T, W) - W) // S + 1)
    return n - 2


# train: drop CTC-infeasible samples, re-index
info = np.load(os.path.join(SRC, "train_info.npy"), allow_pickle=True).item()
kept = {}
dropped = 0
for k in sorted(x for x in info if isinstance(x, int)):
    fi = info[k]
    T = len(glob.glob(f"{FRAMES}/{fi['fileid']}/*.jpg"))
    L = len(fi["label"].split())
    if feat_len(T) < L:
        dropped += 1
        continue
    kept[len(kept)] = fi
for nk in info:                          # carry non-int meta keys (e.g. 'prefix') if any
    if not isinstance(nk, int):
        kept[nk] = info[nk]
np.save(os.path.join(DST, "train_info.npy"), kept)
print(f"train: dropped {dropped} CTC-infeasible, kept {sum(1 for x in kept if isinstance(x,int))}")

# dev/test: copy unchanged
for split in ("dev", "test"):
    shutil.copy2(os.path.join(SRC, f"{split}_info.npy"), os.path.join(DST, f"{split}_info.npy"))
shutil.copy2(os.path.join(SRC, "gloss_dict.npy"), os.path.join(DST, "gloss_dict.npy"))

cfg = """dataset_root: ./dataset/CSL-Daily
dict_path: ./preprocess/CSL-Daily-srft/gloss_dict.npy
evaluation_dir: ./evaluation/slr_eval
evaluation_prefix: CSL-Daily-groundtruth
"""
open(os.path.join(CORRNET, "configs", "CSL-Daily-srft.yaml"), "w").write(cfg)
print("wrote CSL-Daily-srft.yaml")

# ---- smoke subset CSL-Daily-srft-smoke (24/8/8 from filtered) + subset STMs ----
EVAL = os.path.join(CORRNET, "evaluation", "slr_eval")
SDST = os.path.join(CORRNET, "preprocess", "CSL-Daily-srft-smoke")
os.makedirs(SDST, exist_ok=True)
N = {"train": 24, "dev": 8, "test": 8}
src_for = {"train": kept,
           "dev": np.load(os.path.join(SRC, "dev_info.npy"), allow_pickle=True).item(),
           "test": np.load(os.path.join(SRC, "test_info.npy"), allow_pickle=True).item()}
for split, n in N.items():
    src = src_for[split]
    keys = sorted(x for x in src if isinstance(x, int))[:n]
    sub = {i: src[k] for i, k in enumerate(keys)}
    np.save(os.path.join(SDST, f"{split}_info.npy"), sub)
    kf = {src[k]["fileid"] for k in keys}
    with open(os.path.join(EVAL, f"CSL-Daily-groundtruth-{split}.stm")) as f, \
         open(os.path.join(EVAL, f"CSL-Daily-srft-smoke-groundtruth-{split}.stm"), "w") as o:
        for line in f:
            if line.split()[0] in kf:
                o.write(line)
shutil.copy2(os.path.join(SRC, "gloss_dict.npy"), os.path.join(SDST, "gloss_dict.npy"))
open(os.path.join(CORRNET, "configs", "CSL-Daily-srft-smoke.yaml"), "w").write(
    cfg.replace("CSL-Daily-srft/gloss_dict", "CSL-Daily-srft-smoke/gloss_dict")
       .replace("CSL-Daily-groundtruth", "CSL-Daily-srft-smoke-groundtruth"))
print("wrote CSL-Daily-srft-smoke subset + config")
