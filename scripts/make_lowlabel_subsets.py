"""Create nested low-label CSL-Daily subsets (p10/p25/p50) for the data-efficiency study.
Mirrors the CSL-Daily-srft variant pattern: preprocess/<name>/ with reduced train_info +
copied dev/test/gloss, plus CorrNet/configs/<name>.yaml dataset-info, plus frozen model configs.
Deterministic (seed 0); nested so p10 subset of p25 subset of p50. Re-runnable (idempotent overwrite).
"""
import numpy as np, shutil, os
ROOT = "/path/to/repo"
PRE  = f"{ROOT}/CorrNet/preprocess"
CCFG = f"{ROOT}/CorrNet/configs"      # dataset-info configs (main.py reads ./configs/<dataset>.yaml)
MCFG = f"{ROOT}/configs"              # model configs (passed as --config)

full = np.load(f"{PRE}/CSL-Daily/train_info.npy", allow_pickle=True).item()
n = len(full)
order = np.random.default_rng(0).permutation(n)   # one fixed shuffle -> nested prefixes
FRACS = [("p50", 0.50), ("p25", 0.25), ("p10", 0.10)]

base_model = open(f"{MCFG}/signrep_frozen_csl.yaml").read()
assert "dataset: CSL-Daily" in base_model

for name, fr in FRACS:
    m = int(round(n * fr))
    keep = sorted(int(x) for x in order[:m])       # prefix of fixed shuffle => nested sets
    sub = {i: full[keep[i]] for i in range(m)}
    d = f"{PRE}/CSL-Daily-{name}"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/train_info.npy", sub)
    for fn in ("dev_info.npy", "test_info.npy", "gloss_dict.npy"):
        shutil.copy2(f"{PRE}/CSL-Daily/{fn}", f"{d}/{fn}")
    # dataset-info config (CorrNet/configs)
    open(f"{CCFG}/CSL-Daily-{name}.yaml", "w").write(
        "dataset_root: ./dataset/CSL-Daily\n"
        f"dict_path: ./preprocess/CSL-Daily-{name}/gloss_dict.npy\n"
        "evaluation_dir: ./evaluation/slr_eval\n"
        "evaluation_prefix: CSL-Daily-groundtruth\n")
    # frozen model config (SSL_CSLR/configs)
    mc = base_model.replace("dataset: CSL-Daily", f"dataset: CSL-Daily-{name}")
    open(f"{MCFG}/signrep_frozen_{name}_csl.yaml", "w").write(mc)
    print(f"{name}: train m={m}  (frac {fr})  -> CSL-Daily-{name}")
print("done. full n =", n)
