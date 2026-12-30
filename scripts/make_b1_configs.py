#!/usr/bin/env python3
"""B1 (prereg/b1_readout_and_controls.md section 2): frozen PHOENIX-2014 head configs for the four 500k checkpoints.

Copies of the Part C PHOENIX-2014 frozen-head configs configs/journal/partC_pD_3M_frozen_phoenix_s{0,1,2}.yaml (the
protocol of Table 3) with ONLY work_dir and feature_root changed to the B1 arm. Writes
configs/journal/b1_<arm>_500k_frozen_phoenix_s{0,1,2}.yaml (never overwrites).
"""
import os, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# B1 arm -> (checkpoint, cache name)
ARMS = {
    "p6a": ("checkpoints/partC/20261102_p6a_pB_mask08_pairs_500k_s0/clips_500000.pth", "partC_b1_p6a_500k_phoenix"),
    "pB": ("checkpoints/partC/20261020_pretrain_pB_how2sign_3M_s0/clips_500000.pth", "partC_b1_pB_500k_phoenix"),
    "pDdiag1": ("checkpoints/partC/20261021_diag1_pD_regmean_500k_s0/clips_500000.pth", "partC_b1_pDdiag1_500k_phoenix"),
    "p6b": ("checkpoints/partC/20261102_p6b_pD_poseonly_500k_s0/clips_500000.pth", "partC_b1_p6b_500k_phoenix"),
}


def make(arm, seed):
    src = os.path.join(REPO, f"configs/journal/partC_pD_3M_frozen_phoenix_s{seed}.yaml")
    dst = os.path.join(REPO, f"configs/journal/b1_{arm}_500k_frozen_phoenix_s{seed}.yaml")
    txt = open(src).read()
    out = []
    for line in txt.splitlines(keepends=True):
        if re.match(r"\s*work_dir:", line):
            assert "partC_pD_3M_frozen_phoenix" in line, line
            line = line.replace("partC_pD_3M_frozen_phoenix", f"b1_{arm}_500k_frozen_phoenix")
        elif re.match(r"\s*feature_root:", line):
            assert line.rstrip().endswith("data/partC_pD_3M_phoenix"), line
            line = line.replace("data/partC_pD_3M_phoenix", f"data/{ARMS[arm][1]}")
        out.append(line)
    out = "".join(out)
    assert sum(a != b for a, b in zip(txt.splitlines(), out.splitlines())) == 2, src
    return dst, out


def main():
    for arm in ARMS:
        for s in (0, 1, 2):
            dst, out = make(arm, s)
            if os.path.exists(dst):
                sys.exit(f"ERROR: {dst} exists")
            open(dst, "x").write(out)
            print(os.path.relpath(dst, REPO))


if __name__ == "__main__":
    main()
