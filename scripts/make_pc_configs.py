#!/usr/bin/env python3
"""Frozen-head configs of the size-matched 2x2 (option A, docs/PC_spec.md): byte copies of P-D's 12 configs
(configs/journal/partC_pD_*_3M_frozen_*; P-A's and P-B's differ from them only in work_dir and feature_root), with only
`pD` -> the arm in work_dir and feature_root (cache data/partC_<arm>[_ps1]_3M_{csl,phoenix}).
Arms: pC (P-C), pAprime (P-A'), pBprime (P-B'), pDprime (P-D'). Usage: make_pc_configs.py <arm> [<arm> ...]
Refuses to overwrite. Run with loop/run_experiment.sh (frozen-feature gate 12000 MiB), three head seeds in parallel.
--budget 1M (prereg section 9, pass-matched secondary): the 6 configs of P-D seed 0 with `partC_pD_3M_` -> `partC_<arm>_1M_`
in work_dir and feature_root (cache data/partC_<arm>_1M_{csl,phoenix}, the 1M checkpoint), for P-C and P-D' seed 0 only.
Usage: make_pc_configs.py --budget 1M pC pDprime"""
import glob, os, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ("pC", "pAprime", "pBprime", "pDprime")
arms, budget = sys.argv[1:], "3M"
if arms[:1] == ["--budget"]:
    budget, arms = (arms[1] if len(arms) > 1 else ""), arms[2:]
ok = {"3M": ARMS, "1M": ("pC", "pDprime")}.get(budget)
if not arms or ok is None or set(arms) - set(ok):
    sys.exit(f"usage: make_pc_configs.py [--budget 1M] <arm> ...  (arms: {', '.join(ARMS)}; 1M: pC, pDprime)")
if budget == "3M":
    srcs, old = sorted(glob.glob(os.path.join(REPO, "configs/journal/partC_pD_*3M_frozen_*_s[012].yaml"))), "partC_pD_"
    assert len(srcs) == 12, srcs
else:                                   # P-D seed 0 only (no _ps1 sources)
    srcs, old = sorted(glob.glob(os.path.join(REPO, "configs/journal/partC_pD_3M_frozen_*_s[012].yaml"))), "partC_pD_3M_"
    assert len(srcs) == 6, srcs
for arm in arms:
    rep = f"partC_{arm}_" if budget == "3M" else f"partC_{arm}_1M_"
    for src in srcs:
        dst = src.replace(old, rep)
        if os.path.exists(dst):
            sys.exit(f"ERROR: {dst} exists")
        txt = open(src).read()
        new = []
        for line in txt.splitlines(keepends=True):
            if re.match(r"\s*(work_dir|feature_root):", line):
                assert old in line, line
                line = line.replace(old, rep)
            new.append(line)
        out = "".join(new)
        assert len([1 for a, b in zip(txt.splitlines(), out.splitlines()) if a != b]) == 2, src
        open(dst, "x").write(out)
        print(os.path.relpath(dst, REPO))
