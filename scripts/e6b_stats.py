#!/usr/bin/env python3
"""E6b statistics: frozen SignRep vs ResNet18 end-to-end on PHOENIX-2014 at 5% labels (E5e vs E5f).

PRE-REGISTERED (2026-10-25, before any 5% run; EXTENSION_PLAN.md and STATUS.md E6b):
  - n = 5 seeds (0-4) per arm. Exact two-sided permutation test on the difference of means over all
    C(10,5) = 252 relabelings (scripts/e6_stats.py's tested function; smallest attainable p = 2/252 = 0.0079).
  - alpha = 0.05. PRIMARY split: dev (best-dev epoch, `best_dev_wer`), as the paper's label-fraction table is
    dev-only. Test (`test_wer`, the best-dev checkpoint) is reported as secondary.
  - Outcome on dev, fixed in advance:
      p < 0.05 and SignRep lower WER  -> "crossover exists on PHOENIX-2014 below 10%"
      p >= 0.05                       -> "parity at 5% (no significant difference)"
      p < 0.05 and ResNet18 lower WER -> "no crossover down to 5%; practical claim scoped to CSL-Daily"
    Reported in all three cases.
  - Frozen Kinetics-MAE (E5e) is reported descriptively only (mean +- std), not tested.

Runs are found by their metrics.json (kind "full_run", item "E5e SignRep 5% seed 3", ...), never by folder
name, and checked for dataset, encoder, label fraction and seed. Exactly one finished run per arm and seed.

Usage:
  python scripts/e6b_stats.py                      # writes results/journal/E6b_stats.md (never overwrites)
  python scripts/e6b_stats.py --out PATH           # another output file (must not exist)
  python scripts/e6b_stats.py --partial --out PATH # test mode: report missing runs instead of failing
  python scripts/e6b_stats.py --self-test          # E6's statistics self-test (exact permutation vs scipy)
  --results-root DIR                               # test only: read metrics.json from DIR/*/ instead
"""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("e6", f"{REPO}/scripts/e6_stats.py")
e6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e6)
SEEDS = (0, 1, 2, 3, 4)
ARMS = {  # arm key -> (item label prefix, encoder in metrics.json)
    "signrep": ("E5e SignRep 5%", "SignRep (frozen, projected cache)"),
    "kinetics": ("E5e Kinetics-MAE latent 5%", "Kinetics-MAE Hiera (frozen, latent cache)"),
    "resnet18": ("E5f ResNet18 e2e 5%", "ResNet18 (end-to-end)"),
}
DATASET, FRAC, ALPHA = "phoenix2014-p05", 0.05, 0.05
METRICS = (("dev", "best_dev_wer"), ("test", "test_wer"))


def collect(root):
    found, problems = {k: {} for k in ARMS}, []
    labels = {v[0]: k for k, v in ARMS.items()}
    for p in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        m = json.load(open(p))
        it = re.match(r"^(.*) seed (\d+)$", str(m.get("item") or ""))
        if m.get("kind") != "full_run" or not it or it.group(1) not in labels:
            continue
        arm, seed = labels[it.group(1)], int(it.group(2))
        rel = os.path.relpath(os.path.dirname(p), REPO)
        bad = [f"{k}={m.get(k)!r}" for k, want in (("dataset", DATASET), ("encoder", ARMS[arm][1]),
                                                    ("label_fraction", FRAC), ("seed", seed)) if m.get(k) != want]
        if bad or seed not in SEEDS:
            problems.append(f"{rel}: '{m['item']}' inconsistent ({', '.join(bad) or 'unexpected seed'})")
        elif any(m.get(k) is None for _, k in METRICS):
            problems.append(f"{rel}: missing WER in metrics.json")
        elif seed in found[arm]:
            problems.append(f"{rel}: second finished run for '{m['item']}' (first: {found[arm][seed][0]})")
        else:
            found[arm][seed] = (rel, m)
    missing = [f"{ARMS[a][0]} seed {s}" for a in ARMS for s in SEEDS if s not in found[a]]
    return found, problems, missing


def outcome(d, p):
    if p >= ALPHA:
        return "parity at 5% (no significant difference)"
    if d < 0:
        return "crossover exists on PHOENIX-2014 below 10% (SignRep frozen significantly better)"
    return "no crossover down to 5% (ResNet18 e2e significantly better); practical claim scoped to CSL-Daily"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "journal", "E6b_stats.md"))
    ap.add_argument("--partial", action="store_true", help="test mode: report missing runs, do not fail")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--results-root", default=os.path.join(REPO, "results", "journal"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.self_test:
        e6.self_test()
        return
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    found, problems, missing = collect(a.results_root)
    if problems:
        sys.exit("ERROR: inconsistent runs:\n  " + "\n  ".join(problems))
    if missing and not a.partial:
        sys.exit("ERROR: missing finished runs: " + ", ".join(missing))

    L = ["# E6b: frozen SignRep vs ResNet18 end-to-end, PHOENIX-2014, 5% labels (pre-registered)", "",
         "Generated by `scripts/e6b_stats.py`. WER in %, lower is better. dev = best-dev epoch (`best_dev_wer`), "
         "test = that checkpoint (`test_wer`). Numbers from metrics.json. phoenix2014-p05 = 284 of 5,671 train "
         "sentences (effective = file count), dev 540, test 629.", "",
         "Pre-registered (2026-10-25, before any 5% run): exact two-sided permutation test on the difference of "
         f"means, all C(10,5) = 252 relabelings (smallest attainable p = 2/252 = 0.0079), alpha = {ALPHA}, PRIMARY "
         "split dev, test secondary. Outcome rule on dev: p < 0.05 and SignRep lower -> crossover below 10%; "
         "p >= 0.05 -> parity at 5%; p < 0.05 and ResNet18 lower -> no crossover down to 5%, practical claim "
         "scoped to CSL-Daily. Kinetics-MAE frozen is descriptive only.", ""]
    if a.partial:
        L += [f"**PARTIAL (test mode): missing runs: {', '.join(missing) or 'none'}.**", ""]
    L += ["| arm | seed | results path | dev | test |", "|---|---|---|---|---|"]
    for arm in ARMS:
        for s in SEEDS:
            if s in found[arm]:
                rel, m = found[arm][s]
                L.append(f"| {ARMS[arm][0]} | {s} | {rel} | {m['best_dev_wer']:.2f} | {m['test_wer']:.2f} |")
            else:
                L.append(f"| {ARMS[arm][0]} | {s} | MISSING | | |")
    L += ["", "| arm | n | dev mean +- std | test mean +- std |", "|---|---|---|---|"]
    vals = {}
    for arm in ARMS:
        rows = [found[arm][s][1] for s in SEEDS if s in found[arm]]
        vals[arm] = {split: [m[k] for m in rows] for split, k in METRICS}
        cells = [e6.fmt(np.mean(v), np.std(v, ddof=1)) if len(v) > 1 else "n/a"
                 for v in (vals[arm]["dev"], vals[arm]["test"])]
        L.append(f"| {ARMS[arm][0]} | {len(rows)} | {cells[0]} | {cells[1]} |")
    L.append("")
    if len(vals["signrep"]["dev"]) == 5 and len(vals["resnet18"]["dev"]) == 5:
        L += ["| split | diff (SignRep - ResNet18) | exact perm. p | role |", "|---|---|---|---|"]
        res = {}
        for split, _ in METRICS:
            d, p, total = e6.exact_permutation_test(vals["signrep"][split], vals["resnet18"][split])
            assert total == 252
            res[split] = (d, p)
            L.append(f"| {split} | {d:+.2f} | {p:.4f} | {'PRIMARY' if split == 'dev' else 'secondary'} |")
        L += ["", f"**Pre-registered outcome (dev): {outcome(*res['dev'])}.**",
              f"Secondary (test), same rule, for reference only: {outcome(*res['test'])}."]
    else:
        L.append("Not computed: 5 finished seeds of SignRep frozen and of ResNet18 e2e are required.")
    L.append("")
    text = "\n".join(L)
    with open(out, "x", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nwrote {os.path.relpath(out, REPO) if out.startswith(REPO) else out}")


if __name__ == "__main__":
    main()
