#!/usr/bin/env python3
"""E7 statistics: SignRep 3-block fine-tuning vs ResNet18 end-to-end on PHOENIX-2014 at 5% and 10% labels.

PRE-REGISTERED (docs/E7_phoenix_ft_spec.md, 2026-10-30, before any full E7 run):
  - Per fraction, E7 fine-tuned SignRep (seeds 0-2) vs ResNet18 end-to-end at the same fraction
    (5%: E5f, seeds 0-4; 10%: E5b, seeds 0-2). Exact two-sided permutation test on the difference of means
    (scripts/e6_stats.py's function): 3 vs 5 = 56 relabelings, 3 vs 3 = 20 (smallest p 0.10: report separation).
  - PRIMARY split dev (`best_dev_wer`); test (`test_wer`, the best-dev checkpoint) secondary.
  - Outcome per fraction (dev):
      SignRep mean lower AND every SignRep seed below every ResNet18 seed  -> "fine-tuned SignRep better"
      ResNet18 mean lower AND every ResNet18 seed below every SignRep seed -> "end-to-end ResNet18 better"
      otherwise -> "no difference detected" (called parity only if the means are within 1.0 WER)
  - Descriptive: fine-tuned minus frozen SignRep (E5e 5%; E5/E5c 10%; 5 seeds each).
  - Plausibility STOP (any E7 run): best dev >= 95 or "loss is nan" in > 1% of training steps.

Runs are found by their metrics.json item ("E7 SignRep 3-block fine-tuning 5% seed 0", ...) and checked for
dataset, label fraction and seed. Exactly one finished run per arm, fraction and seed.

Usage: python scripts/e7_stats.py [--out PATH]     writes results/journal/E7_stats.md (never overwrites)
"""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("e6", f"{REPO}/scripts/e6_stats.py")
e6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e6)
FRACS = {"5%": ("phoenix2014-p05", 0.05), "10%": ("phoenix2014-p10", 0.1)}
# arm -> {fraction: (item prefix, seeds)}
ARMS = {
    "ft": {"5%": ("E7 SignRep 3-block fine-tuning 5%", (0, 1, 2)),
           "10%": ("E7 SignRep 3-block fine-tuning 10%", (0, 1, 2))},
    "resnet18": {"5%": ("E5f ResNet18 e2e 5%", (0, 1, 2, 3, 4)), "10%": ("E5b ResNet18 e2e 10%", (0, 1, 2))},
    "frozen": {"5%": ("E5e SignRep 5%", (0, 1, 2, 3, 4)), "10%": (("E5 SignRep 10%", "E5c SignRep 10%"), (0, 1, 2, 3, 4))},
}
NAMES = {"ft": "SignRep 3-block fine-tuned (E7)", "resnet18": "ResNet18 end-to-end (E5f/E5b)",
         "frozen": "SignRep frozen (E5e/E5+E5c)"}
METRICS = (("dev", "best_dev_wer"), ("test", "test_wer"))


def collect(root):
    want = {}
    for arm, fr in ARMS.items():
        for f, (pre, seeds) in fr.items():
            for p in (pre if isinstance(pre, tuple) else (pre,)):
                want[p] = (arm, f, seeds)
    found = {(a, f): {} for a in ARMS for f in FRACS}
    problems = []
    for p in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        m = json.load(open(p))
        it = re.match(r"^(.*) seed (\d+)$", str(m.get("item") or ""))
        if m.get("kind") != "full_run" or not it or it.group(1) not in want:
            continue
        arm, f, seeds = want[it.group(1)]
        seed, rel = int(it.group(2)), os.path.relpath(os.path.dirname(p), REPO)
        bad = [f"{k}={m.get(k)!r}" for k, v in (("dataset", FRACS[f][0]), ("label_fraction", FRACS[f][1]),
                                                 ("seed", seed)) if m.get(k) != v]
        if bad or seed not in seeds:
            problems.append(f"{rel}: '{m['item']}' inconsistent ({', '.join(bad) or 'unexpected seed'})")
        elif any(m.get(k) is None for _, k in METRICS):
            problems.append(f"{rel}: missing WER")
        elif seed in found[(arm, f)]:
            problems.append(f"{rel}: second finished run for '{m['item']}'")
        else:
            found[(arm, f)][seed] = (rel, m)
    missing = [f"{arm} {f} seed {s}" for arm, fr in ARMS.items() for f, (_, seeds) in fr.items()
               for s in seeds if s not in found[(arm, f)]]
    return found, problems, missing


def nan_share(rel):
    """'loss is nan' lines and training steps (batch 1: train videos per epoch x finished epochs) (E7 STOP check)."""
    if not os.path.exists(os.path.join(REPO, rel, "train.log")):        # training logs are not released: use the stored counts
        c = json.load(open(os.path.join(REPO, "results/journal/nan_counts.json")))[rel]
        return c["nan_lines"], c["training_steps"]
    txt = open(os.path.join(REPO, rel, "train.log"), errors="replace").read()
    per_epoch = {int(n) for n in re.findall(r"Batch\(\d+/(\d+)\) done", txt)}
    assert len(per_epoch) == 1, f"{rel}: batches per epoch not unique: {per_epoch}"
    return txt.count("loss is nan"), per_epoch.pop() * len(re.findall(r"Epoch \d+ costs", txt))


def outcome(a, b):
    """a = fine-tuned SignRep, b = ResNet18 (dev)."""
    if np.mean(a) < np.mean(b) and max(a) < min(b):
        return "fine-tuned SignRep better"
    if np.mean(b) < np.mean(a) and max(b) < min(a):
        return "end-to-end ResNet18 better"
    return "no difference detected" + (" (parity: means within 1.0 WER)" if abs(np.mean(a) - np.mean(b)) <= 1.0 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "journal", "E7_stats.md"))
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    found, problems, missing = collect(os.path.join(REPO, "results", "journal"))
    if problems or missing:
        sys.exit("ERROR:\n  " + "\n  ".join(problems + [f"missing: {m}" for m in missing]))

    L = ["# E7: SignRep 3-block fine-tuning vs ResNet18 end-to-end, PHOENIX-2014, 5% and 10% labels (pre-registered)", "",
         "Generated by `scripts/e7_stats.py`. WER in %, lower is better. dev = best-dev epoch (`best_dev_wer`), test = "
         "that checkpoint (`test_wer`). Numbers from metrics.json. phoenix2014-p05 / p10 = 284 / 567 of 5,671 train "
         "sentences, dev 540, test 629.", "",
         "Pre-registered (docs/E7_phoenix_ft_spec.md, 2026-10-30, before any full E7 run): per fraction, exact two-sided "
         "permutation test on the difference of means (3 vs 5 seeds: 56 relabelings; 3 vs 3: 20, smallest p 0.10), "
         "PRIMARY split dev. Outcome: a side is better if its mean is lower AND every one of its seeds is below every "
         "seed of the other side; otherwise no difference detected. Fine-tuned minus frozen SignRep is descriptive. "
         "Recipes differ by design: E7 = the conference 3-block SignRep recipe (30 epochs, lr 5e-5, not tuned for "
         "PHOENIX-2014); ResNet18 = CorrNet's official PHOENIX-2014 recipe (40 epochs, lr 1e-4).", "",
         "## Plausibility (STOP if best dev >= 95 or 'loss is nan' > 1% of training steps)", "",
         "| run | best dev | best epoch | nan lines / training steps | dev reproduced |", "|---|---|---|---|---|"]
    stop = False
    for f in FRACS:
        for s, (rel, m) in sorted(found[("ft", f)].items()):
            n, b = nan_share(rel)
            stop |= m["best_dev_wer"] >= 95 or (b and n / b > 0.01)
            L.append(f"| {rel} | {m['best_dev_wer']:.1f} | {m['best_epoch']} | {n} / {b} | {m.get('dev_reproduced')} |")
    L += ["", f"**Plausibility: {'STOP' if stop else 'PASS'}.**", ""]

    for f in FRACS:
        L += [f"## {f} labels", "", "| arm | seed | results path | dev | test |", "|---|---|---|---|---|"]
        vals = {}
        for arm in ARMS:
            rows = sorted(found[(arm, f)].items())
            for s, (rel, m) in rows:
                L.append(f"| {NAMES[arm]} | {s} | {rel} | {m['best_dev_wer']:.2f} | {m['test_wer']:.2f} |")
            vals[arm] = {sp: [m[k] for _, (_, m) in rows] for sp, k in METRICS}
        L += ["", "| arm | n | dev mean +- std | test mean +- std |", "|---|---|---|---|"]
        for arm in ARMS:
            L.append(f"| {NAMES[arm]} | {len(vals[arm]['dev'])} | "
                     f"{e6.fmt(np.mean(vals[arm]['dev']), np.std(vals[arm]['dev'], ddof=1))} | "
                     f"{e6.fmt(np.mean(vals[arm]['test']), np.std(vals[arm]['test'], ddof=1))} |")
        L += ["", "| split | diff (fine-tuned SignRep - ResNet18) | exact perm. p | relabelings | outcome rule | role |",
              "|---|---|---|---|---|---|"]
        res = {}
        for sp, _ in METRICS:
            d, p, total = e6.exact_permutation_test(vals["ft"][sp], vals["resnet18"][sp])
            res[sp] = outcome(vals["ft"][sp], vals["resnet18"][sp])
            L.append(f"| {sp} | {d:+.2f} | {p:.4f} | {total} | {res[sp]} | {'PRIMARY' if sp == 'dev' else 'secondary'} |")
        L += ["", f"**Pre-registered outcome at {f} (dev): {res['dev']}.** Test, same rule, for reference: {res['test']}.", "",
              "Descriptive, fine-tuned minus frozen SignRep (mean difference): " +
              ", ".join(f"{sp} {np.mean(vals['ft'][sp]) - np.mean(vals['frozen'][sp]):+.2f}" for sp, _ in METRICS) +
              f"; every fine-tuned seed below every frozen seed (dev): "
              f"{max(vals['ft']['dev']) < min(vals['frozen']['dev'])}.", ""]
    text = "\n".join(L)
    with open(out, "x", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"\nwrote {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
