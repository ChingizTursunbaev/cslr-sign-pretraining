#!/usr/bin/env python3
"""E8 statistics: does the temporal-augmentation mismatch explain the PHOENIX-2014 result? (5% and 10% labels)

PRE-REGISTERED (docs/E8_phoenix_augmentation_spec.md, written before any E8 run):
  Test A, per fraction: E8a ResNet18 e2e WITHOUT temporal rescaling (5%: seeds 0-4; 10%: 0-2) vs frozen SignRep
          (E5e 5% seeds 0-4; E5 + E5c 10% seeds 0-4).
  Test B, per fraction: E8b frozen SignRep WITH feature-level resampling (5%: 0-4; 10%: 0-2) vs ResNet18 e2e WITH
          rescaling (E5f 5% seeds 0-4; E5b 10% seeds 0-2).
  Exact two-sided permutation test on the difference of means (scripts/e6_stats.py), dev PRIMARY, test secondary.
  Outcome per test and fraction (dev), as E7: a side is better if its mean is lower AND every one of its seeds is
  below every seed of the other side; otherwise "no difference detected".
  Graded joint reading per fraction (dev), in this order. Reference gap G0 = mean frozen SignRep - mean ResNet18 with
  rescaling (E5e/E5+E5c vs E5f/E5b); gap A = mean frozen SignRep - mean E8a; gap B = mean E8b - mean ResNet18 with
  rescaling (positive = ResNet18 ahead):
    1. "the PHOENIX-2014 result depends on temporal augmentation": gap A or gap B <= 0 (a comparison reverses), or
       gap A or gap B <= 0.5 x G0 (the gap shrinks by at least half);
    2. else "the augmentation mismatch does not explain the PHOENIX-2014 result": Tests A and B both "ResNet18 better";
    3. else "inconclusive at this n": no complete separation, but most of the gap intact.
  Within-arm effects (reported with exact permutation p, not part of the reading): E8a vs E5f/E5b (what rescaling
  gives ResNet18), E8b vs frozen SignRep (what resampling gives SignRep). Descriptive: E8a vs E7.
  Plausibility STOP (any E8 run): best dev >= 95, or 'loss is nan' in more than 1% of training steps.

Runs are found by metrics.json item ("E8a ResNet18 e2e no-rescale 5% seed 0", ...), checked for dataset, label
fraction and seed; exactly one finished run per arm, fraction and seed.
Usage: python scripts/e8_stats.py [--out PATH]     writes results/journal/E8_stats.md (never overwrites)
"""
import argparse, glob, importlib.util, json, os, re, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("e6", f"{REPO}/scripts/e6_stats.py")
e6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e6)
FRACS = {"5%": ("phoenix2014-p05", 0.05), "10%": ("phoenix2014-p10", 0.1)}
S5, S3 = (0, 1, 2, 3, 4), (0, 1, 2)
ARMS = {  # arm -> {fraction: (item prefix(es), seeds)}
    "e8a": {"5%": ("E8a ResNet18 e2e no-rescale 5%", S5), "10%": ("E8a ResNet18 e2e no-rescale 10%", S3)},
    "e8b": {"5%": ("E8b SignRep resampled 5%", S5), "10%": ("E8b SignRep resampled 10%", S3)},
    "resnet18": {"5%": ("E5f ResNet18 e2e 5%", S5), "10%": ("E5b ResNet18 e2e 10%", S3)},
    "frozen": {"5%": ("E5e SignRep 5%", S5), "10%": (("E5 SignRep 10%", "E5c SignRep 10%"), S5)},
    "ft": {"5%": ("E7 SignRep 3-block fine-tuning 5%", S3), "10%": ("E7 SignRep 3-block fine-tuning 10%", S3)},
}
NAMES = {"e8a": "ResNet18 e2e, no temporal rescaling (E8a)", "e8b": "SignRep frozen, feature resampling (E8b)",
         "resnet18": "ResNet18 e2e, temporal rescaling (E5f/E5b)", "frozen": "SignRep frozen (E5e/E5+E5c)",
         "ft": "SignRep 3-block fine-tuned (E7)"}
METRICS = (("dev", "best_dev_wer"), ("test", "test_wer"))


def collect(root):
    want = {}
    for arm, fr in ARMS.items():
        for f, (pre, seeds) in fr.items():
            for p in (pre if isinstance(pre, tuple) else (pre,)):
                want[p] = (arm, f, seeds)
    found, problems = {(a, f): {} for a in ARMS for f in FRACS}, []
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
    if not os.path.exists(os.path.join(REPO, rel, "train.log")):        # training logs are not released: use the stored counts
        c = json.load(open(os.path.join(REPO, "results/journal/nan_counts.json")))[rel]
        return c["nan_lines"], c["training_steps"]
    txt = open(os.path.join(REPO, rel, "train.log"), errors="replace").read()
    per_epoch = {int(n) for n in re.findall(r"Batch\(\d+/(\d+)\) done", txt)}
    assert len(per_epoch) == 1, f"{rel}: batches per epoch not unique: {per_epoch}"
    return txt.count("loss is nan"), per_epoch.pop() * len(re.findall(r"Epoch \d+ costs", txt))


def outcome(a, b, name_a, name_b):
    if np.mean(a) < np.mean(b) and max(a) < min(b):
        return f"{name_a} better"
    if np.mean(b) < np.mean(a) and max(b) < min(a):
        return f"{name_b} better"
    return "no difference detected"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "journal", "E8_stats.md"))
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    found, problems, missing = collect(os.path.join(REPO, "results", "journal"))
    if problems or missing:
        sys.exit("ERROR:\n  " + "\n  ".join(problems + [f"missing: {m}" for m in missing]))

    L = ["# E8: temporal augmentation on PHOENIX-2014, 5% and 10% labels (pre-registered)", "",
         "Generated by `scripts/e8_stats.py`; rule in docs/E8_phoenix_augmentation_spec.md (written before any E8 run). "
         "WER in %, lower is better; dev = best-dev epoch, test = that checkpoint; numbers from metrics.json. "
         "Exact two-sided permutation tests (scripts/e6_stats.py), dev PRIMARY.", "",
         "## Plausibility (STOP if best dev >= 95 or 'loss is nan' > 1% of training steps)", "",
         "| run | best dev | best epoch | nan lines / training steps | dev reproduced |", "|---|---|---|---|---|"]
    stop = False
    for arm in ("e8a", "e8b"):
        for f in FRACS:
            for s, (rel, m) in sorted(found[(arm, f)].items()):
                n, b = nan_share(rel)
                stop |= m["best_dev_wer"] >= 95 or (b and n / b > 0.01)
                L.append(f"| {rel} | {m['best_dev_wer']:.1f} | {m['best_epoch']} | {n} / {b} | {m.get('dev_reproduced')} |")
    L += ["", f"**Plausibility: {'STOP' if stop else 'PASS'}.**", ""]

    for f in FRACS:
        vals = {arm: {sp: [m[k] for _, (_, m) in sorted(found[(arm, f)].items())] for sp, k in METRICS} for arm in ARMS}
        L += [f"## {f} labels", "", "| arm | n | dev mean +- std | test mean +- std | dev per seed |", "|---|---|---|---|---|"]
        for arm in ARMS:
            v = vals[arm]
            L.append(f"| {NAMES[arm]} | {len(v['dev'])} | {e6.fmt(np.mean(v['dev']), np.std(v['dev'], ddof=1))} | "
                     f"{e6.fmt(np.mean(v['test']), np.std(v['test'], ddof=1))} | "
                     f"{', '.join(f'{x:.1f}' for x in v['dev'])} |")
        L += ["", "| test | split | diff | exact perm. p | relabelings | outcome rule | role |", "|---|---|---|---|---|---|---|"]
        res = {}
        for tag, x, y, nx, ny in (("A", "e8a", "frozen", "ResNet18 (no rescaling)", "frozen SignRep"),
                                  ("B", "e8b", "resnet18", "SignRep (resampled)", "ResNet18 (rescaling)")):
            for sp, _ in METRICS:
                d, p, total = e6.exact_permutation_test(vals[x][sp], vals[y][sp])
                o = outcome(vals[x][sp], vals[y][sp], nx, ny)
                res[(tag, sp)] = o
                L.append(f"| {tag}: {NAMES[x]} - {NAMES[y]} | {sp} | {d:+.2f} | {p:.4f} | {total} | {o} | "
                         f"{'PRIMARY' if sp == 'dev' else 'secondary'} |")
        m = {arm: np.mean(vals[arm]["dev"]) for arm in ARMS}
        g0, ga, gb = m["frozen"] - m["resnet18"], m["frozen"] - m["e8a"], m["e8b"] - m["resnet18"]
        resnet_wins = res[("A", "dev")] == "ResNet18 (no rescaling) better" and res[("B", "dev")] == "ResNet18 (rescaling) better"
        if min(ga, gb) <= 0 or min(ga, gb) <= 0.5 * g0:
            joint = "the PHOENIX-2014 result depends on temporal augmentation"
        elif resnet_wins:
            joint = "the augmentation mismatch does not explain the PHOENIX-2014 result"
        else:
            joint = "inconclusive at this n (no complete separation, most of the gap intact)"
        L += ["", f"Gaps (dev, positive = ResNet18 ahead): reference G0 {g0:+.2f}; A (frozen SignRep - E8a) {ga:+.2f} "
              f"= {ga / g0:.2f} x G0; B (E8b - ResNet18 with rescaling) {gb:+.2f} = {gb / g0:.2f} x G0.",
              f"**Test A ({f}, dev): {res[('A', 'dev')]}. Test B ({f}, dev): {res[('B', 'dev')]}.**",
              f"**Pre-registered joint reading at {f}: {joint}.**", "",
              "| within-arm effect | split | diff | exact perm. p | relabelings |", "|---|---|---|---|---|"]
        for lab, x, y in (("E8a - E5f/E5b: ResNet18 without minus with rescaling", "e8a", "resnet18"),
                          ("E8b - E5e/E5+E5c: SignRep with minus without resampling", "e8b", "frozen")):
            for sp, _ in METRICS:
                d, p, total = e6.exact_permutation_test(vals[x][sp], vals[y][sp])
                L.append(f"| {lab} | {sp} | {d:+.2f} | {p:.4f} | {total} |")
        L += ["", "Descriptive: E8a - E7 (no-rescaling ResNet18 minus 3-block fine-tuned SignRep), dev / test: " +
              " / ".join(f"{np.mean(vals['e8a'][sp]) - np.mean(vals['ft'][sp]):+.2f}" for sp, _ in METRICS), ""]
    text = "\n".join(L)
    with open(out, "x", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"\nwrote {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
