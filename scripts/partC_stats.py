#!/usr/bin/env python3
"""Part C statistics: frozen WER of the continued-pretraining arms (P-A, P-B, P-D), CSL-Daily and PHOENIX-2014.

POST HOC (chosen 2026-10-28, AFTER every Part C result was known; unlike E6/E6b this is NOT pre-registered):
  - Exact two-sided permutation test on the difference of means (scripts/e6_stats.py's tested function), dev primary
    (best-dev epoch, `best_dev_wer`), test (`test_wer` of that checkpoint) secondary. alpha = 0.05.
  - PRIMARY comparison: P-D vs P-B on CSL-Daily (same corpus, budget and recipe; only the objective differs), over all
    runs of both pretraining seeds (2 pretraining seeds x 3 head seeds = 6 runs per arm, C(12,6) = 924 relabelings).
  - The runs are NESTED: head seeds within a pretraining seed are not independent draws of the pretraining. So the
    file also reports (a) a permutation stratified by pretraining seed (labels permuted only within each pretraining
    seed, 20 x 20 = 400 relabelings) and (b) the test on pretraining-seed means (2 vs 2, 6 relabelings, smallest
    attainable p = 1/3: a test at the pretraining level cannot reach 0.05 with two pretraining seeds).
  - Secondary: P-D vs P-A and P-B vs P-A (CSL-Daily), and all three pairs on PHOENIX-2014. Holm over every dev test.
  - Effect vs pretraining variance: each gap is divided by the largest pretraining-seed difference seen in any arm.

Runs are found by folder name results/journal/<YYYYMMDD>_partC_<arm>[_ps1]_3M_frozen_<csl|phoenix>_s<head seed>
and checked in metrics.json (kind full_run, dataset, seed == head seed, encoder names the arm's cache). Exactly one
finished run per arm, pretraining seed, dataset and head seed. Pretraining seed 1 on PHOENIX-2014 (STATUS_partC.md
P5b) is used automatically once it exists.

Usage:
  python scripts/partC_stats.py                # writes results/journal/partC_stats.md (never overwrites)
  python scripts/partC_stats.py --out PATH     # another output file (must not exist)
"""
import argparse, glob, importlib.util, itertools, json, os, re, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("e6", f"{REPO}/scripts/e6_stats.py")
e6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e6)
DATASETS = {"csl": ("CSL-Daily", "CSL-Daily"), "phoenix": ("phoenix2014", "PHOENIX-2014")}  # key -> (metrics, label)
ARMS = {"pA": "P-A (Kinetics, pixel MAE)", "pB": "P-B (How2Sign, pixel MAE)", "pD": "P-D (How2Sign, SignRep objective)"}
HEAD_SEEDS = (0, 1, 2)
ALPHA = 0.05
METRICS = (("dev", "best_dev_wer"), ("test", "test_wer"))
DIR_RE = re.compile(r"^\d{8}_partC_(pA|pB|pD)(_ps1)?_3M_frozen_(csl|phoenix)_s(\d)$")


def collect(root):
    runs, problems = {}, []        # (dataset, arm, pretraining seed) -> {head seed: (rel, metrics)}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        m_dir = DIR_RE.match(os.path.basename(d))
        if not m_dir or not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        arm, ps, ds, hs = m_dir.group(1), 1 if m_dir.group(2) else 0, m_dir.group(3), int(m_dir.group(4))
        m = json.load(open(os.path.join(d, "metrics.json")))
        rel = os.path.relpath(d, REPO)
        cache = f"partC_{arm}{'_ps1' if ps else ''}_3M"
        bad = [f"{k}={m.get(k)!r}" for k, ok in (("kind", m.get("kind") == "full_run"),
                                                 ("dataset", m.get("dataset") == DATASETS[ds][0]),
                                                 ("seed", m.get("seed") == hs),
                                                 ("encoder", str(m.get("encoder", "")).startswith(cache + "_") or
                                                  str(m.get("encoder", "")).startswith(cache + " ")))
               if not ok]
        key = (ds, arm, ps)
        if bad or hs not in HEAD_SEEDS:
            problems.append(f"{rel}: inconsistent ({', '.join(bad) or 'unexpected head seed'})")
        elif any(m.get(k) is None for _, k in METRICS):
            problems.append(f"{rel}: missing WER in metrics.json")
        elif hs in runs.setdefault(key, {}):
            problems.append(f"{rel}: second finished run (first: {runs[key][hs][0]})")
        else:
            runs[key][hs] = (rel, m)
    for key, v in runs.items():
        if sorted(v) != list(HEAD_SEEDS):
            problems.append(f"{key}: head seeds {sorted(v)}, expected {list(HEAD_SEEDS)}")
    return runs, problems


def stratified_test(groups_a, groups_b):
    """Two-sided exact permutation, labels permuted only within each stratum; statistic = mean of stratum diffs."""
    per = []
    for a, b in zip(groups_a, groups_b):
        pooled, na = np.asarray(list(a) + list(b), float), len(a)
        ds = []
        for idx in itertools.combinations(range(len(pooled)), na):
            mask = np.zeros(len(pooled), bool); mask[list(idx)] = True
            ds.append(pooled[mask].mean() - pooled[~mask].mean())
        per.append(ds)
    obs = np.mean([np.mean(a) - np.mean(b) for a, b in zip(groups_a, groups_b)])
    total = n_ext = 0
    for combo in itertools.product(*per):
        total += 1
        n_ext += abs(np.mean(combo)) >= abs(obs) - 1e-9
    return obs, n_ext / total, total


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "journal", "partC_stats.md"))
    ap.add_argument("--results-root", default=os.path.join(REPO, "results", "journal"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    runs, problems = collect(a.results_root)
    if problems:
        sys.exit("ERROR: inconsistent runs:\n  " + "\n  ".join(problems))

    def vals(ds, arm, split, ps=None):
        k = dict(METRICS)[split]
        pss = sorted(p for (d, r, p) in runs if d == ds and r == arm) if ps is None else [ps]
        return [runs[(ds, arm, p)][h][1][k] for p in pss for h in HEAD_SEEDS]

    def pss(ds, arm):
        return sorted(p for (d, r, p) in runs if d == ds and r == arm)

    L = ["# Part C statistics: frozen WER of the continued-pretraining arms (post hoc)", "",
         "Generated by `scripts/partC_stats.py`. WER in %, lower is better. dev = best-dev epoch (`best_dev_wer`), test = "
         "that checkpoint (`test_wer`). Numbers from metrics.json. **Post hoc**: the tests were chosen on 2026-10-28, "
         "after every Part C result was known; they are not pre-registered (unlike E6/E6b).", "",
         "Exact two-sided permutation tests on the difference of means (scripts/e6_stats.py), dev primary, alpha 0.05. "
         "PRIMARY comparison: P-D vs P-B on CSL-Daily over all runs (only the objective differs). The runs are nested "
         "(3 head seeds within each pretraining seed), so pooled-run p-values measure head-seed noise, not "
         "pretraining noise; the stratified test and the test on pretraining-seed means are reported beside it.", "",
         "## Runs", "", "| dataset | arm | pretraining seed | head seed | results path | dev | test |",
         "|---|---|---|---|---|---|---|"]
    for key in sorted(runs):
        for h in HEAD_SEEDS:
            rel, m = runs[key][h]
            L.append(f"| {DATASETS[key[0]][1]} | {ARMS[key[1]]} | {key[2]} | {h} | {rel} | "
                     f"{m['best_dev_wer']:.2f} | {m['test_wer']:.2f} |")
    L += ["", "| dataset | arm | pretraining seed | dev mean +- std | test mean +- std |", "|---|---|---|---|---|"]
    for key in sorted(runs):
        c = [e6.fmt(np.mean(v), np.std(v, ddof=1)) for v in (vals(key[0], key[1], s, key[2]) for s in ("dev", "test"))]
        L.append(f"| {DATASETS[key[0]][1]} | {ARMS[key[1]]} | {key[2]} | {c[0]} | {c[1]} |")

    # largest pretraining-seed difference (dev) over arms with two pretraining seeds, per dataset
    spread = {}
    for ds in DATASETS:
        diffs = [abs(np.mean(vals(ds, arm, "dev", 1)) - np.mean(vals(ds, arm, "dev", 0)))
                 for arm in ARMS if pss(ds, arm) == [0, 1]]
        spread[ds] = max(diffs) if diffs else None

    L += ["", "## Tests", "",
          "| dataset | comparison | runs | split | diff (first - second) | exact perm. p | relabelings | "
          "smallest attainable p (2/relabelings for equal sizes, else 1/relabelings) | separated | gap / max pretraining-seed diff | role |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    dev_tests = []
    pairs = (("pD", "pB"), ("pD", "pA"), ("pB", "pA"))
    for ds in DATASETS:
        for x, y in pairs:
            if not pss(ds, x) or not pss(ds, y):
                continue
            for split, _ in METRICS:
                va, vb = vals(ds, x, split), vals(ds, y, split)
                d, p, total = e6.exact_permutation_test(va, vb)
                sep = "yes" if max(va) < min(vb) or min(va) > max(vb) else "no"
                ratio = f"{abs(d) / spread[ds]:.1f}x" if split == "dev" and spread[ds] else ""
                primary = ds == "csl" and (x, y) == ("pD", "pB") and split == "dev"
                role = "PRIMARY" if primary else "secondary"
                name = f"{ARMS[x].split(' ')[0]} vs {ARMS[y].split(' ')[0]}"
                L.append(f"| {DATASETS[ds][1]} | {name} | {len(va)} vs {len(vb)} | {split} | {d:+.2f} | {p:.4f} | "
                         f"{total} | {(2 if len(va) == len(vb) else 1) / total:.4f} | {sep} | {ratio} | {role} |")
                if split == "dev":
                    dev_tests.append((f"{DATASETS[ds][1]} {name}", p))
    L += ["", "Holm-adjusted dev p over all dev tests above:", "", "| test | p | Holm p |", "|---|---|---|"]
    for (name, p), h in zip(dev_tests, holm([p for _, p in dev_tests])):
        L.append(f"| {name} | {p:.4f} | {h:.4f} |")

    L += ["", "## Nesting: PRIMARY comparison by pretraining seed", ""]
    if pss("csl", "pD") == [0, 1] and pss("csl", "pB") == [0, 1]:
        L += ["| split | stratified diff | stratified p (within pretraining seed) | relabelings | "
              "pretraining-seed means diff | p on 2 vs 2 means | relabelings |", "|---|---|---|---|---|---|---|"]
        for split, _ in METRICS:
            ga = [vals("csl", "pD", split, s) for s in (0, 1)]
            gb = [vals("csl", "pB", split, s) for s in (0, 1)]
            d1, p1, t1 = stratified_test(ga, gb)
            d2, p2, t2 = e6.exact_permutation_test([np.mean(g) for g in ga], [np.mean(g) for g in gb])
            L.append(f"| {split} | {d1:+.2f} | {p1:.4f} | {t1} | {d2:+.2f} | {p2:.4f} | {t2} |")
        L += ["", "With two pretraining seeds per arm the test on pretraining-seed means has 6 relabelings and cannot go "
              "below p = 1/3, whatever the data. It is shown to make the limit explicit, not as evidence either way."]
    else:
        L.append("Not computed: both pretraining seeds of P-D and P-B on CSL-Daily are required.")
    L.append("")
    text = "\n".join(L)
    with open(out, "x", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nwrote {os.path.relpath(out, REPO) if out.startswith(REPO) else out}")


if __name__ == "__main__":
    main()
