#!/usr/bin/env python3
"""E6 statistics: frozen SignRep vs ResNet18 end-to-end on CSL-Daily at 15% and 20% labels.

20% labels (E1c vs E1d): both arms are new runs, seeds 0-4. Reports mean +- std (sample std,
    ddof 1) and an EXACT two-sided permutation test on the difference of means: all
    C(10,5) = 252 relabelings of the 10 seed results; p = share with |diff| >= observed |diff|.
    The smallest attainable p is 2/252 = 0.0079.
15% labels: seeds 0-2 are published only as mean +- std (n = 3, docs/published_reference.md "Published reference",
    parsed from that table). They are combined with the new seeds 3-4 (E1a, E1b) into 5-seed
    summary statistics:
        sum   = 3*m3 + x3 + x4
        sumsq = (3-1)*s3^2 + 3*m3^2 + x3^2 + x4^2
        mean5 = sum/5,  var5 = (sumsq - 5*mean5^2)/4
    assuming the published std is the sample std (ddof 1) and accepting the 2-decimal rounding
    of the published numbers. The arms are compared with Welch's t-test from these summary
    statistics (unequal variances, Welch-Satterthwaite df, two-sided). The per-seed values of
    seeds 0-2 are not available, so no permutation test is possible at 15%.
Both dev (best-dev epoch, `best_dev_wer`) and test (`test_wer`, the best-dev checkpoint) WER.

Runs are found by their metrics.json (kind "full_run", item "E1a seed 3", ...), never by
folder name, and checked for dataset, encoder, label fraction and seed. Exactly one finished
run per item and seed is required. Numbers come only from metrics.json and docs/published_reference.md.

Usage:
  python scripts/e6_stats.py                      # writes results/journal/E6_stats.md (never overwrites)
  python scripts/e6_stats.py --out PATH           # another output file (must not exist)
  python scripts/e6_stats.py --partial --out PATH # test mode: report missing runs instead of failing
  python scripts/e6_stats.py --self-test          # check the statistics code against scipy
  --results-root DIR                              # test only: read metrics.json from DIR/*/ instead
"""
import argparse, glob, itertools, json, math, os, re, sys
import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = {  # item -> (dataset, encoder in metrics.json, label_fraction, seeds)
    "E1a": ("CSL-Daily-p15", "SignRep (frozen, projected cache)", 0.15, (3, 4)),
    "E1b": ("CSL-Daily-p15", "ResNet18 (end-to-end)", 0.15, (3, 4)),
    "E1c": ("CSL-Daily-p20", "SignRep (frozen, projected cache)", 0.20, (0, 1, 2, 3, 4)),
    "E1d": ("CSL-Daily-p20", "ResNet18 (end-to-end)", 0.20, (0, 1, 2, 3, 4)),
}
PUBLISHED_ROWS = {"E1a": "frozen SignRep, 15%", "E1b": "ResNet18 end-to-end, 15%"}
METRICS = (("dev", "best_dev_wer"), ("test", "test_wer"))


# ---------------------------------------------------------------- statistics
def exact_permutation_test(a, b):
    """Two-sided exact permutation test on mean(a) - mean(b) over all relabelings."""
    pooled = np.asarray(list(a) + list(b), dtype=float)
    n, na = len(pooled), len(a)
    obs = np.mean(a) - np.mean(b)
    total = n_extreme = 0
    for idx in itertools.combinations(range(n), na):
        mask = np.zeros(n, bool)
        mask[list(idx)] = True
        d = pooled[mask].mean() - pooled[~mask].mean()
        total += 1
        n_extreme += abs(d) >= abs(obs) - 1e-9
    return obs, n_extreme / total, total


def combine_summary(n0, m0, s0, extra):
    """Pool a published (n0, mean, sample std) with extra raw values -> (n, mean, sample std)."""
    n = n0 + len(extra)
    s = n0 * m0 + sum(extra)
    ss = (n0 - 1) * s0 ** 2 + n0 * m0 ** 2 + sum(x * x for x in extra)
    mean = s / n
    var = (ss - n * mean ** 2) / (n - 1)
    return n, mean, math.sqrt(max(var, 0.0))


def welch_from_stats(m1, s1, n1, m2, s2, n2):
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    t = (m1 - m2) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    p = 2 * stats.t.sf(abs(t), df)
    p_scipy = stats.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False).pvalue
    assert abs(p - p_scipy) < 1e-12, (p, p_scipy)
    return t, df, p


def self_test():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(50, 1, 5), rng.normal(50.5, 1, 5)
        _, p, total = exact_permutation_test(a, b)
        ref = stats.permutation_test((a, b), lambda x, y: np.mean(x) - np.mean(y),
                                     permutation_type="independent", n_resamples=np.inf,
                                     alternative="two-sided").pvalue
        assert total == 252 and abs(p - ref) < 1e-9, (p, ref)
        x = rng.normal(49, 0.5, 5)
        n, m, s = combine_summary(3, x[:3].mean(), x[:3].std(ddof=1), list(x[3:]))
        assert n == 5 and abs(m - x.mean()) < 1e-9 and abs(s - x.std(ddof=1)) < 1e-9
        y = rng.normal(50, 0.8, 5)
        _, _, p_w = welch_from_stats(x.mean(), x.std(ddof=1), 5, y.mean(), y.std(ddof=1), 5)
        assert abs(p_w - stats.ttest_ind(x, y, equal_var=False).pvalue) < 1e-9
    print("self-test OK: exact permutation p == scipy permutation_test (20 cases, 252 relabelings), "
          "summary pooling == direct mean/std, Welch from stats == scipy ttest_ind(equal_var=False)")


# ---------------------------------------------------------------- inputs
def published():
    """Parse docs/published_reference.md's 'Published reference' table: row -> {'dev': (m, s), 'test': (m, s)}."""
    text = open(os.path.join(REPO, "docs", "published_reference.md"), encoding="utf-8").read()
    out = {}
    for item, row in PUBLISHED_ROWS.items():
        mt = re.search(rf"^\|\s*{re.escape(row)}\s*\|\s*([\d.]+)\s*\+-\s*([\d.]+)\s*\|"
                       rf"\s*([\d.]+)\s*\+-\s*([\d.]+)\s*\|", text, re.M)
        if not mt:
            sys.exit(f"ERROR: row '{row}' not found in docs/published_reference.md's published reference table")
        v = [float(g) for g in mt.groups()]
        out[item] = {"dev": (v[0], v[1]), "test": (v[2], v[3])}
    return out


def collect(root):
    """item -> seed -> (results_path, metrics) for every finished E1a-E1d run."""
    found, problems = {k: {} for k in ARMS}, []
    for p in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        m = json.load(open(p))
        it = re.match(r"^(E1[abcd]) seed (\d+)$", str(m.get("item") or ""))
        if m.get("kind") != "full_run" or not it:
            continue
        item, seed = it.group(1), int(it.group(2))
        ds, enc, frac, seeds = ARMS[item]
        rel = os.path.relpath(os.path.dirname(p), REPO)
        bad = [f"{k}={m.get(k)!r}" for k, want in (("dataset", ds), ("encoder", enc),
                                                    ("label_fraction", frac), ("seed", seed))
               if m.get(k) != want]
        if bad or seed not in seeds:
            problems.append(f"{rel}: '{m['item']}' inconsistent ({', '.join(bad) or 'unexpected seed'})")
            continue
        if any(m.get(k) is None for _, k in METRICS):
            problems.append(f"{rel}: missing WER in metrics.json")
            continue
        if seed in found[item]:
            problems.append(f"{rel}: second finished run for '{m['item']}' "
                            f"(first: {found[item][seed][0]})")
            continue
        found[item][seed] = (rel, m)
    missing = [f"{item} seed {s}" for item, (_, _, _, seeds) in ARMS.items()
               for s in seeds if s not in found[item]]
    return found, problems, missing


# ---------------------------------------------------------------- report
def fmt(m, s):
    return f"{m:.2f} +- {s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "journal", "E6_stats.md"))
    ap.add_argument("--partial", action="store_true", help="test mode: report missing runs, do not fail")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--results-root", default=os.path.join(REPO, "results", "journal"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")

    found, problems, missing = collect(a.results_root)
    if problems:
        sys.exit("ERROR: inconsistent runs:\n  " + "\n  ".join(problems))
    if missing and not a.partial:
        sys.exit("ERROR: missing finished runs: " + ", ".join(missing))
    pub = published()

    L = ["# E6: frozen SignRep vs ResNet18 end-to-end, CSL-Daily, 15% and 20% labels", "",
         "Generated by `scripts/e6_stats.py`. WER in %, lower is better. dev = best-dev epoch "
         "(`best_dev_wer`), test = that checkpoint (`test_wer`). Numbers from metrics.json "
         "(new runs) and docs/published_reference.md's published reference table (15%, seeds 0-2).", ""]
    if a.partial:
        L += [f"**PARTIAL (test mode): missing runs: {', '.join(missing) or 'none'}.**", ""]

    # ---- 20%
    L += ["## 20% labels (E1c vs E1d): all new runs, seeds 0-4", "",
          "Method: mean +- sample std (ddof 1), n = 5 per arm; exact two-sided permutation test on "
          "the difference of means over all C(10,5) = 252 relabelings (smallest attainable p = "
          "2/252 = 0.0079).", ""]
    have20 = {i: [found[i][s] for s in ARMS[i][3] if s in found[i]] for i in ("E1c", "E1d")}
    L += ["| arm | seed | results path | dev | test |", "|---|---|---|---|---|"]
    for i in ("E1c", "E1d"):
        for s in ARMS[i][3]:
            if s in found[i]:
                rel, m = found[i][s]
                L.append(f"| {i} | {s} | {rel} | {m['best_dev_wer']:.2f} | {m['test_wer']:.2f} |")
            else:
                L.append(f"| {i} | {s} | MISSING | | |")
    L.append("")
    if all(len(have20[i]) == 5 for i in have20):
        L += ["| split | SignRep frozen (n=5) | ResNet18 e2e (n=5) | diff (SignRep - ResNet18) | exact perm. p |",
              "|---|---|---|---|---|"]
        for split, key in METRICS:
            x = [m[key] for _, m in have20["E1c"]]
            y = [m[key] for _, m in have20["E1d"]]
            d, p, total = exact_permutation_test(x, y)
            assert total == 252
            L.append(f"| {split} | {fmt(np.mean(x), np.std(x, ddof=1))} | {fmt(np.mean(y), np.std(y, ddof=1))} "
                     f"| {d:+.2f} | {p:.4f} |")
    else:
        L.append("Not computed: 5 finished seeds per arm are required.")
    L.append("")

    # ---- 15%
    L += ["## 15% labels (E1a vs E1b): published seeds 0-2 + new seeds 3-4", "",
          "Method: the published mean +- std (n = 3, docs/published_reference.md) is pooled with the new seeds 3-4 "
          "into 5-seed summary statistics (sum = 3*m3 + x3 + x4; sumsq = 2*s3^2 + 3*m3^2 + x3^2 + "
          "x4^2; mean5 = sum/5; var5 = (sumsq - 5*mean5^2)/4), assuming the published std is the "
          "sample std (ddof 1) and accepting its 2-decimal rounding. The arms are compared with "
          "Welch's t-test computed from these summary statistics (unequal variances, "
          "Welch-Satterthwaite df, two-sided). Per-seed values of seeds 0-2 are not available, so "
          "no permutation test is possible here.", ""]
    L += ["| arm | seed | results path | dev | test |", "|---|---|---|---|---|"]
    for i in ("E1a", "E1b"):
        for s in ARMS[i][3]:
            if s in found[i]:
                rel, m = found[i][s]
                L.append(f"| {i} | {s} | {rel} | {m['best_dev_wer']:.2f} | {m['test_wer']:.2f} |")
            else:
                L.append(f"| {i} | {s} | MISSING | | |")
    L.append("")
    if all(len([s for s in ARMS[i][3] if s in found[i]]) == 2 for i in ("E1a", "E1b")):
        L += ["| split | arm | published n=3 | new seeds 3, 4 | pooled n=5 |", "|---|---|---|---|---|"]
        pooled = {}
        for split, key in METRICS:
            for i, name in (("E1a", "SignRep frozen"), ("E1b", "ResNet18 e2e")):
                m3, s3 = pub[i][split]
                new = [found[i][s][1][key] for s in ARMS[i][3]]
                n5, m5, s5 = combine_summary(3, m3, s3, new)
                pooled[(split, i)] = (n5, m5, s5)
                L.append(f"| {split} | {name} | {fmt(m3, s3)} | {', '.join(f'{v:.2f}' for v in new)} "
                         f"| {fmt(m5, s5)} |")
        L += ["", "| split | diff (SignRep - ResNet18) | Welch t | df | two-sided p |", "|---|---|---|---|---|"]
        for split, _ in METRICS:
            n1, m1, s1 = pooled[(split, "E1a")]
            n2, m2, s2 = pooled[(split, "E1b")]
            t, df, p = welch_from_stats(m1, s1, n1, m2, s2, n2)
            L.append(f"| {split} | {m1 - m2:+.2f} | {t:+.3f} | {df:.2f} | {p:.4f} |")
    else:
        L.append("Not computed: seeds 3 and 4 of both arms are required.")
    L.append("")

    text = "\n".join(L)
    with open(out, "x", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nwrote {os.path.relpath(out, REPO) if out.startswith(REPO) else out}")


if __name__ == "__main__":
    main()
