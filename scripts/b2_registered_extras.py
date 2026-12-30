#!/usr/bin/env python3
"""Two reports the B2 registration asks for and no block record contains (prereg/b2_matched_settings_OSF.md). CPU only.

  perm   section 3: exact permutation tests over head-seed runs, 9 vs 6, Sign-Pose (pretraining seeds 0-2) against the
         original-settings pixel arms Kin-Pix and Sign-Pix (seeds 0-1). "Reported as robustness to head-seed noise only":
         no decision rule uses them, no category follows from them.
  loss   section 2: the training loss of Sign-Pose seed 2 over the first 50k clips against seeds 0-1 (descriptive).

Existing runs only. The runs are collected and validated, and the test computed, by the functions of scripts/b2_stats.py
(collect_orig, collect_b2, merged_pose) and scripts/e6_stats.py (exact_permutation_test, two-sided on |difference of means|).
Refuses to overwrite a record.

Usage: python scripts/b2_registered_extras.py --date 20261224 [--out-root results/journal] [--dry-run]
"""
import argparse, datetime, hashlib, json, math, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import b2_stats as b2  # noqa: E402

RES = os.path.join(REPO, "results", "journal")
B2_DATE = "20261130"
FIRST_CLIPS = 50_000
POSE_PRETRAIN = {0: "20261022_pretrain_pD_how2sign_regmean_3M_s0", 1: "20261023_pretrain_pD_how2sign_regmean_3M_s1",
                 2: "20261130_pretrain_pD_how2sign_regmean_3M_s2"}


def perm_9v6(root=RES, date=B2_DATE):
    """{dataset: {comparison: {split: {diff, p, n_extreme, relabelings, sizes, separation}}}}, input records."""
    e6 = b2._load("e6_stats")
    orig, out, inputs = b2.collect_orig(root), {}, []
    for ds in b2.DS:
        pose = b2.merged_pose(orig, b2.collect_b2(root, date, "pD", ds), ds)
        inputs += [r for h in pose.values() for r in h.values()]
        out[b2.LABEL[ds]] = {}
        for arm in ("pA", "pB"):
            pix = orig[(arm, ds)]
            inputs += [r for h in pix.values() for r in h.values()]
            res = {}
            for split in ("dev", "test"):
                a, b = b2.flat(pix, split), b2.flat(pose, split)
                assert (len(a), len(b)) == (6, 9), (len(a), len(b))
                d, p, n = e6.exact_permutation_test(a, b)
                assert n == math.comb(15, 6)
                sa, sb = b2.seed_means(b2.values(pix, split)), b2.seed_means(b2.values(pose, split))
                res[split] = {"pixel arm mean": round(float(b2.arm_mean(sa)), 4), "Sign-Pose mean": round(float(b2.arm_mean(sb)), 4),
                              "difference (pixel - pose)": round(float(d), 4), "relabelings at least as extreme": round(p * n),
                              "relabelings": n, "p": p,
                              "every Sign-Pose run below every pixel run": max(b) < min(a),
                              "every Sign-Pose pretraining-seed mean below every pixel one": b2.below_all(sb.values(), sa.values())}
            out[b2.LABEL[ds]][f"{b2.NAMES[arm]} vs Sign-Pose (6 vs 9)"] = res
    return out, inputs


def loss_first_clips(root=RES, upto=FIRST_CLIPS):
    """Mean logged training loss over the log points with clips <= upto, per Sign-Pose pretraining seed."""
    out = {}
    for ps, d in POSE_PRETRAIN.items():
        L = [json.loads(x) for x in open(os.path.join(root, d, "train", "train_log.jsonl")) if x.startswith('{"step"')]
        e = [x for x in L if x["clips"] <= upto]
        assert e and all(math.isfinite(x["loss"]) for x in e)
        out[ps] = {"run": f"results/journal/{d}", "log points": len(e), "first / last clips": [e[0]["clips"], e[-1]["clips"]],
                   "mean total loss": round(sum(x["loss"] for x in e) / len(e), 4),
                   "mean weighted pose loss": round(sum(x["l_recon_weighted"] for x in e) / len(e), 4)}
    assert len({(v["log points"], tuple(v["first / last clips"])) for v in out.values()}) == 1      # same log grid
    return out


def write(out_root, name, title, rule, payload, inputs):
    d = os.path.join(out_root, name)
    os.makedirs(d)                                      # fails if the record exists: never overwritten
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rec = {"written": now, "script": "scripts/b2_registered_extras.py", "script_sha256": sha, "git_head": head, "rule": rule,
           "result": payload, "input_runs": inputs}
    json.dump(rec, open(os.path.join(d, "record.json"), "w"), indent=1)
    with open(os.path.join(d, "record.md"), "w") as fh:
        fh.write(f"# {title}\n\nWritten {now} by scripts/b2_registered_extras.py (sha256 {sha}), repository HEAD {head}.\n{rule}\n\n"
                 "## Result\n\n```\n" + json.dumps(payload, indent=1) + "\n```\n\n## Input runs\n\n" + "\n".join(f"- {x}" for x in inputs) + "\n")
    print("wrote", os.path.relpath(d, REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--out-root", default=RES)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    p, recs = perm_9v6()
    l = loss_first_clips()
    print(json.dumps(p, indent=1)); print(json.dumps(l, indent=1))
    if a.dry_run:
        return
    runs = sorted({f"{r['run']} (dev {r['dev']}, test {r['test']})" for r in recs})
    write(a.out_root, f"{a.date}_b2_perm_9v6", "B2, registration section 3: 9 vs 6 permutation tests at the original settings",
          "Exact two-sided permutation test on the absolute difference of means over all C(15,6) = 5,005 relabelings. Robustness to "
          "head-seed noise only: no registered decision uses it, no significance level. Pose and pixel arms differ here in objective, "
          "mask ratio and batching together (original settings).", p, runs)
    write(a.out_root, f"{a.date}_b2_pose_seed2_loss_check", "B2, registration section 2: Sign-Pose seed 2, training loss over the first 50k clips",
          "Descriptive. Mean of the logged training loss (one point every 20 steps, 640 clips) over the points with clips <= 50,000.",
          {f"seed {k}": v for k, v in l.items()}, [v["run"] + "/train/train_log.jsonl" for v in l.values()])


if __name__ == "__main__":
    main()
