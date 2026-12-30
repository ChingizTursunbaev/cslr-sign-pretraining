#!/usr/bin/env python3
"""C1 compute table: GPU-hours from the C1 timing points (scripts/c1_timing.sh -> results/journal/*_c1_*/timing.json),
WER from the multi-seed runs. Writes results/journal/C1_compute.md (never overwrites).

GPU-hours per run (one A100, one job at a time, exclusive = no foreign process seen on GPU 0, 10 s sampling):
  full schedule  = epoch0_s + (num_epoch - 1) x epoch_s_mean, num_epoch = 40 (both arms' recipe)
  to best dev    = epoch0_s + mean_best_epoch x epoch_s_mean, only where the best epochs of the multi-seed runs are in
                   this workspace (results/journal/summary.csv: 15% E1a/E1b seeds 3-4, 20% E1c/E1d seeds 0-4, 100% E0
                   seed 0 for frozen SignRep). The published runs (10/25/50/100%) were trained elsewhere; their best
                   epochs are not here, so for them only the full schedule is given.
  extraction     = CSL-Daily windows (train+dev+test, max(num_frames,16)-15 each) / measured windows per s (wall).
  pretraining    = 3,000,000 clips / measured steady-state clips per s.
Epoch times include the per-epoch dev evaluation and checkpoint saving, as in the real runs.

Usage: c1_summary.py [--out PATH] [--partial] [--include-smoke]   (--partial/--include-smoke: test only)
"""
import argparse, csv, glob, json, os, statistics as st, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRACS = ["10", "15", "20", "25", "50", "100"]
EPOCHS = 40
# CSL-Daily dev WER (mean over seeds). Published = camera-ready Table "dataeff" (3 seeds); 15% pooled n=5 from
# results/journal/E6_stats.md; 20% n=5 from E1c/E1d metrics.json (paper/journal/RESULTS_INDEX.md Table A1).
WER = {"frozen_signrep": {"10": (54.9, "published"), "15": (49.56, "pooled n=5"), "20": (46.40, "E1c n=5"),
                          "25": (43.7, "published"), "50": (38.6, "published"), "100": (34.8, "published")},
       "e2e_resnet18": {"10": (58.0, "published"), "15": (50.02, "pooled n=5"), "20": (45.96, "E1d n=5"),
                        "25": (42.8, "published"), "50": (35.6, "published"), "100": (29.8, "published")},
       "frozen_kinetics": {"10": (78.7, "published"), "100": (50.4, "published")}}
# summary.csv items whose best epochs belong to a point (arm, fraction)
BEST_ITEMS = {("frozen_signrep", "15"): "E1a", ("frozen_signrep", "20"): "E1c", ("frozen_signrep", "100"): "E0",
              ("e2e_resnet18", "15"): "E1b", ("e2e_resnet18", "20"): "E1d"}
PAPER_A40 = {"10": (0.56, 3.14), "25": (0.85, 9.20), "50": (0.92, 16.3), "100": (4.25, 21.6)}   # camera-ready tab:compute


def load_points(root, include_smoke):
    pts = {}
    for f in sorted(glob.glob(os.path.join(root, "*_c1_*", "timing.json"))):
        t = json.load(open(f))
        if t["smoke"] and not include_smoke:
            continue
        t["dir"] = os.path.relpath(os.path.dirname(f), REPO)
        pts[t["point"]] = t                       # sorted by folder name: the latest date wins
    return pts


def best_epochs():
    out = {}
    rows = list(csv.DictReader(open(os.path.join(REPO, "results/journal/summary.csv"))))
    for key, item in BEST_ITEMS.items():
        frac = 1.0 if key[1] == "100" else int(key[1]) / 100
        b = [int(r["best_epoch"]) for r in rows if r["item"].split()[0] == item
             and r["dataset"].startswith("CSL-Daily") and abs(float(r["label_fraction"]) - frac) < 1e-9]
        if b:
            out[key] = b
    return out


def csl_windows():
    n = 0
    for sp in ("train", "dev", "test"):
        d = np.load(os.path.join(REPO, "CorrNet/preprocess/CSL-Daily", f"{sp}_info.npy"), allow_pickle=True).item()
        n += sum(max(int(d[k]["num_frames"]), 16) - 15 for k in d if isinstance(k, int))
    return n


def h(x):
    return "n/a" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results/journal/C1_compute.md"))
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--results-root", default=os.path.join(REPO, "results/journal"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; never overwritten")
    pts = load_points(a.results_root, a.include_smoke)
    want = [f"{arm}_p{f}" for arm in ("frozen_signrep", "e2e_resnet18") for f in FRACS] + \
           ["frozen_kinetics_p10", "frozen_kinetics_p100", "extract_signrep", "extract_fast",
            "pretrain_pixel_kinetics", "pretrain_pixel_how2sign", "pretrain_signrep_how2sign"]
    missing = [p for p in want if p not in pts]
    if missing and not a.partial:
        sys.exit("ERROR: missing timing points: " + ", ".join(missing))
    bad = [p for p, t in pts.items() if not t["exclusive"] and not t["smoke"]]
    if bad and not a.partial:
        sys.exit("ERROR: not exclusive (foreign process on GPU 0): " + ", ".join(bad))
    be = best_epochs()

    def run_cost(p, best=None):
        t = pts.get(p)
        if not t:
            return None, None
        full = (t["epoch0_s"] + (EPOCHS - 1) * t["epoch_s_mean"]) / 3600
        tb = None if best is None else (t["epoch0_s"] + best * t["epoch_s_mean"]) / 3600
        return full, tb

    L = ["# C1: compute benchmark (CSL-Daily), unshared timing runs", "",
         "Generated by `scripts/c1_summary.py` from `results/journal/*_c1_*/timing.json` (scripts/c1_timing.sh). "
         "One A100 80GB (GPU 0), one job at a time; WER from the multi-seed runs, not from these timing runs. "
         "Epoch time includes the per-epoch dev evaluation and checkpoint saving.", ""]
    if missing or bad or a.include_smoke:
        L += [f"**TEST/PARTIAL: missing {missing or 'none'}; not exclusive {bad or 'none'}; smoke included: "
              f"{a.include_smoke}.**", ""]
    L += ["## Per-run training cost (GPU-h)", "",
          "| Labels | SignRep frozen: s/epoch | full 40 ep | to best dev | dev WER | ResNet18 e2e: s/epoch | full 40 ep "
          "| to best dev | dev WER | cost ratio (full) |", "|---|---|---|---|---|---|---|---|---|---|"]
    full = {}
    for f in FRACS:
        cells = []
        for arm in ("frozen_signrep", "e2e_resnet18"):
            b = be.get((arm, f))
            fc, tb = run_cost(f"{arm}_p{f}", None if b is None else st.mean(b))
            full[(arm, f)] = fc
            t = pts.get(f"{arm}_p{f}")
            w = WER[arm][f]
            cells += [f"{t['epoch_s_mean']:.0f}" if t else "n/a", h(fc),
                      h(tb) + (f" (best ep {st.mean(b):.1f}, n={len(b)})" if b else ""), f"{w[0]} ({w[1]})"]
        r = full[("e2e_resnet18", f)] / full[("frozen_signrep", f)] if full[("frozen_signrep", f)] and full[("e2e_resnet18", f)] else None
        L.append(f"| {f}% | " + " | ".join(cells) + f" | {'n/a' if r is None else f'{r:.1f}x'} |")
    L += ["", "Frozen Kinetics-MAE head (same CorrNet head, latent cache): " + "; ".join(
        f"{f}%: {pts[f'frozen_kinetics_p{f}']['epoch_s_mean']:.0f} s/epoch, full {h(run_cost(f'frozen_kinetics_p{f}')[0])} GPU-h"
        for f in ("10", "100") if f"frozen_kinetics_p{f}" in pts) + ".", ""]
    L += ["Split of an epoch (s): train / dev+save:"]
    for p in sorted(pts):
        t = pts[p]
        if t["kind"] in ("frozen", "e2e"):
            L.append(f"- {p}: {t['train_s_mean']:.0f} / {t['dev_and_save_s_mean']:.0f} (epochs {t['epochs_timed']}, "
                     f"workers {t['num_worker']}, host CPU idle {'n/a' if t['host_cpu_idle_mean_pct'] is None else format(t['host_cpu_idle_mean_pct'], '.0f') + '%'}, {t['dir']})")
    W = csl_windows()
    L += ["", "## One-time feature extraction (CSL-Daily, train+dev+test)", "",
          f"CSL-Daily windows (16 frames, stride 1): {W:,}.", "",
          "| Extractor | processes | windows/s | load / forward share | GPU-h for CSL-Daily | folder |", "|---|---|---|---|---|---|"]
    ext = {}
    for p, name in (("extract_signrep", "SignRep extractor (built data/signrep_features)"),
                    ("extract_fast", "Part C extractor, GPU windowing, 2 shards")):
        t = pts.get(p)
        if t:
            ext[p] = W / t["windows_per_s_wall"] / 3600
            L.append(f"| {name} | {t['shards']} | {t['windows_per_s_wall']:.1f} | {t['load_frac']:.2f} / "
                     f"{t['forward_frac']:.2f} | {ext[p]:.2f} | {t['dir']} |")
    pd = json.load(open(os.path.join(REPO, "results/journal/20261026_extract_pB_ps1_3M_csl/metrics.json")))
    L += ["", f"Cross-check: full P3d CSL-Daily extraction with the Part C extractor, unshared by 300 s sampling: "
          f"gpu_hours {pd.get('gpu_hours')} (results/journal/20261026_extract_pB_ps1_3M_csl/metrics.json)."]
    if "extract_signrep" in ext:
        L += ["", "Break-even (frozen pipeline incl. SignRep extraction vs e2e, full schedules): extraction / (e2e - frozen) "
              "runs: " + "; ".join(f"{f}%: {ext['extract_signrep'] / (full[('e2e_resnet18', f)] - full[('frozen_signrep', f)]):.1f}"
                                   for f in FRACS if full[("e2e_resnet18", f)] and full[("frozen_signrep", f)]
                                   and full[("e2e_resnet18", f)] > full[("frozen_signrep", f)]) + "."]
    L += ["", "## Continued pretraining (Part C), cost of the 3M-clip budget", "",
          "| Run | corpus | objective | clips/s | data wait (median) | GPU-h per 3M clips | folder |", "|---|---|---|---|---|---|---|"]
    pre = {}
    for p in ("pretrain_pixel_kinetics", "pretrain_pixel_how2sign", "pretrain_signrep_how2sign"):
        t = pts.get(p)
        if t:
            pre[p] = 3e6 / t["clips_per_s"] / 3600
            obj = t["objective"] + (f" ({t['reg_norm']})" if t["objective"] == "signrep" else "")
            L.append(f"| {p} | {t['corpus']} | {obj} | {t['clips_per_s']:.1f} | {t['data_wait_frac_median']:.2f} | "
                     f"{pre[p]:.1f} | {t['dir']} |")
    if "pretrain_pixel_how2sign" in pre and "pretrain_signrep_how2sign" in pre:
        L.append(f"\nSignRep objective / pixel MAE on How2Sign, GPU time per clip: "
                 f"{pre['pretrain_signrep_how2sign'] / pre['pretrain_pixel_how2sign']:.2f}x.")
    L += ["", "## Reference: camera-ready Table 'compute' (single A40, GPU-h to best dev; NOT comparable across GPUs)", "",
          "| Labels | SignRep frozen | ResNet18 e2e |", "|---|---|---|"]
    L += [f"| {f}% | {v[0]} | {v[1]} |" for f, v in PAPER_A40.items()]
    L += ["", "Every point: " + ", ".join(f"{p} exclusive={pts[p]['exclusive']}" for p in sorted(pts)) + "."]
    text = "\n".join(L) + "\n"
    with open(a.out, "x") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
