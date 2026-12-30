#!/usr/bin/env python3
"""B1 Q2 statistics (prereg/b1_readout_and_controls.md section 2; rule fixed before the runs).

Reads the 12 frozen PHOENIX-2014 heads (results/journal/<date>_b1_<arm>_500k_frozen_phoenix_s{0,1,2}/metrics.json)
and writes results/journal/B1_stats.md: per head seed dev / test WER, means, the P-B 500k - P-D 500k gap, the share s
of "pixel at P-D settings" and the pre-registered outcome. Refuses to compute anything unless all 12 runs have
metrics.json (no reading of partial results). P-D pose-only: descriptive share only.

Usage: python scripts/b1_stats.py --date 20261125
"""
import argparse, glob, json, os, statistics as st, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "journal")
ARMS = ("p6a", "pB", "pDdiag1", "p6b")
LABEL = {"p6a": "pixel at P-D settings (P6a)", "pB": "P-B 500k", "pDdiag1": "P-D 500k (diag1)",
         "p6b": "P-D pose terms only (P6b)"}
GAP_MIN = 1.5            # twice the largest head-seed sd on PHOENIX-2014 dev in Table 3 (0.75)


def outcome(m_pb, m_pd, m_pix):
    """-> (gap, s or None, category) by the pre-registered rule."""
    gap = m_pb - m_pd
    if gap < GAP_MIN:
        return gap, None, "uninformative"
    s = (m_pb - m_pix) / gap
    if s < 0.25:
        cat = "explains little"
    elif s <= 0.50:
        cat = "partial"
    else:
        cat = "explains"
    return gap, s, cat


def collect(date):
    runs, missing = {}, []
    for arm in ARMS:
        for h in (0, 1, 2):
            pat = os.path.join(RES, f"{date}_b1_{arm}_500k_frozen_phoenix*_s{h}")
            done = [d for d in sorted(glob.glob(pat)) if os.path.exists(os.path.join(d, "metrics.json"))
                    and "smoke" not in os.path.basename(d)]
            if len(done) != 1:
                missing.append(f"{arm} s{h} ({len(done)} finished folders)")
                continue
            m = json.load(open(os.path.join(done[0], "metrics.json")))
            runs[(arm, h)] = (m["best_dev_wer"], m["test_wer"], m.get("best_epoch"), os.path.relpath(done[0], REPO))
    return runs, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    runs, missing = collect(a.date)
    if missing:
        sys.exit("NOT ALL 12 HEADS FINISHED; nothing computed: " + "; ".join(missing))
    mean = {arm: st.mean(runs[(arm, h)][0] for h in (0, 1, 2)) for arm in ARMS}
    tmean = {arm: st.mean(runs[(arm, h)][1] for h in (0, 1, 2)) for arm in ARMS}
    gap, s, cat = outcome(mean["pB"], mean["pDdiag1"], mean["p6a"])
    s_pose = (mean["pB"] - mean["p6b"]) / gap if s is not None else None
    L = ["# B1 Q2: frozen PHOENIX-2014 WER of the 500k checkpoints (scripts/b1_stats.py)", "",
         "Pre-registered rule: prereg/b1_readout_and_controls.md section 2. One pretraining seed, descriptive.", "",
         "| checkpoint | head seed | dev WER | test WER | best epoch | run |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for h in (0, 1, 2):
            d, t, e, rel = runs[(arm, h)]
            L.append(f"| {LABEL[arm]} | {h} | {d:.1f} | {t:.1f} | {e} | {rel} |")
        L.append(f"| {LABEL[arm]} | mean | {mean[arm]:.2f} | {tmean[arm]:.2f} | | |")
    L += ["", f"Gap m(P-B 500k) - m(P-D 500k) = {gap:.2f} dev WER (threshold {GAP_MIN})."]
    if s is not None:
        L.append(f"Share s of pixel at P-D settings = {s:.3f}.")
        L.append(f"Descriptive: share of P-D pose terms only = {s_pose:.3f}.")
    d_obj = mean["p6a"] - mean["pDdiag1"]
    sep = max(runs[("pDdiag1", h)][0] for h in (0, 1, 2)) < min(runs[("p6a", h)][0] for h in (0, 1, 2))
    L.append(f"Descriptive (not in the rule): m(pixel at P-D settings) - m(P-D 500k) = {d_obj:.2f} dev WER; every P-D "
             f"head seed below every pixel-at-P-D-settings head seed: {sep}.")
    L += ["", f"**Pre-registered outcome: {cat}.**"]
    last = [f"{LABEL[arm]} s{h}" for arm in ARMS for h in (0, 1, 2) if runs[(arm, h)][2] == 39]
    if last:
        L.append(f"Best dev epoch = last epoch (flag): {', '.join(last)}.")
    out = os.path.join(RES, "B1_stats.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
