#!/usr/bin/env python3
"""Keypoint visibility / target-coverage table for the P-D objective, per corpus (docs/PC_spec.md; P-C coverage
condition in prereg/pc_decision_rule.md). Promoted from the scratch script behind the "Measured target coverage" table
of docs/pD_objective_spec.md (same sampling, so the How2Sign column reproduces that table at conf 0.5).

Sampling (fixed): rng = np.random.default_rng(0); 2,000 clips drawn without replacement from the corpus list; one
training window per clip, frame indices from pretrain_continue.frame_indices with the same rng (as the training
sampler). Per corpus it reports, at conf >= 0.5 (and 0.3 for reference):
  target coverage   valid share of every window_targets output (right / left hand separately), the quantity the
                    coverage condition compares (P-C >= 0.8 x How2Sign for every hand target)
  per-frame shares  both shoulders valid; right / left hand with >= 11 of 21 keypoints valid; either hand; the
                    screening rule (shoulders and a hand); masked fraction of body (0-18) and right / left hand keypoints
Keypoint sources:
  --corpus how2sign      data/how2sign_kp61 (shipped OpenPose JSON through build_how2sign_kp61), CPU
  --corpus kinetics_handvisible  --source cache: data/kinetics_handvisible_kp61 (after scripts/pc_extract_keypoints.py), CPU
                         --source port:  the OpenPose port on the sampled windows of the ORIGINAL clips (GPU 0; the
                                         decision-point table before the full extraction)
Output: one JSON per corpus (--out-json) and, with --table, a markdown table of all given JSONs side by side.
"""
import argparse, csv, json, os, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import signrep_objective as so  # noqa: E402
from pretrain_continue import frame_indices, HOW2SIGN_LIST, HOW2SIGN_KP61, KINETICS_HV_LIST, KINETICS_HV_KP61  # noqa: E402

N_WINDOWS, MIN_HAND_KP = 2000, 11
TARGETS = [("rh_kpt", "hand keypoints, right"), ("lh_kpt", "hand keypoints, left"), ("rh_ang", "hand angles, right"),
           ("lh_ang", "hand angles, left"), ("rh_dist", "fingertip distances, right"), ("lh_dist", "fingertip distances, left"),
           ("body_dist", "hand-interaction distances"), ("act", "activity (both hands)"),
           ("body_kpt", "body keypoints"), ("body_ang", "body angles")]
HAND_TARGETS = ["rh_kpt", "lh_kpt", "rh_ang", "lh_ang", "rh_dist", "lh_dist", "body_dist", "act"]   # coverage condition


def read_list(path):
    rows = list(csv.DictReader((l for l in open(path) if not l.startswith("#")), delimiter="\t"))
    out = []
    for r in rows:
        name = r.get("name") or os.path.basename(r["path"])
        out.append((name, r.get("path", name), int(r["frames"]), float(r["fps"])))
    return out


def sample(rows):
    rng = np.random.default_rng(0)                       # same draw sequence as the 2026-10-21 How2Sign measurement
    picks = rng.choice(len(rows), N_WINDOWS, replace=False)
    return [(rows[i], frame_indices(rows[i][2], rows[i][3], rng)) for i in picks]


def windows_from_cache(samples, kp_root):
    for (name, _, _, _), idx in samples:
        kp = np.load(os.path.join(kp_root, os.path.splitext(name)[0] + ".npy"))
        yield kp, idx


def windows_from_port(samples, device):
    import cv2, openpose_torch as opt, build_how2sign_kp61 as bk
    op = opt.OpenPose(device, batch=16)
    for (name, path, n, _), idx in samples:
        c = cv2.VideoCapture(path)
        want, frames, i = sorted(set(idx)), {}, 0
        while i <= want[-1]:
            ok, f = c.read()
            if not ok:
                break
            if i in want:
                frames[i] = f
            i += 1
        c.release()
        kp = np.zeros((n, 61, 3), np.float32)
        got = [j for j in want if j in frames]
        for j, p in zip(got, op([frames[j] for j in got])):
            if p is not None:
                kp[j] = bk.person_to_kp61(p)
        yield kp, idx


def measure(windows):
    cov = {c: {k: [] for k, _ in TARGETS} for c in (0.5, 0.3)}
    fr = {k: [] for k in ("shoulders", "rhand", "lhand", "anyhand", "rule", "body_masked", "rhand_masked", "lhand_masked")}
    for kp, idx in windows:
        for c in (0.5, 0.3):
            _, m = so.window_targets(kp, idx, conf=c)
            for k, _ in TARGETS:
                cov[c][k].append(m[k].mean())
        v = kp[np.asarray(idx), :, 2] >= 0.5
        sh, rh, lh = v[:, 0] & v[:, 3], v[:, 19:40].sum(1) >= MIN_HAND_KP, v[:, 40:61].sum(1) >= MIN_HAND_KP
        fr["shoulders"] += sh.tolist(); fr["rhand"] += rh.tolist(); fr["lhand"] += lh.tolist()
        fr["anyhand"] += (rh | lh).tolist(); fr["rule"] += (sh & (rh | lh)).tolist()
        fr["body_masked"].append(1 - v[:, :19].mean()); fr["rhand_masked"].append(1 - v[:, 19:40].mean())
        fr["lhand_masked"].append(1 - v[:, 40:61].mean())
    return {"coverage_conf05": {k: float(np.mean(v)) for k, v in cov[0.5].items()},
            "coverage_conf03": {k: float(np.mean(v)) for k, v in cov[0.3].items()},
            "per_frame": {k: float(np.mean(v)) for k, v in fr.items()}}


def table(jsons):
    names = [j["corpus"] for j in jsons]
    L = ["| target (valid share, conf >= 0.5) | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, lab in TARGETS:
        L.append(f"| {lab} | " + " | ".join(f"{j['coverage_conf05'][k]:.3f}" for j in jsons) + " |")
    L += ["", "| per frame (conf >= 0.5) | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, lab in (("shoulders", "both shoulders valid"), ("rhand", "right hand >= 11/21 valid"),
                   ("lhand", "left hand >= 11/21 valid"), ("anyhand", "either hand >= 11/21 valid"),
                   ("rule", "screening rule (shoulders and a hand)"), ("body_masked", "body keypoints masked (0-18)"),
                   ("rhand_masked", "right hand keypoints masked"), ("lhand_masked", "left hand keypoints masked")):
        L.append(f"| {lab} | " + " | ".join(f"{j['per_frame'][k]:.3f}" for j in jsons) + " |")
    if len(jsons) == 2:
        a, b = jsons
        L += ["", f"Coverage condition (prereg section 2): {b['corpus']} / {a['corpus']} per hand target, pass if >= 0.8:", ""]
        ok = True
        for k in HAND_TARGETS:
            r = b["coverage_conf05"][k] / a["coverage_conf05"][k]
            ok &= r >= 0.8
            L.append(f"- {k}: {r:.2f} {'ok' if r >= 0.8 else 'BELOW 0.8'}")
        L += ["", f"**Coverage condition: {'met' if ok else 'NOT met'}**"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["how2sign", "kinetics_handvisible"])
    ap.add_argument("--source", choices=["cache", "port"], default="cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-json")
    ap.add_argument("--table", nargs="+", help="JSONs to put side by side (reference corpus first)")
    ap.add_argument("--table-out")
    a = ap.parse_args()
    if a.table:
        txt = table([json.load(open(p)) for p in a.table])
        if a.table_out:
            if os.path.exists(a.table_out):
                sys.exit(f"ERROR: {a.table_out} exists")
            open(a.table_out, "w").write(txt)
        print(txt)
        return
    if os.path.exists(a.out_json):
        sys.exit(f"ERROR: {a.out_json} exists; results are never overwritten")
    if a.corpus == "how2sign":
        samples = sample(read_list(HOW2SIGN_LIST))
        win = windows_from_cache(samples, HOW2SIGN_KP61)
    else:
        samples = sample(read_list(KINETICS_HV_LIST))
        if a.source == "port":
            if a.device != "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
                sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
            win = windows_from_port(samples, a.device)
        else:
            win = windows_from_cache(samples, KINETICS_HV_KP61)
    res = {"corpus": a.corpus if a.corpus == "how2sign" else f"hand-visible Kinetics ({a.source})", "windows": N_WINDOWS,
           "sampling": "default_rng(0), 2,000 clips without replacement, frame_indices with the same rng", **measure(win)}
    json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
