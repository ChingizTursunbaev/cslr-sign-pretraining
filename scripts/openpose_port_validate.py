#!/usr/bin/env python3
"""GATE for the P-C keypoint estimator: the PyTorch OpenPose port (scripts/openpose_torch.py) against How2Sign's shipped
OpenPose output, both passed through the same build_how2sign_kp61 step (docs/PC_spec.md, prereg/pc_decision_rule.md).

Sample (fixed, seed 0): 125 windows of 16 frames = 2,000 frames from the P-B clip list
(data/subsets/how2sign_pB_train_usable.tsv); window w draws its clip and its frame indices with
np.random.default_rng([0, w]) through pretrain_continue.frame_indices (the training sampler). Frames are decoded from
the original 1280x720 videos (rgb_front/raw_videos), whose frame i is row i of data/how2sign_kp61/<clip>.npy.

PASS requires all three (thresholds fixed here and in prereg/pc_decision_rule.md before the gate was run):
  (i)   mean pixel error over keypoints that BOTH call valid (conf >= 0.5), each divided by that frame's shoulder width
        (from the shipped keypoints; frames without both shipped shoulders valid are excluded) < 2% of shoulder width
  (ii)  fraction of hand keypoints (42 per frame) masked at conf >= 0.5: |port - shipped| <= 3 percentage points
  (iii) activity label from signrep_objective.window_targets agrees on >= 95% of hand-windows unmasked in both
Output (refuses to overwrite): results/journal/<date>_openpose_port_validation/{metrics.json, kp61_port_vs_shipped.npz}.
Exit code 0 = PASS, 2 = FAIL. If the gate fails: stop, report, fallback is a native OpenPose build (human decision).
CPU: nice it; --threads (default 8). GPU: --device cuda (GPU 0 only; not used for the first run, by instruction).
"""
import argparse, csv, datetime, hashlib, json, os, sys, time

import cv2
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import openpose_torch as opt  # noqa: E402
import build_how2sign_kp61 as bk  # noqa: E402
import signrep_objective as so  # noqa: E402
from pretrain_continue import frame_indices  # noqa: E402

LIST = os.path.join(REPO, "data/subsets/how2sign_pB_train_usable.tsv")
RAW = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train/rgb_front/raw_videos")
KP = os.path.join(REPO, "data/how2sign_kp61")
N_WINDOWS, CONF = 125, 0.5
MAX_ERR_SW = 0.02          # (i)
MAX_HAND_MASK_PP = 3.0     # (ii)
MIN_ACT_AGREE = 0.95       # (iii)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read_frames(path, idx):
    c = cv2.VideoCapture(path)
    want, out, i = sorted(set(idx)), {}, 0
    while i <= want[-1]:
        ok, f = c.read()
        if not ok:
            raise RuntimeError(f"{path}: ended at frame {i}, need {want[-1]}")
        if i in want:
            out[i] = f
        i += 1
    c.release()
    return [out[j] for j in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--date", default=datetime.date.today().strftime("%Y%m%d"))
    ap.add_argument("--windows", type=int, default=N_WINDOWS, help="tests only; the gate uses 125")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.device != "cpu":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "GPU runs need CUDA_VISIBLE_DEVICES=0 (GPU 1 is not ours)"
    out = a.out or os.path.join(REPO, "results/journal", f"{a.date}_openpose_port_validation")
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads)
    rows = list(csv.DictReader((l for l in open(LIST) if not l.startswith("#")), delimiter="\t"))
    op = opt.OpenPose(a.device, batch=16)
    port, ship, meta = [], [], []
    t0 = time.time()
    for w in range(a.windows):
        rng = np.random.default_rng([0, w])
        r = rows[int(rng.integers(len(rows)))]
        idx = frame_indices(int(r["frames"]), float(r["fps"]), rng)
        stem = r["name"][:-4]
        frames = read_frames(os.path.join(RAW, r["name"]), idx)
        res = op(frames)
        port.append(np.stack([bk.person_to_kp61(p) if p is not None else np.zeros((61, 3), np.float32) for p in res]))
        ship.append(np.load(os.path.join(KP, stem + ".npy"))[idx])
        meta.append((stem, idx))
        if (w + 1) % 25 == 0:
            print(f"{w + 1}/{a.windows} windows, {time.time() - t0:.0f} s", flush=True)
    port, ship = np.stack(port), np.stack(ship)                       # (W, 16, 61, 3)
    P, S = port.reshape(-1, 61, 3), ship.reshape(-1, 61, 3)

    # (i)
    sh_ok = (S[:, 0, 2] >= CONF) & (S[:, 3, 2] >= CONF)
    sw = np.linalg.norm(S[:, 0, :2] - S[:, 3, :2], axis=1)
    both = (P[:, :, 2] >= CONF) & (S[:, :, 2] >= CONF) & sh_ok[:, None]
    err = np.linalg.norm(P[:, :, :2] - S[:, :, :2], axis=2) / np.where(sw > 0, sw, 1)[:, None]
    e_i = float(err[both].mean())
    # (ii)
    m_port, m_ship = float(np.mean(P[:, 19:, 2] < CONF)), float(np.mean(S[:, 19:, 2] < CONF))
    pp = 100 * abs(m_port - m_ship)
    # (iii)
    agree = n_hw = only_one = 0
    for (stem, idx), kp_p, kp_s in zip(meta, port, ship):
        full_p = np.zeros((max(idx) + 1, 61, 3), np.float32); full_p[idx] = kp_p
        full_s = np.zeros_like(full_p); full_s[idx] = kp_s
        tp, mp = so.window_targets(full_p, idx, CONF)
        ts, ms = so.window_targets(full_s, idx, CONF)
        for h in range(2):
            if mp["act"][h] and ms["act"][h]:
                n_hw += 1; agree += int(tp["act"][h] == ts["act"][h])
            elif mp["act"][h] != ms["act"][h]:
                only_one += 1
    act = agree / n_hw if n_hw else float("nan")
    crit = {"i_mean_err_over_shoulder_width": {"value": e_i, "threshold": f"< {MAX_ERR_SW}", "pass": e_i < MAX_ERR_SW,
                                               "keypoints": int(both.sum()), "frames_with_shipped_shoulders": int(sh_ok.sum())},
            "ii_hand_masked_fraction": {"port": m_port, "shipped": m_ship, "abs_diff_pp": pp,
                                        "threshold": f"<= {MAX_HAND_MASK_PP} pp", "pass": pp <= MAX_HAND_MASK_PP,
                                        "port_right_left": [float(np.mean(P[:, 19:40, 2] < CONF)), float(np.mean(P[:, 40:, 2] < CONF))],
                                        "shipped_right_left": [float(np.mean(S[:, 19:40, 2] < CONF)), float(np.mean(S[:, 40:, 2] < CONF))]},
            "iii_activity_agreement": {"value": act, "threshold": f">= {MIN_ACT_AGREE}", "pass": act >= MIN_ACT_AGREE,
                                       "hand_windows_unmasked_in_both": n_hw, "hand_windows_unmasked_in_one_only": only_one}}
    passed = all(c["pass"] for c in crit.values())
    info = {"body_conf_mean_abs_diff": float(np.abs(P[:, :19, 2] - S[:, :19, 2]).mean()),
            "hand_conf_mean_abs_diff": float(np.abs(P[:, 19:, 2] - S[:, 19:, 2]).mean()),
            "frames_without_person_port": int((P[:, :, 2].max(1) == 0).sum()),
            "frames_without_person_shipped": int((S[:, :, 2].max(1) == 0).sum())}
    os.makedirs(out)
    np.savez_compressed(os.path.join(out, "kp61_port_vs_shipped.npz"), port=port, shipped=ship,
                        clips=np.array([m[0] for m in meta]), frames=np.array([m[1] for m in meta]))
    m = {"kind": "openpose_port_validation", "date": a.date, "outcome": "PASS" if passed else "FAIL",
         "criteria": crit, "info": info, "windows": a.windows, "frames": int(len(P)), "conf_threshold": CONF,
         "sample": "125 windows x 16 frames from data/subsets/how2sign_pB_train_usable.tsv, rng [0, w], frame_indices",
         "device": a.device, "seconds": round(time.time() - t0, 1),
         "port_md5": md5(os.path.join(REPO, "scripts/openpose_torch.py")),
         "weights_md5": {k: md5(os.path.join(opt.MODELS, v[1])) for k, v in opt.NETS.items()},
         "torch": torch.__version__, "opencv": cv2.__version__}
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print(json.dumps({"outcome": m["outcome"], **{k: {kk: vv for kk, vv in v.items() if kk in ("value", "abs_diff_pp", "pass")}
                                                   for k, v in crit.items()}}, indent=1))
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
