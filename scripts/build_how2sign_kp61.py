#!/usr/bin/env python3
"""Build the P-D keypoint cache: How2Sign train OpenPose JSON -> the SignRep 61-point layout, one .npy per clip.

For every clip of data/subsets/how2sign_pB_train_usable.tsv writes data/how2sign_kp61/<clip>.npy, float32
(num_frames, 61, 3) = (x, y, conf) in the ORIGINAL video's pixel coordinates (1280x720), row i = video frame i
(JSON <clip>_<i:012d>_keypoints.json; frame counts verified equal to the resized clips, docs/pD_objective_spec.md).
Frames without a JSON or without a person get conf 0 (masked downstream). No normalization here: all target
maths is in scripts/signrep_objective.py (tested).

61-point layout (paper Fig. A1; mapping in docs/pD_objective_spec.md):
  0-7 shoulders/elbows/wrists/hips, 8 nose, 9-14 eyes, 15-16 ears, 17-18 mouth corners,
  19-39 right hand (OpenPose hand_right 0-20), 40-60 left hand (hand_left 0-20).
Writes into <out>.partial and renames to <out> only after every clip is written and verified; refuses if
<out> or <out>.partial exists (caches are never overwritten). CPU: nice it; --procs (default 10, max 12).
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_ROOT = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train/rgb_front/features/openpose_output/json")
LIST = os.path.join(REPO, "data/subsets/how2sign_pB_train_usable.tsv")
OUT = os.path.join(REPO, "data/how2sign_kp61")
# paper index -> (OpenPose part, index)
BODY = [("pose", 2), ("pose", 3), ("pose", 4), ("pose", 5), ("pose", 6), ("pose", 7), ("pose", 9), ("pose", 12),
        ("pose", 0), ("face", 42), ("face", 69), ("face", 45), ("face", 39), ("face", 68), ("face", 36),
        ("pose", 18), ("pose", 17), ("face", 54), ("face", 48)]
PARTS = {"pose": "pose_keypoints_2d", "face": "face_keypoints_2d",
         "hand_right": "hand_right_keypoints_2d", "hand_left": "hand_left_keypoints_2d"}


def person_to_kp61(p):
    """One OpenPose person dict -> (61, 3)."""
    arr = {k: np.asarray(p.get(v) or [], np.float32).reshape(-1, 3) for k, v in PARTS.items()}
    out = np.zeros((61, 3), np.float32)
    for j, (part, i) in enumerate(BODY):
        if len(arr[part]) > i:
            out[j] = arr[part][i]
    for base, part in ((19, "hand_right"), (40, "hand_left")):
        if len(arr[part]) == 21:
            out[base:base + 21] = arr[part]
    return out


def clip_kp61(stem, n_frames, json_root=JSON_ROOT):
    """-> (n_frames, 61, 3) float32, plus the number of frames that had a JSON with a person."""
    out = np.zeros((n_frames, 61, 3), np.float32)
    found = 0
    for f in glob.glob(os.path.join(json_root, stem, f"{stem}_*_keypoints.json")):
        i = int(os.path.basename(f)[len(stem) + 1:].split("_")[0])
        if i >= n_frames:
            continue
        with open(f) as fh:
            ppl = json.load(fh).get("people") or []
        if not ppl:
            continue
        p = max(ppl, key=lambda q: float(np.mean((q.get("pose_keypoints_2d") or [0, 0, 0])[2::3])))  # most confident body
        out[i] = person_to_kp61(p)
        found += 1
    return out, found


def _job(args):
    stem, n, dst = args
    kp, found = clip_kp61(stem, n)
    np.save(os.path.join(dst, stem + ".npy"), kp)
    return stem, n, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (tests)")
    a = ap.parse_args()
    if a.procs > 12:
        sys.exit("ERROR: at most 12 processes (CPU rule)")
    part = a.out + ".partial"
    if os.path.exists(a.out) or os.path.exists(part):
        sys.exit(f"ERROR: {a.out} or {part} exists; caches are never overwritten")
    rows = [l.rstrip("\n").split("\t") for l in open(LIST) if l.split("\t")[0].endswith(".mp4")]
    rows = rows[:a.limit] if a.limit else rows
    os.makedirs(part)
    jobs = [(name[:-4], int(frames), part) for name, frames, *_ in rows]
    stats = []
    with Pool(a.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=16), 1):
            stats.append(r)
            if k % 2000 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    files = set(os.listdir(part))
    if files != {s + ".npy" for s, _, _ in jobs}:
        sys.exit(f"ERROR: {len(files)} files written, expected {len(jobs)}")
    frames = sum(n for _, n, _ in stats); found = sum(f for _, _, f in stats)
    short = sorted((s, f, n) for s, n, f in stats if f < n)
    summary = {"clips": len(stats), "frames": frames, "frames_with_person": found,
               "clips_with_missing_frames": len(short), "examples": short[:10],
               "layout": "61 x (x, y, conf), paper Fig. A1 order; see scripts/build_how2sign_kp61.py"}
    json.dump(summary, open(os.path.join(part, "_summary.json"), "w"), indent=2)
    os.rename(part, a.out)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
