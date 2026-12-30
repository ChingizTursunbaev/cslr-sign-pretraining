#!/usr/bin/env python3
"""Keypoints for every frame of hand-visible Kinetics (the P-A'/P-C corpus), in exactly the format P-D's loader reads
(docs/PC_spec.md).

Format (as scripts/build_how2sign_kp61.py): data/kinetics_handvisible_kp61/<clip stem>.npy, float32 (frames, 61, 3) =
(x, y, conf) in the ORIGINAL video's pixel coordinates, row i = video frame i, the SignRep 61-point layout
(build_how2sign_kp61.person_to_kp61 on the OpenPose port's output for the most confident person); frames without a
person get conf 0. Keypoints are computed on the original K400 video (the resized 256 px clip would lose the hands).
Row count = the RESIZED clip's frame count (data/kinetics_handvisible_256, what the loader reads; scripts/resize_clips.py keeps
the source's count within 2 frames): extra source frames at the end are dropped, missing ones are conf 0; every
mismatch is listed in the summary.

Writes <out>.partial/<stem>.npy one clip at a time (temp name, then rename), so a stopped run resumes by skipping
finished clips; --shard s --num-shards k split the list (clips[s::k]) across processes. When every clip of the list is
present and verified (shape, finite, row count), the last call renames <out>.partial to <out>. Never overwrites <out>.
Cost log: <out>.partial/_log_shard<s>.jsonl (clip, frames, seconds) and, at the end, <out>/_summary.json with the
summed GPU wall time and whether another process shared GPU 0 (then it is NOT a reportable GPU-hour figure, project rule;
the reportable per-frame cost is the unshared timing pilot). GPU 0 only; through scripts/pc_run.sh (memory gate).
"""
import argparse, csv, glob, json, os, subprocess, sys, time

import cv2
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import build_how2sign_kp61 as bk  # noqa: E402
from pretrain_continue import KINETICS_HV_LIST, KINETICS_HV_256, KINETICS_HV_KP61  # noqa: E402


RESIZED = KINETICS_HV_256


def resized_frames(stem):
    c = cv2.VideoCapture(os.path.join(RESIZED, stem + ".mp4"))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    return n


def gpu0_others():
    out = subprocess.run(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return sorted({int(p) for p in out} - {os.getpid()})


def clip_kp61(op, path, n_rows, chunk=64):
    c = cv2.VideoCapture(path)
    out = np.zeros((n_rows, 61, 3), np.float32)
    i, n_src, buf = 0, 0, []

    def flush(start, frames):
        for j, p in enumerate(op(frames)):
            if p is not None and start + j < n_rows:
                out[start + j] = bk.person_to_kp61(p)
    while True:
        ok, f = c.read()
        if not ok:
            break
        buf.append(f); n_src += 1
        if len(buf) == chunk:
            flush(i, buf); i += len(buf); buf = []
    if buf:
        flush(i, buf)
    c.release()
    return out, n_src


def verify_and_publish(rows, part, out):
    bad = []
    for r in rows:
        stem = os.path.splitext(os.path.basename(r["path"]))[0]
        f = os.path.join(part, stem + ".npy")
        if not os.path.exists(f):
            return False, f"missing {stem}"
        a = np.load(f)
        if a.shape != (resized_frames(stem), 61, 3) or not np.isfinite(a).all():
            bad.append(stem)
    if bad:
        return False, f"{len(bad)} bad files, e.g. {bad[:3]}"
    logs = [json.loads(l) for p in glob.glob(os.path.join(part, "_log_shard*.jsonl")) for l in open(p)]
    done = {}
    for l in logs:
        done[l["clip"]] = l                                  # last record per clip
    summ = {"clips": len(rows), "frames": int(sum(l["rows"] for l in done.values())),
            "gpu_wall_seconds": round(sum(l["seconds"] for l in done.values()), 1),
            "row_count_mismatches": {k: [l["source_frames"], l["rows"]] for k, l in done.items() if l["source_frames"] != l["rows"]},
            "shared_gpu": any(l["others"] for l in done.values()),
            "layout": "61 x (x, y, conf), paper Fig. A1 order; OpenPose port (scripts/openpose_torch.py) + build_how2sign_kp61"}
    summ["gpu_hours"] = None if summ["shared_gpu"] else round(summ["gpu_wall_seconds"] / 3600, 2)
    json.dump(summ, open(os.path.join(part, "_summary.json"), "w"), indent=2)
    os.rename(part, out)
    return True, json.dumps({k: v for k, v in summ.items() if k != "row_count_mismatches"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=KINETICS_HV_LIST)
    ap.add_argument("--out", default=KINETICS_HV_KP61)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N clips of this shard (tests)")
    ap.add_argument("--resized-dir", default=KINETICS_HV_256, help="tests only")
    ap.add_argument("--device", default="cuda", help="tests only (cpu)")
    a = ap.parse_args()
    global RESIZED
    RESIZED = a.resized_dir
    if a.device != "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; caches are never overwritten")
    import openpose_torch as opt
    rows = list(csv.DictReader((l for l in open(a.list) if not l.startswith("#")), delimiter="\t"))
    part = a.out + ".partial"
    os.makedirs(part, exist_ok=True)
    mine = rows[a.shard::a.num_shards]
    mine = mine[:a.limit] if a.limit else mine
    op = opt.OpenPose(a.device, batch=16)
    log = open(os.path.join(part, f"_log_shard{a.shard}.jsonl"), "a")
    t0, k = time.time(), 0
    for r in mine:
        stem = os.path.splitext(os.path.basename(r["path"]))[0]
        dst = os.path.join(part, stem + ".npy")
        if os.path.exists(dst):
            continue
        t = time.time()
        n_rows = resized_frames(stem)
        if n_rows <= 0:
            sys.exit(f"ERROR: resized clip missing or unreadable: {stem} (run scripts/resize_clips.py first)")
        for attempt in range(6):                  # the sources are on NFS (/nas): a transient outage reads 0 or too few
            kp, n_src = clip_kp61(op, r["path"], n_rows)     # frames (2026-11-13 01:57, both shards at once); retry
            if abs(n_src - n_rows) <= 2:
                break
            print(f"WARN: {stem}: source {n_src} frames vs resized {n_rows}; retry {attempt + 1} in 60 s", flush=True)
            time.sleep(60)
        if abs(n_src - n_rows) > 2:
            sys.exit(f"ERROR: {stem}: source {n_src} frames vs resized {n_rows} (more than 2 apart)")
        tmp = dst + ".tmp.npy"
        np.save(tmp, kp)
        os.rename(tmp, dst)
        log.write(json.dumps({"clip": stem, "rows": n_rows, "source_frames": n_src, "seconds": round(time.time() - t, 3),
                              "others": gpu0_others()}) + "\n"); log.flush()
        k += 1
        if k % 100 == 0:
            print(json.dumps({"shard": a.shard, "clips": k, "of": len(mine), "elapsed_h": round((time.time() - t0) / 3600, 2)}), flush=True)
    log.close()
    if not a.limit and os.path.isdir(part):                    # another shard may have published already
        ok, msg = verify_and_publish(rows, part, a.out)
        print(("PUBLISHED " if ok else "NOT YET COMPLETE (other shards running?): ") + msg)


if __name__ == "__main__":
    main()
