#!/usr/bin/env python3
"""P-C timing pilot (decision point 1 in docs/PC_spec.md). Two parts:

1. GPU timing (needs the human's OK; GPU 0 only): the OpenPose port (scripts/openpose_torch.py), end to end as the
   extraction runs it (OpenCV decoding of the ORIGINAL video, body net, grouping, hand and face nets for the kept
   person, 61-point conversion), on 10 minutes of 720p Kinetics video at stride 1: 720p clips of the P-C pool, taken in
   the pool's walk order until their summed duration reaches 600 s. Reports frames/s overall and per stage, peak GPU
   memory, the projected GPU-hours for --project-frames frames (default 5.8M = 53.7 h x 30 fps), and whether any other
   process was on GPU 0 (then the timing is labelled shared and is NOT a reportable cost, project rule).
   Also screens the first --pass-rate-clips clips of the pool (16 frames each, scripts/pc_screen_kinetics.py rule) to
   estimate the pass rate: the 89-class pool holds about 145 h, so the 53.7 h target needs a pass rate near 37%.
2. Loader frame requirements (CPU, exact, no GPU): which frames the P-D loader can ever read. A window reads
   floor((t0 + k * 4/30) * fps) for k = 0..15 with t0 uniform on [0, duration - 64/30] (pretrain_continue.frame_indices),
   so for each clip the reachable set is a union of 16 integer ranges. Reports the fraction of frames that can be
   skipped WITHOUT changing any target, on a given clip list (default: the P-A list as a stand-in until the P-C list
   exists), and, for comparison only, what a fixed 4/30 s grid of t0 would allow (that changes the recipe vs P-D).
Output (refuses to overwrite): results/journal/<date>_pc_timing_pilot/metrics.json; with --frames-only (part 2 only,
CPU) results/journal/<date>_pc_frame_requirements/metrics.json.
"""
import argparse, csv, datetime, json, math, os, subprocess, sys, time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from pretrain_continue import NUM_FRAMES, STEP_S, WINDOW_S  # noqa: E402


def reachable(n, fps):
    """Exact set of frame indices pretrain_continue.frame_indices can return for an (n, fps) clip."""
    span = max(0.0, n / fps - WINDOW_S)
    got = set()
    for k in range(NUM_FRAMES):
        lo = min(int(math.floor(k * STEP_S * fps + 1e-6)), n - 1)
        hi = min(int(math.floor((span + k * STEP_S) * fps + 1e-6)), n - 1)
        got.update(range(lo, hi + 1))
    return got


def grid_reachable(n, fps):
    """Frames needed if t0 were restricted to multiples of 4/30 s (NOT the P-D recipe; comparison only)."""
    span = max(0.0, n / fps - WINDOW_S)
    got = set()
    for j in range(int(span / STEP_S + 1e-9) + 1):
        for k in range(NUM_FRAMES):
            got.add(min(int(math.floor((j + k) * STEP_S * fps + 1e-6)), n - 1))
    return got


def frame_requirements(list_path):
    rows = [r for r in csv.DictReader((l for l in open(list_path) if not l.startswith("#")), delimiter="\t")]
    tot = need = grid = 0
    fps_hist = {}
    for r in rows:
        n, fps = int(r["frames"]), float(r["fps"])
        tot += n; need += len(reachable(n, fps)); grid += len(grid_reachable(n, fps))
        fps_hist[round(fps)] = fps_hist.get(round(fps), 0) + 1
    return {"list": os.path.relpath(list_path, REPO), "clips": len(rows), "frames": tot,
            "reachable_frames": need, "skippable_fraction": round(1 - need / tot, 5),
            "fixed_grid_t0_needed_fraction": round(grid / tot, 4),
            "fps_counts": dict(sorted(fps_hist.items(), key=lambda x: -x[1])[:8])}


def other_gpu0_pids():
    out = subprocess.run(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return sorted({int(p) for p in out} - {os.getpid()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.date.today().strftime("%Y%m%d"))
    ap.add_argument("--frames-only", action="store_true", help="part 2 only (CPU)")
    ap.add_argument("--list", default=os.path.join(REPO, "data/subsets/kinetics_pA_usable-how2sign-duration_seed0.tsv"))
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--project-frames", type=float, default=5.8e6)
    ap.add_argument("--pass-rate-clips", type=int, default=500)
    ap.add_argument("--part", choices=["all", "timing", "pass-rate"], default="all",
                    help="timing needs an unshared GPU 0; pass-rate does not (it is not a cost measurement)")
    ap.add_argument("--wait-exclusive-hours", type=float, default=0.0,
                    help="timing: first wait (polling every 10 s) until no other process is on GPU 0; give up after this")
    a = ap.parse_args()
    suffix = "frame_requirements" if a.frames_only else ("timing_pilot" if a.part == "all" else f"timing_pilot_{a.part.replace('-', '_')}")
    out = os.path.join(REPO, "results/journal", f"{a.date}_pc_{suffix}")
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists; results are never overwritten")
    m = {"kind": "pc_timing_pilot", "date": a.date, "frame_requirements": frame_requirements(a.list)}
    if not a.frames_only:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
        import cv2, torch, openpose_torch as opt, build_how2sign_kp61 as bk, pc_screen_kinetics as ps, make_kinetics_subset as mk
        pool = ps.pool(0)
        if a.part != "pass-rate" and a.wait_exclusive_hours > 0:
            t_wait = time.time()
            while other_gpu0_pids():
                if time.time() - t_wait > a.wait_exclusive_hours * 3600:
                    sys.exit(f"ERROR: GPU 0 never exclusive within {a.wait_exclusive_hours} h")
                time.sleep(10)
            m["waited_for_exclusive_s"] = round(time.time() - t_wait)
        others0 = other_gpu0_pids()
        op = opt.OpenPose("cuda", batch=16)
        torch.cuda.reset_peak_memory_stats()
        clips, secs = [], 0.0
        for name, r in (pool if a.part != "pass-rate" else []):
            c = cv2.VideoCapture(f"{mk.K400}/train/{name}")
            if int(c.get(4)) == 720 and c.get(cv2.CAP_PROP_FPS) > 0:
                clips.append(name); secs += c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
            c.release()
            if secs >= a.seconds:
                break
        st = {"decode": 0.0, "pose": 0.0, "total": 0.0}
        frames_done, others = 0, set(others0)
        t_all = time.time()
        for name in clips:
            t = time.time()
            c = cv2.VideoCapture(f"{mk.K400}/train/{name}")
            fr = []
            while True:
                ok, f = c.read()
                if not ok:
                    break
                fr.append(f)
            c.release()
            st["decode"] += time.time() - t
            t = time.time()
            for i in range(0, len(fr), 16):
                [bk.person_to_kp61(p) for p in op(fr[i:i + 16]) if p is not None]
            torch.cuda.synchronize()
            st["pose"] += time.time() - t
            frames_done += len(fr)
            others |= set(other_gpu0_pids())
        st["total"] = time.time() - t_all
        fps_all = frames_done / st["total"] if frames_done else float("nan")
        m["timing"] = None if a.part == "pass-rate" else {"clips": len(clips), "frames": frames_done, "video_seconds": round(secs, 1),
                       "seconds": {k: round(v, 1) for k, v in st.items()},
                       "frames_per_s_end_to_end": round(fps_all, 2), "frames_per_s_pose_only": round(frames_done / st["pose"], 2),
                       "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       "projected_gpu_hours": {"frames": a.project_frames,
                                               "stride_1_end_to_end": round(a.project_frames / fps_all / 3600, 1)},
                       "other_gpu0_pids": sorted(others), "shared_gpu": bool(others),
                       "note": "reportable only if shared_gpu is false (project rule)"}
        # pass rate on the head of the pool
        n_pass = n = 0
        for name, r in (pool[:a.pass_rate_clips] if a.part != "timing" else []):
            n_, fps, w, h, frames = ps.read_screen_frames(f"{mk.K400}/train/{name}")
            if not frames:
                n += 1; continue
            kp = np.stack([bk.person_to_kp61(p) if p is not None else np.zeros((61, 3), np.float32) for p in op(frames)])
            sh, rh, lh = ps.frame_stats(kp)
            n_pass += int((sh & (rh | lh)).mean() > 0.5); n += 1
        m["pass_rate"] = {"clips": n, "passed": n_pass, "rate": round(n_pass / max(1, n), 4),
                          "pool_clips": len(pool), "needed_rate_for_53.7h_if_10s_clips": round(193346.26 / (len(pool) * 10.0), 3)}
    os.makedirs(out)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
