#!/usr/bin/env python3
"""Pre-resize video clips for fast pretraining I/O (Part C: P-A Kinetics subset, P-B How2Sign train).

Same recipe for both corpora, so neither arm gets a data-loading advantage:
    ffmpeg -an -vf scale=<short side 256, even long side>:flags=lanczos -c:v libx264 -preset veryfast
           -crf 18 -g 16 -pix_fmt yuv420p        (original fps kept; keyframe every 16 frames for seeks)
Output: <out-dir>/<source basename>.mp4, written to a temp name and renamed when ffmpeg succeeded;
existing outputs are skipped (never overwritten). Sources are only read.
Verification (always, also for skipped files): output opens, short side == 256, and its frame count
is within 2 frames of the source's; manifest.tsv in <out-dir> lists src/out frames and sizes.

Usage:
  scripts/resize_clips.py --list data/subsets/kinetics_pA_...tsv --out-dir data/kinetics_pA_256 --procs 12
  scripts/resize_clips.py --src-dir data/how2sign/.../train/rgb_front/raw_videos --out-dir ... --procs 12
CPU budget (shared host): run under `nice -n 10`; --procs is capped at 12 and ffmpeg uses 1 thread.
"""
import argparse, csv, glob, os, subprocess, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

SHORT = 256
# The system ffmpeg links OpenBLAS + libgomp, which start one busy-waiting thread per core on load
# (measured: 8 cores per ffmpeg, load avg 64 with 12 procs). One thread each keeps 1 core per proc.
FFMPEG_ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", GOTO_NUM_THREADS="1")
VF = (f"scale=w='if(lte(iw,ih),{SHORT},-2)':h='if(lte(iw,ih),-2,{SHORT})':flags=lanczos")


def frames(path):
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        return 0, 0, 0
    n, w, h = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), int(c.get(3)), int(c.get(4))
    c.release()
    return n, w, h


def one(args):
    src, out = args
    t0 = time.time()
    did = False
    if not os.path.exists(out):
        tmp = out + ".tmp.mp4"
        # -filter_threads 1: without it the scale filter uses one thread per core (load avg 64 seen)
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_threads", "1",
                            "-threads", "1", "-i", src, "-an",
                            "-vf", VF, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "16",
                            "-pix_fmt", "yuv420p", "-threads", "1", tmp], capture_output=True, text=True,
                           env=FFMPEG_ENV)
        if r.returncode != 0:
            return src, out, "ffmpeg: " + r.stderr.strip()[-300:], 0, 0, 0, 0, 0.0
        os.replace(tmp, out)
        did = True
    ns, _, _ = frames(src)
    no, w, h = frames(out)
    err = ""
    if no == 0:
        err = "output unreadable"
    elif min(w, h) != SHORT:
        err = f"short side {min(w, h)}"
    elif abs(no - ns) > 2:
        err = f"frames {no} vs source {ns}"
    return src, out, err, ns, no, w, h, (time.time() - t0) if did else 0.0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", help="TSV with a 'path' column ('#' lines are comments)")
    g.add_argument("--src-dir", help="directory with *.mp4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--keep-free", type=int, default=0,
                    help="start a clip only while >= this many cores stay free for others (load-aware)")
    a = ap.parse_args()
    if a.procs > 12:
        sys.exit("ERROR: --procs is capped at 12 (shared host)")
    if a.list:
        rows = csv.DictReader((l for l in open(a.list) if not l.startswith("#")), delimiter="\t")
        srcs = [r["path"] for r in rows]
    else:
        srcs = sorted(glob.glob(os.path.join(a.src_dir, "*.mp4")))
    names = [os.path.basename(s) for s in srcs]
    if len(set(names)) != len(names):
        sys.exit("ERROR: duplicate basenames in the source list")
    out_abs = os.path.abspath(a.out_dir)
    for d in {os.path.abspath(os.path.dirname(s)) for s in srcs}:
        if os.path.commonpath([out_abs, d]) == d:
            sys.exit(f"ERROR: --out-dir must not be a source folder or inside one ({d})")
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(s, os.path.join(a.out_dir, n)) for s, n in zip(srcs, names)]
    print(f"{len(jobs)} clips -> {a.out_dir} ({sum(os.path.exists(o) for _, o in jobs)} already there), "
          f"{a.procs} procs", flush=True)
    t0, res, bad = time.time(), [], []

    def cap(running):
        """How many clips may run now. With --keep-free K: cores used by others = load1 - running
        (each of our ffmpeg ~ 1 core), so allow (ncpu - K - others), clamped to [0, procs]."""
        if not a.keep_free:
            return a.procs
        others = os.getloadavg()[0] - running
        return max(0, min(a.procs, int(os.cpu_count() - a.keep_free - others)))

    jobs_it, pending, exhausted, last_note = iter(jobs), set(), False, 0.0
    with ProcessPoolExecutor(a.procs) as ex:
        while pending or not exhausted:
            allowed = cap(len(pending))
            while not exhausted and len(pending) < allowed:
                try:
                    pending.add(ex.submit(one, next(jobs_it)))
                except StopIteration:
                    exhausted = True
            if time.time() - last_note > 600:
                print(f"  [{time.strftime('%H:%M')}] load1 {os.getloadavg()[0]:.1f}, running {len(pending)}, "
                      f"allowed {allowed}", flush=True)
                last_note = time.time()
            if not pending:
                time.sleep(10)                      # host busy: wait for cores to free up
                continue
            done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for fut in done:
                r = fut.result()
                res.append(r)
                if r[2]:
                    bad.append(r)
                if len(res) % 1000 == 0 or len(res) == len(jobs):
                    print(f"  {len(res)}/{len(jobs)}  {time.time() - t0:.0f} s  errors {len(bad)}", flush=True)
    with open(os.path.join(a.out_dir, "manifest.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["src", "out", "error", "src_frames", "out_frames", "width", "height"])
        for r in res:
            w.writerow(r[:7])
    size = sum(os.path.getsize(o) for _, o, e, *_ in res if not e and os.path.exists(o))
    print(f"done: {len(res) - len(bad)} ok, {len(bad)} errors, wall {time.time() - t0:.0f} s, "
          f"output {size / 1e9:.2f} GB")
    for r in bad[:10]:
        print("  ERROR", r[0], r[2])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
