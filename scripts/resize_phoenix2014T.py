#!/usr/bin/env python3
"""Build the PHOENIX-2014T 256x256 frame tree in our workspace from the read-only 210x260 release.

Recipe = CorrNet/preprocess/dataset_preprocess-T.py:resize_img, i.e.
    cv2.resize(cv2.imread(src), (256, 256), interpolation=cv2.INTER_LANCZOS4), written as PNG.
The PHOENIX-2014 256x256 tree on LAB1 is pixel-exact this recipe applied to its 210x260 tree
(verified 2026-10-17, 180/180 sampled frames), so 2014T and 2014 frames are made the same way.
CorrNet's own script is NOT used: it writes next to its source (inside the release, which is
not ours) and regenerates the CorrNet/preprocess/phoenix2014-T index files.

    SRC  <release>/features/fullFrame-210x260px/{train,dev,test}/<seq>/images0001.png ...
    DST  <out-root>/features/fullFrame-256x256px/{train,dev,test}/<seq>/images0001.png ...

Never overwrites: a frame that already exists in DST is skipped, so an interrupted run is
simply re-run. Each frame is written to a temp name and renamed, so no partial PNG is left.

  python scripts/resize_phoenix2014T.py --release /path/to/PHOENIX-2014-T \
      --out-root /path/to/repo/data/PHOENIX-2014-T_256x256px --procs 16
  python scripts/resize_phoenix2014T.py ... --verify-only
"""
import argparse, os, random, sys
from multiprocessing import Pool

import cv2
import numpy as np

SPLITS = ("train", "dev", "test")
SIZE = (256, 256)
cv2.setNumThreads(1)                       # one process per core; no nested threading


def resize(src):
    return cv2.resize(cv2.imread(src), SIZE, interpolation=cv2.INTER_LANCZOS4)


def do_seq(job):
    src_dir, dst_dir = job
    os.makedirs(dst_dir, exist_ok=True)
    made = skipped = 0
    for f in sorted(os.listdir(src_dir)):
        if not f.endswith(".png"):
            continue
        dst = os.path.join(dst_dir, f)
        if os.path.exists(dst):
            skipped += 1
            continue
        tmp = os.path.join(dst_dir, f".tmp_{os.getpid()}_{f}")
        if not cv2.imwrite(tmp, resize(os.path.join(src_dir, f))):
            raise RuntimeError(f"cv2.imwrite failed: {tmp}")
        os.rename(tmp, dst)
        made += 1
    return made, skipped


def listing(root, split):
    d = os.path.join(root, split)
    return {s: sorted(f for f in os.listdir(os.path.join(d, s)) if f.endswith(".png"))
            for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))}


def verify(src_root, dst_root, index_dir, sample):
    ok = True
    rng = random.Random(0)
    for split in SPLITS:
        a, b = listing(src_root, split), listing(dst_root, split)
        stray = [f for s in os.listdir(os.path.join(dst_root, split))
                 for f in os.listdir(os.path.join(dst_root, split, s)) if not f.endswith(".png") or f.startswith(".tmp_")]
        same = set(a) == set(b) and all(a[s] == b[s] for s in a)
        info = np.load(os.path.join(index_dir, f"{split}_info.npy"), allow_pickle=True).item()
        idx = {v["folder"].split("/")[1]: v["num_frames"] for k, v in info.items() if isinstance(k, int)}
        nf_bad = [s for s, n in idx.items() if len(b.get(s, [])) != n]
        zero = sum(os.path.getsize(os.path.join(dst_root, split, s, f)) == 0 for s in b for f in b[s])
        exact = n_px = 0
        for s in rng.sample(sorted(b), min(sample, len(b))):
            f = rng.choice(b[s])
            want = resize(os.path.join(src_root, split, s, f))
            got = cv2.imread(os.path.join(dst_root, split, s, f))
            n_px += 1
            exact += got is not None and got.shape == (256, 256, 3) and np.array_equal(got, want)
        good = same and not nf_bad and not stray and zero == 0 and exact == n_px
        ok &= good
        print(f"  {split}: {len(b)} seqs, {sum(map(len, b.values()))} frames | same seqs+frame lists as 210x260: {same} | "
              f"index num_frames mismatches: {len(nf_bad)} of {len(idx)} | stray/tmp files: {len(stray)} | zero-byte: {zero} | "
              f"pixel-exact sample: {exact}/{n_px} -> {'OK' if good else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="PHOENIX-2014-T release root (read only)")
    ap.add_argument("--out-root", required=True, help="new root; frames go to <out-root>/features/fullFrame-256x256px")
    ap.add_argument("--index-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "CorrNet", "preprocess", "phoenix2014-T"))
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--sample", type=int, default=300, help="sequences per split for the pixel-exact check")
    a = ap.parse_args()

    src_root = os.path.join(a.release, "features", "fullFrame-210x260px")
    dst_root = os.path.join(a.out_root, "features", "fullFrame-256x256px")
    rel_real, out_real = os.path.realpath(a.release), os.path.realpath(a.out_root)
    if os.path.commonpath([rel_real, out_real]) == rel_real:
        sys.exit("ERROR: --out-root must not be inside the release folder")

    if not a.verify_only:
        # mirror the release layout around the new frames (symlinks into the read-only release)
        os.makedirs(os.path.join(a.out_root, "features"), exist_ok=True)
        for rel in ("annotations", "evaluation", os.path.join("features", "fullFrame-210x260px")):
            lp = os.path.join(a.out_root, rel)
            if not os.path.lexists(lp):
                os.symlink(os.path.join(a.release, rel), lp)
        for split in SPLITS:
            seqs = sorted(listing(src_root, split))
            jobs = [(os.path.join(src_root, split, s), os.path.join(dst_root, split, s)) for s in seqs]
            made = skipped = 0
            with Pool(a.procs) as pool:
                for i, (m, s) in enumerate(pool.imap_unordered(do_seq, jobs, chunksize=4), 1):
                    made += m; skipped += s
                    if i % 500 == 0 or i == len(jobs):
                        print(f"  {split}: {i}/{len(jobs)} seqs, {made} frames written, {skipped} already there", flush=True)

    print("verify:")
    sys.exit(0 if verify(src_root, dst_root, a.index_dir, a.sample) else 1)


if __name__ == "__main__":
    main()
