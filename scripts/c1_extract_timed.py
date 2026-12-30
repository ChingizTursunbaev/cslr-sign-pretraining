#!/usr/bin/env python3
"""C1 timing harness for feature extraction: runs an existing extractor UNCHANGED on the first --limit CSL-Daily train
videos and records per-video timers (frame loading, model forward, total incl. saving) to a JSONL file.

  --extractor signrep  scripts/extract_signrep_features.py, SignRep backbone, default feature key: the extractor that
                       built data/signrep_features (the frozen SignRep cache)
  --extractor fast     scripts/extract_ckpt_features.py's path (Part C): the same module with KINETICS_CKPT = --ckpt and
                       extract_one replaced by its GPU-windowing version, latent features

Neither script is modified: the module is loaded and its load_frames / extract_one are wrapped with timers at run time
(as extract_ckpt_features.py itself does). Features go to --out-root (inside the C1 results folder), never to data/.

Usage: c1_extract_timed.py --extractor signrep|fast [--ckpt PATH] --limit N --out-root DIR --timing FILE.jsonl
                           [--shard S --num-shards K]
"""
import argparse, importlib.util, json, os, sys, time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", required=True, choices=["signrep", "fast"])
    ap.add_argument("--ckpt")
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if os.path.exists(a.out_root + "/train") and os.listdir(a.out_root + "/train") and a.num_shards == 1:
        sys.exit(f"ERROR: {a.out_root}/train is not empty; a timing run must start from an empty folder")
    if os.path.exists(a.timing):
        sys.exit(f"ERROR: {a.timing} exists")
    os.environ.setdefault("SSLCSLR_PROJ", REPO)
    if a.extractor == "fast":
        if not a.ckpt or not os.path.isfile(a.ckpt):
            sys.exit("ERROR: --extractor fast needs an existing --ckpt")
        ecf = load("extract_ckpt_features")
        ex = ecf.load_extractor()
        ex.KINETICS_CKPT = os.path.abspath(a.ckpt)
        ex.extract_one = ecf.make_extract_one_gpu_windows(ex)
        extra = ["--backbone", "kinetics", "--feature-key", "latent"]
    else:
        ex = load("extract_signrep_features")
        extra = ["--backbone", "signrep"]

    log = open(a.timing, "w")
    cur = {}
    orig_load, orig_extract = ex.load_frames, ex.extract_one

    def load_frames(pattern):
        if cur:                                   # previous video finished (saved) -> write its record
            cur["t_end"] = time.time(); cur["t_total"] = cur["t_end"] - cur["t_start"]
            log.write(json.dumps(cur) + "\n"); log.flush()
            cur.clear()
        t0 = time.time()
        x = orig_load(pattern)
        cur.update(t_start=t0, video=pattern, t_load=time.time() - t0,
                   frames=None if x is None else int(x.shape[0]))
        return x

    def extract_one(model, x, **kw):
        torch.cuda.synchronize()
        t = time.time()
        y = orig_extract(model, x, **kw)          # ends with .cpu() of every chunk, i.e. synchronised
        torch.cuda.synchronize()
        cur.update(t_forward=time.time() - t, windows=int(y.shape[0]))
        return y

    ex.load_frames, ex.extract_one = load_frames, extract_one
    sys.argv = [sys.argv[0], "--mode", "train", "--dataset", "csl", "--limit", str(a.limit), "--shard", str(a.shard),
                "--num-shards", str(a.num_shards), "--out-root", a.out_root] + extra
    t_main = time.time()
    ex.main()
    if cur:
        cur["t_end"] = time.time(); cur["t_total"] = cur["t_end"] - cur["t_start"]
        log.write(json.dumps(cur) + "\n")
    log.write(json.dumps({"summary": True, "wall_s": time.time() - t_main, "extractor": a.extractor,
                          "ckpt": a.ckpt, "limit": a.limit, "shard": a.shard, "num_shards": a.num_shards}) + "\n")
    log.close()


if __name__ == "__main__":
    main()
