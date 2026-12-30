#!/usr/bin/env python3
"""Parse one C1 timing point (scripts/c1_timing.sh) into <dir>/timing.json. Never overwrites.

Kinds (from the point name):
  frozen_* / e2e_*   CorrNet work_dir/log.txt. Epoch k's time = timestamp of "Epoch k costs" minus that of
                     "Epoch k-1 costs" (1 s log resolution, no per-epoch truncation); its training part ends at epoch
                     k's "Mean training loss" line, the rest is dev evaluation + checkpoint saving. Epoch 0 (warm-up,
                     cuDNN autotune, first reads) is not counted. Reported: mean epoch s, mean train-only s, dev+save s.
  extract_*          videos_shard*.jsonl from scripts/c1_extract_timed.py: windows/s over the timed videos
                     (all shards together: total windows / (last video end - first video start), i.e. without model
                     loading), plus load / forward split.
  pretrain_*         <dir>/train/train_log.jsonl: steady-state clips/s from the logged (clips, elapsed_min) after
                     dropping the first 10% of log lines; median data_wait_frac.
"exclusive": no foreign PID on GPU 0 in gpu_samples.log (sampled every 10 s) AND not a smoke run. Host CPU idle
mean from host_load.log (mpstat 30 s).
"""
import argparse, datetime, glob, json, os, re, statistics as st, sys


def ts(line):
    m = re.match(r"\[ (\w{3} \w{3} +\d+ \d\d:\d\d:\d\d \d{4}) \]", line)
    return datetime.datetime.strptime(re.sub(" +", " ", m.group(1)), "%a %b %d %H:%M:%S %Y").timestamp() if m else None


def corrnet(d):
    lines = open(os.path.join(d, "work_dir", "log.txt")).read().splitlines()
    ends, train_end = {}, {}
    cur_train = None
    for l in lines:
        if "Mean training loss" in l:
            cur_train = ts(l)
        m = re.search(r"Epoch (\d+) costs", l)
        if m:
            k = int(m.group(1)); ends[k] = ts(l); train_end[k] = cur_train
    ks = sorted(ends)
    if len(ks) < 2:
        sys.exit(f"ERROR: {d}: fewer than 2 finished epochs in log.txt")
    ep, tr = [], []
    for k in ks[1:]:
        ep.append(ends[k] - ends[k - 1]); tr.append(train_end[k] - ends[k - 1])
    cfg = open(os.path.join(d, "config.yaml")).read()
    return {"epochs_timed": ks[1:], "epoch_s": ep, "epoch_s_mean": st.mean(ep), "train_s_mean": st.mean(tr),
            "dev_and_save_s_mean": st.mean(ep) - st.mean(tr),
            "epoch0_s": ends[ks[0]] - next(t for t in map(ts, lines) if t is not None),
            "dataset": re.search(r"^dataset: *(\S+)", cfg, re.M).group(1),
            "num_worker": int(re.search(r"^num_worker: *(\d+)", cfg, re.M).group(1))}


def extract(d):
    recs, summ = [], []
    for f in sorted(glob.glob(os.path.join(d, "videos_shard*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            (summ if r.get("summary") else recs).append(r)
    recs = [r for r in recs if r.get("windows")]
    if not recs:
        sys.exit(f"ERROR: {d}: no timed videos")
    win = sum(r["windows"] for r in recs)
    busy = sum(r["t_total"] for r in recs)
    # first video start -> last video end over all shards (they run in parallel): excludes model loading
    wall = max(r["t_end"] for r in recs) - min(r["t_start"] for r in recs)
    return {"videos": len(recs), "windows": win, "frames": sum(r["frames"] for r in recs),
            "shards": len(summ), "extractor": summ[0]["extractor"],
            "windows_per_s_wall": win / wall, "windows_per_s_busy": win / busy * len(summ),
            "load_frac": sum(r["t_load"] for r in recs) / busy, "forward_frac": sum(r["t_forward"] for r in recs) / busy,
            "wall_s": wall, "wall_s_incl_model_load": max(s["wall_s"] for s in summ)}


def pretrain(d):
    L = [json.loads(l) for l in open(os.path.join(d, "train", "train_log.jsonl"))]
    if len(L) < 5:
        sys.exit(f"ERROR: {d}: too few log lines")
    k = L[max(1, len(L) // 10):]
    first, last = k[0], k[-1]
    cps = (last["clips"] - first["clips"]) / ((last["elapsed_min"] - first["elapsed_min"]) * 60)
    cfg = json.load(open(os.path.join(d, "train", "config.json")))
    return {"clips_timed": last["clips"] - first["clips"], "clips_per_s": cps,
            "data_wait_frac_median": st.median(x.get("data_wait_frac", 0) for x in k),
            "objective": cfg.get("objective"), "reg_norm": cfg.get("reg_norm"), "corpus": cfg.get("corpus"),
            "workers": cfg.get("workers"), "batch": cfg.get("batch")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--point", required=True)
    ap.add_argument("--t-start", type=float, required=True)
    ap.add_argument("--t-end", type=float, required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--smoke", choices=["yes", "no"], required=True)
    a = ap.parse_args()
    out = os.path.join(a.dir, "timing.json")
    if os.path.exists(out):
        sys.exit(f"ERROR: {out} exists")
    kind = a.point.split("_")[0]
    res = {"frozen": corrnet, "e2e": corrnet, "extract": extract, "pretrain": pretrain}[kind](a.dir)
    other, own = set(), set()
    for l in open(os.path.join(a.dir, "gpu_samples.log")):
        p = l.split()
        if len(p) == 4:
            (own if p[3] == "own" else other).add(p[1])
    idle = []
    for l in open(os.path.join(a.dir, "host_load.log")):
        p = l.split()
        if len(p) > 3 and "all" in p and not p[0].startswith("Average"):
            idle.append(float(p[-1]))
    res.update({"point": a.point, "kind": kind, "smoke": a.smoke == "yes", "wall_s_job": a.t_end - a.t_start,
                "gpu": os.popen("nvidia-smi --id=0 --query-gpu=name --format=csv,noheader").read().strip(),
                "own_gpu_pids": sorted(own), "other_gpu_pids": sorted(other),
                "exclusive": a.smoke == "no" and not other, "host_cpu_idle_mean_pct": st.mean(idle) if idle else None,
                "commit": a.commit})
    with open(out, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
