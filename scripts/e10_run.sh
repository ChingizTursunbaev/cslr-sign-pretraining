#!/usr/bin/env bash
# scripts/e10_run.sh <YYYYMMDD> <extract|heads>
#
# E10 (docs/E10_signrep_latent_phoenix_spec.md), BY HAND: frozen CorrNet heads on the released SignRep read at its
# POOLED LATENT on PHOENIX-2014 100% (the readout of the Part C arms; the readout-matched PHOENIX-2014 anchor).
#   extract  scripts/extract_signrep_features.py --dataset phoenix --backbone signrep --feature-key latent, train/dev/
#            test, 2 shards in parallel per split (disjoint videos), into <cache>.partial; verify (file set == index,
#            shape (max(num_frames,16)-15, 768), finite, labels == gloss ids); publish by rename; metrics.json in
#            results/journal/<date>_e10_extract_signrep_latent_phoenix. Never overwrites: refuses if the cache, its
#            .partial or a results folder without metrics.json exists ("a human must inspect"); ALREADY FINISHED if done.
#   heads    configs/journal/e10_signrep_latent_frozen_phoenix_s{0,1,2}.yaml through loop/run_experiment.sh (smoke,
#            12000 MiB gate, metrics.json), 3 in parallel -> results/journal/<date>_e10_signrep_latent_frozen_phoenix_s<h>
# Test hooks (extract only): E10_TEST_ROOT=<dir> puts cache and results under <dir>; E10_LIMIT=<n> extracts the first n
# videos of each shard and verifies against them.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
[ $# -eq 2 ] && [[ "$1" =~ ^[0-9]{8}$ ]] && [[ "$2" =~ ^(extract|heads)$ ]] || {
  echo "usage: scripts/e10_run.sh <YYYYMMDD> <extract|heads>" >&2; exit 2; }
D=$1
export CUDA_VISIBLE_DEVICES=0 SSLCSLR_PROJ=$ROOT
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
die() { echo "ERROR: $*" >&2; exit 1; }

if [ "$2" = heads ]; then
  [ -d data/signrep_latent_features_phoenix ] || die "cache data/signrep_latent_features_phoenix not published yet"
  for h in 0 1 2; do
    n=e10_signrep_latent_frozen_phoenix_s$h
    bash loop/run_experiment.sh "configs/journal/$n.yaml" "results/journal/${D}_$n" "E10 SignRep latent frozen PHOENIX-2014 head $h" \
      > "logs/${D}_$n.log" 2>&1 &
    sleep 60
  done
  rc=0; for j in $(jobs -p); do wait "$j" || rc=1; done
  [ $rc = 0 ] || die "a head run failed; see logs/${D}_e10_signrep_latent_frozen_phoenix_s*.log"
  echo "[$(date '+%F %T')] e10 heads done"; exit 0
fi

TEST_ROOT=${E10_TEST_ROOT:-} LIMIT=${E10_LIMIT:-0}
if [ -n "$TEST_ROOT" ]; then CACHE=$TEST_ROOT/signrep_latent_features_phoenix RES=$TEST_ROOT/${D}_e10_extract_signrep_latent_phoenix
else [ "$LIMIT" = 0 ] || die "E10_LIMIT needs E10_TEST_ROOT"
     CACHE=data/signrep_latent_features_phoenix RES=results/journal/${D}_e10_extract_signrep_latent_phoenix; fi
if [ -e "$RES/metrics.json" ] && [ -d "$CACHE" ]; then echo "ALREADY FINISHED: $RES/metrics.json"; echo "RESULTS: $RES"; exit 0; fi
[ -e "$CACHE" ] && die "$CACHE exists; a cache is never overwritten"
[ -e "$CACHE.partial" ] && die "$CACHE.partial exists: an earlier extraction was interrupted; a human must inspect it"
[ -e "$RES" ] && die "$RES exists without metrics.json; a human must inspect it"
COMMIT=$(git rev-parse HEAD)
GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no)" ] && echo false || echo true)
mkdir -p "$RES"
echo "e10 extract: cache=$CACHE results=$RES limit=$LIMIT git_commit=$COMMIT dirty=$GIT_DIRTY"
echo "RESULTS: $RES"
GPU=0 NEED_MB=28000 source loop/wait_for_gpu.sh      # 2 extractor processes x ~12 GB + 4 GB (as run_extraction_partC.sh)
echo "SHARED_GPU=$SHARED_GPU" | tee "$RES/gpu_gate.txt"
T0=$(date +%s)
LIM=(); [ "$LIMIT" = 0 ] || LIM=(--limit "$LIMIT")
OUT=$CACHE.partial; [[ "$OUT" = /* ]] || OUT=$ROOT/$OUT
for split in train dev test; do
  for s in 0 1; do
    nice -n 10 python scripts/extract_signrep_features.py --dataset phoenix --mode "$split" --backbone signrep \
      --feature-key latent --shard "$s" --num-shards 2 --out-root "$OUT" "${LIM[@]}" \
      > "$RES/extract_${split}_shard$s.log" 2>&1 &
  done
  rc=0; for j in $(jobs -p); do wait "$j" || rc=1; done
  [ $rc = 0 ] || { tail -n 20 "$RES"/extract_${split}_shard*.log >&2; die "extraction of $split failed"; }
  tail -qn 1 "$RES"/extract_${split}_shard*.log
done
T1=$(date +%s)
RES=$RES CACHE=$CACHE LIMIT=$LIMIT D=$D COMMIT=$COMMIT GIT_DIRTY=$GIT_DIRTY SHARED=$SHARED_GPU T0=$T0 T1=$T1 python - <<'PY'
import json, os, sys
import numpy as np
E = os.environ
partial, cache, limit, prep = E["CACHE"] + ".partial", E["CACHE"], int(E["LIMIT"]), "CorrNet/preprocess/phoenix2014"
gd = np.load(f"{prep}/gloss_dict.npy", allow_pickle=True).item()
counts, bad = {}, []
for split in ("train", "dev", "test"):
    info = np.load(f"{prep}/{split}_info.npy", allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))
    if limit:                                   # the first `limit` videos of each of the 2 shards
        keys = sorted(keys[0::2][:limit] + keys[1::2][:limit])
    want = {f"{info[k]['fileid']}_features.npy": info[k] for k in keys}
    files = set(os.listdir(f"{partial}/{split}"))
    counts[split] = len(files)
    if files != set(want):
        bad.append(f"{split}: {len(files)} files, expected {len(want)}"); continue
    for fn, fi in want.items():
        d = np.load(f"{partial}/{split}/{fn}", allow_pickle=True).item()
        x = np.asarray(d["features"])
        lab = [gd[g][0] for g in fi["label"].split() if g in gd]
        if x.shape != (max(int(fi["num_frames"]), 16) - 15, 768) or not np.isfinite(x).all() or list(d["label"]) != lab:
            bad.append(f"{split}/{fn}: shape {x.shape}, finite {np.isfinite(x).all()}, labels ok {list(d['label']) == lab}")
if bad:
    sys.exit("ERROR: verification failed, cache NOT published:\n  " + "\n  ".join(bad[:10]))
os.rename(partial, cache)
m = {"exp": "e10_extract_signrep_latent_phoenix", "kind": "feature_extraction", "date": E["D"],
     "item": "E10 SignRep pooled latent PHOENIX-2014", "dataset": "PHOENIX-2014", "cache": cache,
     "encoder": "released SignRep (signrep_ckpt.pt, md5 0a0d6e15), feature_key latent (pooled pre-projection, 768-d)",
     "script": "scripts/extract_signrep_features.py --dataset phoenix --backbone signrep --feature-key latent",
     "window": 16, "stride": 1, "shards": 2, "limit": limit, "split_counts": counts,
     "verified": "file set == index, shape (max(num_frames,16)-15, 768), finite, labels == gloss ids",
     "wall_hours": round((int(E["T1"]) - int(E["T0"])) / 3600, 3), "shared_gpu": E["SHARED"] != "false",
     "gpu_hours": None if E["SHARED"] != "false" else round((int(E["T1"]) - int(E["T0"])) / 3600, 3),
     "git_commit": E["COMMIT"], "git_dirty": E["GIT_DIRTY"] == "true"}
json.dump(m, open(f"{E['RES']}/metrics.json", "x"), indent=2)
print(json.dumps(m))
PY
echo "DONE: $RES/metrics.json"
