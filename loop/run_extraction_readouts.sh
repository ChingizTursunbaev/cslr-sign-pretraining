#!/usr/bin/env bash
# loop/run_extraction_readouts.sh <checkpoint> <csl|phoenix> <cache_name> <results_dir> [item]
#
# B2 readout test (prereg/b2_matched_settings.md, A5): copy of loop/run_extraction_partC.sh (unchanged) that runs
# scripts/extract_ckpt_readouts.py, i.e. ONE extraction pass writing THREE caches:
#   data/<cache_name>          pooled latent (N, 768), bitwise the cache loop/run_extraction_partC.sh would write
#   data/<cache_name>_grid2x2  final-stage tokens, time-averaged, 2x2 spatial grid (N, 3072)
#   data/<cache_name>_stage3   third-stage tokens averaged (N, 384)
# Everything else (gate, checkpoint check, 2 shards, verification, publish after verification, metrics.json) is the
# Part C wrapper's, applied to each of the three caches. Original description:
#
# Part C copy of loop/run_extraction.sh (which stays untouched: the main loop uses it), generalized
# to ANY MAE checkpoint and to CSL-Daily / PHOENIX-2014 (the frozen-evaluation datasets). In order:
#   1. checks:   the cache data/<cache_name> must be NEW (neither it nor its .partial may exist);
#                cache_name must start with partC_
#   2. GPU gate: GPU=0 NEED_MB=28000 source loop/wait_for_gpu.sh (2 shards x ~12 GB + 4 GB margin)
#   3. check:    the checkpoint loads in the feature extractor (scripts/check_ckpt_loads.py)
#   4. extract:  scripts/extract_ckpt_features.py (unchanged extractor, kinetics backbone path,
#                latent features) for train/dev/test into data/<cache_name>.partial, each split as
#                SHARDS=2 parallel processes over disjoint videos (--shard s --num-shards 2: keys[s::2]).
#                Every video is still computed by the same code with the same per-video batching, so
#                the features are identical to a single-process run; the shards only fill the GPU time
#                one process leaves idle (frame loading, per-chunk syncs; human decision 2026-10-22).
#   5. verify:   file set == CorrNet index (CSL-Daily 18401/1077/1176, PHOENIX-2014 5671/540/629),
#                each (max(num_frames,16)-15, 768), finite, labels = gloss ids
#   6. publish:  rename .partial -> data/<cache_name> only after verification
#   7. metrics.json in <results_dir>
# Frozen heads on the cache: normal configs with feature_root = data/<cache_name>, run with
# loop/run_experiment.sh (the cache keeps the {train,dev,test}/<fileid>_features.npy layout).
#
# Per-cache lock; ALREADY FINISHED (with "RESULTS: <folder>") if the cache exists and a results
# folder of this cache has metrics.json. Interrupted runs leave .partial; a human must inspect it.
# Test hooks (never set by the loop): EXTRACT_TEST_ROOT=<dir>, EXTRACT_LIMIT=<n> (as run_extraction.sh; with
# shards, each shard extracts the first <n> of its own keys), EXTRACT_SHARDS=<n> (needs EXTRACT_TEST_ROOT).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
export SSLCSLR_PROJ=$ROOT
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

die() { echo "ERROR: $*" >&2; exit 1; }
[ $# -ge 4 ] && [ $# -le 5 ] || die "usage: loop/run_extraction_readouts.sh <checkpoint> <csl|phoenix> <cache_name> <results_dir> [item]"
CKPT=$1 DS=$2 CACHE_NAME=$3 RES=${4%/} ITEM=${5:-}
COMMIT=$(git rev-parse HEAD)
GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no)" ] && echo false || echo true)
TEST_ROOT=${EXTRACT_TEST_ROOT:-} LIMIT=${EXTRACT_LIMIT:-0} SHARDS=${EXTRACT_SHARDS:-2}

[ -f "$CKPT" ] || die "checkpoint '$CKPT' not found"
case "$DS" in
  csl)     PREP=CorrNet/preprocess/CSL-Daily   FRAMES=data/CSL-Daily_256x256px ;;
  phoenix) PREP=CorrNet/preprocess/phoenix2014 FRAMES=CorrNet/dataset/phoenix2014/features/fullFrame-256x256px ;;
  *) die "dataset must be csl or phoenix, got '$DS'" ;;
esac
[[ "$CACHE_NAME" =~ ^partC_[A-Za-z0-9_-]+$ ]] || die "cache_name must match partC_<name>, got '$CACHE_NAME'"
if [ -n "$TEST_ROOT" ]; then
  [ "$(dirname "$RES")" = "$TEST_ROOT" ] || die "in test mode results_dir must be $TEST_ROOT/<name>"
  CACHE=$TEST_ROOT/$CACHE_NAME
else
  [ "$LIMIT" = 0 ] || die "EXTRACT_LIMIT is a test hook; it needs EXTRACT_TEST_ROOT"
  [ -z "${EXTRACT_SHARDS:-}" ] || die "EXTRACT_SHARDS is a test hook; it needs EXTRACT_TEST_ROOT"
  [ "$(dirname "$RES")" = results/journal ] || die "results_dir must be results/journal/<name>, got '$RES'"
  CACHE=data/$CACHE_NAME
fi
NAME=$(basename "$RES")
[[ "$NAME" =~ ^([0-9]{8})_[A-Za-z0-9_-]+$ ]] || die "results_dir name must be {YYYYMMDD}_{name}, got '$NAME'"
DATE=${BASH_REMATCH[1]}
[ "$(date -d "$DATE" +%Y%m%d 2>/dev/null)" = "$DATE" ] || die "'$DATE' in '$NAME' is not a valid date"
[ -d "$FRAMES" ] || die "frame root $FRAMES missing"

LOCK=$(dirname "$CACHE")/.$CACHE_NAME.lock
exec 9> "$LOCK"
if ! flock -n 9; then
  echo "WAITING: another extraction holds $LOCK ($(date))"; flock 9; echo "lock acquired ($(date))"
fi
if [ -e "$RES/metrics.json" ] && [ -d "$CACHE" ] && [ -d "${CACHE}_grid2x2" ] && [ -d "${CACHE}_stage3" ]; then
  echo "ALREADY FINISHED: $RES/metrics.json and $CACHE exist"; echo "RESULTS: $RES"; exit 0
fi
if [ -d "$CACHE" ]; then
  for m in $(ls -d "$(dirname "$RES")"/*/metrics.json 2>/dev/null); do
    if python -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(m.get("cache") != sys.argv[2])' "$m" "$CACHE"; then
      echo "ALREADY FINISHED: $CACHE was extracted by $(dirname "$m")"; echo "RESULTS: $(dirname "$m")"; exit 0
    fi
  done
fi
for c in "$CACHE" "${CACHE}_grid2x2" "${CACHE}_stage3"; do
  [ -e "$c" ] && die "$c already exists; a cache is never overwritten"
  [ -e "$c.partial" ] && die "$c.partial exists (interrupted extraction); a human must inspect it"
done
[ -e "$RES" ] && die "$RES exists without a finished extraction; a human must inspect it"

mkdir -p "$RES"
cat > "$RES/config.yaml" <<EOF
# B2 readout extraction (written by loop/run_extraction_readouts.sh)
dataset: $DS
checkpoint: $CKPT
extractor: scripts/extract_ckpt_readouts.py (scripts/extract_signrep_features.py, kinetics backbone path; latent + grid2x2 + stage3)
frame_root: $FRAMES
cache: $CACHE
cache_grid2x2: ${CACHE}_grid2x2
cache_stage3: ${CACHE}_stage3
window: 16
stride: 1
limit: $LIMIT
shards: $SHARDS
EOF
echo "run_extraction_readouts: ckpt=$CKPT dataset=$DS cache=$CACHE results=$RES item='$ITEM' git_commit=$COMMIT"
echo "RESULTS: $RES"

sample_gpu() {
  set +e
  local tag=$1 pid mem
  while :; do
    nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] || continue
      if ps -o args= -p "$pid" 2>/dev/null | grep -qF "$tag"; then echo "$(date +%s) $pid $mem ours"
      else echo "$(date +%s) $pid $mem other"; fi
    done
    sleep 300
  done
}

export GPU=0 NEED_MB=28000
source loop/wait_for_gpu.sh
echo "SHARED_GPU=$SHARED_GPU" | tee "$RES/gpu_gate.txt"
python scripts/check_ckpt_loads.py "$CKPT" > "$RES/ckpt_check.json" 2> "$RES/ckpt_check.log" ||
  { cat "$RES/ckpt_check.json" >&2; die "checkpoint does not load in the feature extractor"; }

sample_gpu "$CACHE.partial" > "$RES/gpu_procs.log" 2>/dev/null 9>&- &   # its sleep must hold neither the lock nor pipes
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT
T0=$(date +%s)
LIMIT_ARG=(); [ "$LIMIT" = 0 ] || LIMIT_ARG=(--limit "$LIMIT")
for split in train dev test; do
  pids=()
  for s in $(seq 0 $((SHARDS - 1))); do
    log=$RES/extract_${split}_shard$s.log
    python scripts/extract_ckpt_readouts.py --ckpt "$CKPT" --dataset "$DS" --mode "$split" \
        --out-root "$CACHE.partial" --grid-root "${CACHE}_grid2x2.partial" --stage3-root "${CACHE}_stage3.partial" \
        --shard "$s" --num-shards "$SHARDS" "${LIMIT_ARG[@]}" > "$log" 2>&1 9>&- &
    pids+=($!)
  done
  fails=0
  for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
  for s in $(seq 0 $((SHARDS - 1))); do tail -n 1 "$RES/extract_${split}_shard$s.log"; done
  [ "$fails" -eq 0 ] || { echo "ERROR: $fails shard(s) of $split failed; tails:" >&2
                          for s in $(seq 0 $((SHARDS - 1))); do tail -n 20 "$RES/extract_${split}_shard$s.log" >&2; done; exit 1; }
done
T1=$(date +%s)
kill "$SAMPLER" 2>/dev/null || true

RES=$RES CACHE=$CACHE PREP=$PREP DS=$DS CKPT=$CKPT LIMIT=$LIMIT ITEM=$ITEM DATE=$DATE COMMIT=$COMMIT \
GIT_DIRTY=$GIT_DIRTY SHARED=$SHARED_GPU T0=$T0 T1=$T1 TEST_ROOT=$TEST_ROOT SHARDS=$SHARDS python - <<'PY'
import hashlib, json, os, sys
import numpy as np, torch
E = os.environ
cache, prep, limit = E["CACHE"], E["PREP"], int(E["LIMIT"])
CACHES = {"latent": (cache, 768), "grid2x2": (cache + "_grid2x2", 3072), "stage3": (cache + "_stage3", 384)}
shards = int(E["SHARDS"])
FULL = {"csl": {"train": 18401, "dev": 1077, "test": 1176}, "phoenix": {"train": 5671, "dev": 540, "test": 629}}[E["DS"]]
gd = np.load(f"{prep}/gloss_dict.npy", allow_pickle=True).item()
counts, expected, bad = {}, {}, []
for split, (rname, (cdir, dim)) in [(sp, r) for r in CACHES.items() for sp in ("train", "dev", "test")]:
    partial = cdir + ".partial"
    info = np.load(f"{prep}/{split}_info.npy", allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))
    if len(keys) != FULL[split]:
        sys.exit(f"ERROR: {prep}/{split}_info.npy has {len(keys)} samples, expected {FULL[split]}")
    if limit:   # the extractor shards first (keys[s::n]), then applies --limit within each shard
        keys = sorted(k for s in range(shards) for k in keys[s::shards][:limit])
    want = {f"{info[k]['fileid']}_features.npy": info[k] for k in keys}
    files = set(os.listdir(f"{partial}/{split}"))
    counts.setdefault(rname, {})[split], expected.setdefault(rname, {})[split] = len(files), len(want)
    if files != set(want):
        bad.append(f"{rname}/{split}: {len(files)} files, expected {len(want)}"); continue
    for fn, fi in want.items():
        d = np.load(f"{partial}/{split}/{fn}", allow_pickle=True).item(); x = torch.as_tensor(d["features"])
        rows = max(int(fi["num_frames"]), 16) - 15
        lab = [gd[g][0] for g in fi["label"].split() if g in gd]
        if tuple(x.shape) != (rows, dim):
            bad.append(f"{rname}/{split}/{fn}: shape {tuple(x.shape)}, expected ({rows}, {dim})")
        elif not bool(torch.isfinite(x).all()):
            bad.append(f"{rname}/{split}/{fn}: non-finite values")
        elif d["label"] != lab or not lab:
            bad.append(f"{rname}/{split}/{fn}: label mismatch")
if bad:
    sys.exit("ERROR: verification failed (caches left at *.partial):\n  " + "\n  ".join(bad[:20]))
if not limit:
    assert all(c == FULL for c in counts.values()), counts
for cdir, _ in CACHES.values():
    if os.path.exists(cdir):
        sys.exit(f"ERROR: {cdir} appeared during extraction; not overwriting it")
for cdir, _ in CACHES.values():
    os.rename(cdir + ".partial", cdir)
h = hashlib.md5()
with open(E["CKPT"], "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
others = sorted({int(l.split()[1]) for l in open(f"{E['RES']}/gpu_procs.log") if l.split()[3:4] == ["other"]})
shared = E["SHARED"] != "false" or bool(others)
hours = (int(E["T1"]) - int(E["T0"])) / 3600
m = {"exp": os.path.basename(E["RES"])[9:], "kind": "feature_extraction", "date": E["DATE"], "item": E["ITEM"] or None,
     "dataset": {"csl": "CSL-Daily", "phoenix": "phoenix2014"}[E["DS"]], "checkpoint": E["CKPT"],
     "checkpoint_md5": h.hexdigest(), "feature_key": "latent", "cache": cache, "split_counts": counts,
     "expected_counts": expected, "feature_dim": 768, "window": 16, "stride": 1,
     "readout_caches": {k: v[0] for k, v in CACHES.items()}, "readout_dims": {k: v[1] for k, v in CACHES.items()},
     "verified": "per cache: file set == index, shape (max(num_frames,16)-15, dim), finite, labels == gloss ids",
     "limit": limit or None, "shards": shards, "test": bool(E["TEST_ROOT"]), "shared_gpu": shared, "gate_shared_gpu": E["SHARED"],
     "other_gpu_pids_seen": others, "wall_hours": round(hours, 3), "gpu_hours": None if shared else round(hours, 3),
     "git_commit": E["COMMIT"], "git_dirty": E["GIT_DIRTY"] == "true"}
json.dump(m, open(f"{E['RES']}/metrics.json", "w"), indent=2)
print(json.dumps({k: m[k] for k in ("exp", "dataset", "cache", "split_counts", "checkpoint_md5", "shared_gpu")}))
PY
echo "SHARED_GPU=$SHARED_GPU"
echo "DONE: $RES/metrics.json"
