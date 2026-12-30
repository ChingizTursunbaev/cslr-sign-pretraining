#!/usr/bin/env bash
# loop/run_extraction.sh <encoder> <results_dir> [item]
#
# The ONE tested runner for an E3 PHOENIX-2014T feature extraction. loop/next_cmd.sh only calls
# this; it never carries extraction logic of its own. In order:
#   1. checks:   the cache folder must be NEW (neither it nor <cache>.partial may exist)
#   2. GPU gate: GPU=0 NEED_MB=30000 source loop/wait_for_gpu.sh (same gate as training)
#   3. extract:  scripts/extract_signrep_features.py --dataset phoenixT, train/dev/test,
#                into <cache>.partial (never into an existing folder)
#   4. verify:   7096/519/642 files, each (max(num_frames,16)-15, 768), finite, labels = gloss ids
#   5. publish:  rename <cache>.partial -> <cache> (only after verification passed)
#   6. metrics.json in <results_dir>
#
#   <encoder>      signrep          -> --backbone signrep  --feature-key features -> data/signrep_features_phoenixT
#                  kinetics_latent  -> --backbone kinetics --feature-key latent   -> data/kinetics_latent_features_phoenixT
#                  kinetics_sup     -> --backbone k400_sup --feature-key latent   -> data/kinetics_sup_features_phoenixT
#   <results_dir>  results/journal/{YYYYMMDD}_e3_{encoder}_phoenixT (real date; no seed: frozen
#                  encoder, deterministic)
#   [item]         optional STATUS.md item label, stored in metrics.json.
#
# No resume and no retry folders: an interrupted extraction leaves <cache>.partial and
# <results_dir> without metrics.json, and every later call refuses until a human looks at it.
# If <cache> exists and <results_dir>/metrics.json (or the metrics.json of another
# {date}_e3_<encoder>_phoenixT folder that names this cache) exists, print ALREADY FINISHED and
# "RESULTS: <that folder>" and exit 0. A per-encoder lock (<cache dir>/.<cache name>.lock) makes
# a second call wait while an extraction of the same encoder is still running.
#
# Test hooks (never set by the loop): EXTRACT_TEST_ROOT=<dir> puts the cache AND the results
# folder under <dir> (results_dir may then be <dir>/<name>), EXTRACT_LIMIT=<n> extracts only the
# first n videos per split and verifies against min(n, split size).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0          # GPU 0 is ours. GPU 1 is NOT. Torch then sees it as device 0.
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)                         # real NVMe path, never the /path/to/repo symlink
export SSLCSLR_PROJ=$ROOT
# CPU budget (shared host, leave >= 16 of 72 cores free): cap torch/OpenCV CPU threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

die() { echo "ERROR: $*" >&2; exit 1; }

[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_extraction.sh <signrep|kinetics_latent|kinetics_sup> <results_dir> [item]"
ENC=$1
RES=${2%/}
ITEM=${3:-}
COMMIT=$(git rev-parse HEAD)
GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no)" ] && echo false || echo true)
TEST_ROOT=${EXTRACT_TEST_ROOT:-}
LIMIT=${EXTRACT_LIMIT:-0}

case "$ENC" in
  signrep)         BACKBONE=signrep  KEY=features ;;
  kinetics_latent) BACKBONE=kinetics KEY=latent ;;
  kinetics_sup)    BACKBONE=k400_sup KEY=latent ;;
  *) die "encoder must be signrep, kinetics_latent or kinetics_sup, got '$ENC'" ;;
esac
CACHE_NAME=${ENC}_features_phoenixT

# ---------------- argument checks (before anything is created) ----------------
if [ -n "$TEST_ROOT" ]; then
  [ -d "$TEST_ROOT" ] || die "EXTRACT_TEST_ROOT '$TEST_ROOT' is not a directory"
  CACHE=$TEST_ROOT/$CACHE_NAME
  [ "$(dirname "$RES")" = "$TEST_ROOT" ] || die "in test mode results_dir must be $TEST_ROOT/<name>"
else
  [ "$LIMIT" = 0 ] || die "EXTRACT_LIMIT is a test hook; it needs EXTRACT_TEST_ROOT"
  CACHE=data/$CACHE_NAME
  [ "$(dirname "$RES")" = results/journal ] || die "results_dir must be results/journal/<name>, got '$RES'"
fi
NAME=$(basename "$RES")
[[ "$NAME" =~ ^([0-9]{8})_e3_${ENC}_phoenixT$ ]] ||
  die "results_dir name must be {YYYYMMDD}_e3_${ENC}_phoenixT, got '$NAME'"
DATE=${BASH_REMATCH[1]}
[ "$(date -d "$DATE" +%Y%m%d 2>/dev/null)" = "$DATE" ] || die "'$DATE' in '$NAME' is not a valid date"

# One extraction per encoder at a time: a second call (e.g. the loop's E3 item while a manual run
# of the same encoder is still going) blocks here until the first one ends, then re-checks.
LOCK=$(dirname "$CACHE")/.$CACHE_NAME.lock
exec 9> "$LOCK"
if ! flock -n 9; then
  echo "WAITING: another extraction of $ENC holds $LOCK - waiting for it to finish ($(date))"
  flock 9
  echo "lock acquired ($(date))"
fi

if [ -e "$RES/metrics.json" ] && [ -d "$CACHE" ]; then
  echo "ALREADY FINISHED: $RES/metrics.json and $CACHE exist - not extracting again"
  echo "RESULTS: $RES"
  exit 0
fi
# Finished by an earlier call with another date (e.g. run by hand alongside the loop): the cache
# exists and a results folder of this encoder has a metrics.json that names exactly this cache.
if [ -d "$CACHE" ]; then
  for m in $(ls -d "$(dirname "$RES")"/*_e3_"${ENC}"_phoenixT/metrics.json 2>/dev/null); do
    if python -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(m.get("cache") != sys.argv[2])' "$m" "$CACHE"; then
      echo "ALREADY FINISHED: $CACHE was extracted by $(dirname "$m") - not extracting again"
      echo "RESULTS: $(dirname "$m")"
      exit 0
    fi
  done
fi
[ -e "$CACHE" ] && die "$CACHE already exists; a cache is never overwritten (and $RES has no metrics.json)"
[ -e "$CACHE.partial" ] && die "$CACHE.partial exists: an earlier extraction was interrupted. A human must inspect it; it is never reused or overwritten"
[ -e "$RES" ] && die "$RES exists without a finished extraction; a human must inspect it"

PREP=CorrNet/preprocess/phoenix2014-T
FRAMES=CorrNet/dataset/phoenix2014-T/features/fullFrame-256x256px
[ -d "$FRAMES" ] || die "frame root $FRAMES missing"
for s in train dev test; do [ -f "$PREP/${s}_info.npy" ] || die "$PREP/${s}_info.npy missing"; done

mkdir -p "$RES"
cat > "$RES/config.yaml" <<EOF
# E3 feature extraction (written by loop/run_extraction.sh)
dataset: phoenix2014-T
encoder: $ENC
backbone: $BACKBONE
feature_key: $KEY
script: scripts/extract_signrep_features.py
frame_root: $FRAMES
cache: $CACHE
window: 16
stride: 1
limit: $LIMIT
EOF
echo "run_extraction: encoder=$ENC cache=$CACHE results=$RES item='$ITEM' git_commit=$COMMIT dirty=$GIT_DIRTY"
echo "RESULTS: $RES"

# Every 5 min: who is on GPU 0. A pid whose command line does not contain this cache path is "other".
sample_gpu() {
  set +e
  local tag=$1 pid mem
  while :; do
    nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] || continue
      if ps -o args= -p "$pid" 2>/dev/null | grep -qF "$tag"; then
        echo "$(date +%s) $pid $mem ours"
      else
        echo "$(date +%s) $pid $mem other"
      fi
    done
    sleep 300
  done
}

# ---------------- 2) GPU gate ----------------
export GPU=0 NEED_MB=30000
source loop/wait_for_gpu.sh
echo "SHARED_GPU=$SHARED_GPU" | tee "$RES/gpu_gate.txt"

# ---------------- 3) extraction into <cache>.partial ----------------
sample_gpu "$CACHE.partial" > "$RES/gpu_procs.log" 9>&- &   # 9>&-: its sleep must not hold the lock
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT
T0=$(date +%s)
LIMIT_ARG=()
[ "$LIMIT" = 0 ] || LIMIT_ARG=(--limit "$LIMIT")
for split in train dev test; do
  log=$RES/extract_$split.log
  if ! python scripts/extract_signrep_features.py --dataset phoenixT --mode "$split" \
        --backbone "$BACKBONE" --feature-key "$KEY" --out-root "$CACHE.partial" "${LIMIT_ARG[@]}" > "$log" 2>&1; then
    echo "ERROR: extraction of $split failed; tail of $log:" >&2
    tail -n 40 "$log" >&2
    exit 1
  fi
  tail -n 1 "$log"
done
T1=$(date +%s)
kill "$SAMPLER" 2>/dev/null || true

# ---------------- 4-6) verify, publish, metrics.json ----------------
RES=$RES CACHE=$CACHE PREP=$PREP ENC=$ENC BACKBONE=$BACKBONE KEY=$KEY LIMIT=$LIMIT ITEM=$ITEM \
DATE=$DATE COMMIT=$COMMIT GIT_DIRTY=$GIT_DIRTY SHARED=$SHARED_GPU T0=$T0 T1=$T1 TEST_ROOT=$TEST_ROOT \
python - <<'PY'
import hashlib, json, os, sys
import numpy as np
import torch
E = os.environ
partial, cache, prep, limit = E["CACHE"] + ".partial", E["CACHE"], E["PREP"], int(E["LIMIT"])
FULL = {"train": 7096, "dev": 519, "test": 642}
gd = np.load(f"{prep}/gloss_dict.npy", allow_pickle=True).item()
counts, expected, bad = {}, {}, []
for split in ("train", "dev", "test"):
    info = np.load(f"{prep}/{split}_info.npy", allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))
    if len(keys) != FULL[split]:
        sys.exit(f"ERROR: {prep}/{split}_info.npy has {len(keys)} samples, expected {FULL[split]}")
    keys = keys[:limit] if limit else keys
    want = {f"{info[k]['fileid']}_features.npy": info[k] for k in keys}
    files = set(os.listdir(f"{partial}/{split}"))
    counts[split], expected[split] = len(files), len(want)
    if files != set(want):
        bad.append(f"{split}: {len(files)} files, expected {len(want)}; "
                   f"missing {sorted(set(want) - files)[:3]}, stray {sorted(files - set(want))[:3]}")
        continue
    for fn, fi in want.items():
        d = np.load(f"{partial}/{split}/{fn}", allow_pickle=True).item()
        x = torch.as_tensor(d["features"])
        rows = max(int(fi["num_frames"]), 16) - 15
        lab = [gd[g][0] for g in fi["label"].split() if g in gd]
        if tuple(x.shape) != (rows, 768):
            bad.append(f"{split}/{fn}: shape {tuple(x.shape)}, expected ({rows}, 768)")
        elif not bool(torch.isfinite(x).all()):
            bad.append(f"{split}/{fn}: non-finite values")
        elif d["label"] != lab or not lab:
            bad.append(f"{split}/{fn}: label mismatch")
if bad:
    sys.exit("ERROR: verification failed (cache left at " + partial + "):\n  " + "\n  ".join(bad[:20]))
if not limit:
    assert counts == FULL, counts
if os.path.exists(cache):
    sys.exit(f"ERROR: {cache} appeared during extraction; not overwriting it")
os.rename(partial, cache)

ck = {"signrep": "signrep_ckpt.pt", "kinetics": "kinetics_mae_hiera_base_16x224.pth",
      "k400_sup": "hiera_base_16x224.mae_k400_ft_k400.safetensors"}[E["BACKBONE"]]
ckp = f"checkpoints/pretrained_encoders/{ck}"
h = hashlib.md5()
with open(ckp, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
others = []
procs = f"{E['RES']}/gpu_procs.log"
for line in open(procs):
    p = line.split()
    if len(p) == 4 and p[3] == "other":
        others.append(int(p[1]))
shared = E["SHARED"] != "false" or bool(others)
hours = (int(E["T1"]) - int(E["T0"])) / 3600
ENCODER = {"signrep": "SignRep (frozen, projected)", "kinetics_latent": "Kinetics-MAE Hiera (frozen, latent)",
           "kinetics_sup": "K400-supervised Hiera (frozen, latent)"}[E["ENC"]]
m = {
    "exp": os.path.basename(E["RES"])[9:], "kind": "feature_extraction", "date": E["DATE"],
    "item": E["ITEM"] or None, "machine": "lab1",
    "gpu": "A100 80GB, physical device 0 (CUDA_VISIBLE_DEVICES=0, torch device 0)",
    "dataset": "phoenix2014-T", "encoder": ENCODER, "backbone": E["BACKBONE"], "feature_key": E["KEY"],
    "checkpoint": ckp, "checkpoint_md5": h.hexdigest(),
    "cache": cache, "split_counts": counts, "expected_counts": expected,
    "feature_dim": 768, "window": 16, "stride": 1,
    "verified": "file set == index, shape (max(num_frames,16)-15, 768), finite, labels == gloss ids",
    "limit": limit or None, "test": bool(E["TEST_ROOT"]),
    "shared_gpu": shared, "gate_shared_gpu": E["SHARED"], "other_gpu_pids_seen": sorted(set(others)),
    "wall_hours": round(hours, 3),
    # GPU-hours only from an unshared card
    "gpu_hours": None if shared else round(hours, 3),
    "git_commit": E["COMMIT"], "git_dirty": E["GIT_DIRTY"] == "true",
}
json.dump(m, open(f"{E['RES']}/metrics.json", "w"), indent=2)
print(json.dumps({k: m[k] for k in ("exp", "kind", "cache", "split_counts", "checkpoint_md5", "shared_gpu", "gpu_hours")}))
PY
echo "SHARED_GPU=$SHARED_GPU"
echo "DONE: $RES/metrics.json"
