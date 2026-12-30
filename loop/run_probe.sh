#!/usr/bin/env bash
# loop/run_probe.sh <checkpoint> <results_dir> [item]
#
# The ONE tested runner for a Part C gloss probe on one checkpoint. In order:
#   1. checks:   results_dir and the dev-feature cache must be NEW
#   2. GPU gate: GPU=0 NEED_MB=16000 source loop/wait_for_gpu.sh
#   3. check:    the checkpoint loads in the feature extractor (scripts/check_ckpt_loads.py)
#   4. extract:  CSL-Daily DEV features only (scripts/extract_ckpt_features.py: latent, same code
#                as data/kinetics_latent_features) into data/partC_probe/<name>/dev.partial;
#                verify 1077 files of (max(num_frames,16)-15, 768), finite; rename to .../dev
#   5. probe:    scripts/gloss_probe.py --mode dev-cv: the paper's Fig. 3a linear ridge readout
#                (first 250 rows, mean-pooled, standardized, ridge lambda 100, gloss-presence
#                macro-mAP), but trained AND scored on dev by 5-fold cross-validation, because only
#                dev features are extracted (the Fig. 3a protocol needs 12,000 train clips).
#                Values are therefore NOT comparable to the paper's 0.242/0.167; compare with the
#                dev-cv anchors in metrics.json, computed on the existing caches:
#                SignRep 0.1355, Kinetics-MAE (= the start checkpoint of P-A and P-B) 0.0325.
#                Variance (added 2026-10-21): map_cv_mean/std over 10 fold splits (probe noise) and
#                map_gloss_ci95/se (gloss bootstrap); per-clip scores in <results_dir>/probe_scores.npz for
#                paired comparisons of two checkpoints: scripts/probe_compare.py A.npz B.npz
#   6. metrics.json in <results_dir>
#
#   <results_dir>  results/journal/{YYYYMMDD}_{name} (no seed: the probe is deterministic)
# ALREADY FINISHED if <results_dir>/metrics.json exists; refuses if anything else of this probe exists.
# Test hooks (never set by the loop): PROBE_TEST_ROOT=<dir> puts results + cache under <dir>;
# PROBE_LIMIT=<n> extracts only the first n dev videos.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
export SSLCSLR_PROJ=$ROOT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

die() { echo "ERROR: $*" >&2; exit 1; }
[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_probe.sh <checkpoint> <results_dir> [item]"
CKPT=$1 RES=${2%/} ITEM=${3:-}
TEST_ROOT=${PROBE_TEST_ROOT:-} LIMIT=${PROBE_LIMIT:-0}
COMMIT=$(git rev-parse HEAD)
[ -f "$CKPT" ] || die "checkpoint '$CKPT' not found"
NAME=$(basename "$RES")
if [ -n "$TEST_ROOT" ]; then
  [ "$(dirname "$RES")" = "$TEST_ROOT" ] || die "in test mode results_dir must be $TEST_ROOT/<name>"
  CACHE=$TEST_ROOT/partC_probe/$NAME
else
  [ "$LIMIT" = 0 ] || die "PROBE_LIMIT is a test hook; it needs PROBE_TEST_ROOT"
  [ "$(dirname "$RES")" = results/journal ] || die "results_dir must be results/journal/<name>, got '$RES'"
  CACHE=data/partC_probe/$NAME
fi
[[ "$NAME" =~ ^([0-9]{8})_[A-Za-z0-9_-]+$ ]] || die "results_dir name must be {YYYYMMDD}_{name}, got '$NAME'"
DATE=${BASH_REMATCH[1]}
[ "$(date -d "$DATE" +%Y%m%d 2>/dev/null)" = "$DATE" ] || die "'$DATE' in '$NAME' is not a valid date"

if [ -e "$RES/metrics.json" ]; then
  echo "ALREADY FINISHED: $RES/metrics.json exists"; echo "RESULTS: $RES"; exit 0
fi
[ -e "$RES" ] && die "$RES exists without metrics.json; a human must inspect it"
[ -e "$CACHE" ] && die "$CACHE exists; caches are never overwritten"

mkdir -p "$RES"
echo "run_probe: ckpt=$CKPT results=$RES cache=$CACHE item='$ITEM' git_commit=$COMMIT"
echo "RESULTS: $RES"
export GPU=0 NEED_MB=16000
source loop/wait_for_gpu.sh
echo "SHARED_GPU=$SHARED_GPU" | tee "$RES/gpu_gate.txt"

python scripts/check_ckpt_loads.py "$CKPT" > "$RES/ckpt_check.json" 2> "$RES/ckpt_check.log" ||
  { cat "$RES/ckpt_check.json" >&2; die "checkpoint does not load in the feature extractor"; }

T0=$(date +%s)
LIMIT_ARG=(); [ "$LIMIT" = 0 ] || LIMIT_ARG=(--limit "$LIMIT")
mkdir -p "$CACHE"
python scripts/extract_ckpt_features.py --ckpt "$CKPT" --dataset csl --mode dev --out-root "$CACHE/partial" \
  "${LIMIT_ARG[@]}" > "$RES/extract_dev.log" 2>&1 || { tail -n 30 "$RES/extract_dev.log" >&2; die "dev extraction failed"; }
T1=$(date +%s)

CACHE=$CACHE LIMIT=$LIMIT python - <<'PY'
import os, sys
import numpy as np, torch
E = os.environ; cache, limit = E["CACHE"], int(E["LIMIT"])
info = np.load("CorrNet/preprocess/CSL-Daily/dev_info.npy", allow_pickle=True).item()
gd = np.load("CorrNet/preprocess/CSL-Daily/gloss_dict.npy", allow_pickle=True).item()
keys = sorted(k for k in info if isinstance(k, int))
if len(keys) != 1077:
    sys.exit(f"ERROR: CSL-Daily dev index has {len(keys)} entries, expected 1077")
keys = keys[:limit] if limit else keys
want = {f"{info[k]['fileid']}_features.npy": info[k] for k in keys}
part = f"{cache}/partial/dev"
files = set(os.listdir(part))
if files != set(want):
    sys.exit(f"ERROR: {len(files)} files in {part}, expected {len(want)}")
for fn, fi in want.items():
    d = np.load(f"{part}/{fn}", allow_pickle=True).item(); x = torch.as_tensor(d["features"])
    rows = max(int(fi["num_frames"]), 16) - 15
    lab = [gd[g][0] for g in fi["label"].split() if g in gd]
    if tuple(x.shape) != (rows, 768) or not bool(torch.isfinite(x).all()) or d["label"] != lab:
        sys.exit(f"ERROR: bad feature file {fn}: shape {tuple(x.shape)} (want ({rows}, 768))")
os.rename(part, f"{cache}/dev"); os.rmdir(f"{cache}/partial")
print(f"verified {len(want)} dev feature files -> {cache}/dev")
PY

python scripts/gloss_probe.py --mode dev-cv --dev "$CACHE/dev" --scores-out "$RES/probe_scores.npz" > "$RES/probe.json" 2> "$RES/probe.log" ||
  { cat "$RES/probe.log" >&2; die "probe failed"; }

RES=$RES CKPT=$CKPT CACHE=$CACHE ITEM=$ITEM DATE=$DATE COMMIT=$COMMIT SHARED=$SHARED_GPU T0=$T0 T1=$T1 \
LIMIT=$LIMIT TEST_ROOT=$TEST_ROOT python - <<'PY'
import hashlib, json, os
import torch
E = os.environ
probe = json.load(open(f"{E['RES']}/probe.json"))
ck = torch.load(E["CKPT"], map_location="cpu", weights_only=False)
h = hashlib.md5()
with open(E["CKPT"], "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
m = {"exp": os.path.basename(E["RES"])[9:], "kind": "gloss_probe", "date": E["DATE"], "item": E["ITEM"] or None,
     "checkpoint": E["CKPT"], "checkpoint_md5": h.hexdigest(),
     "checkpoint_clips_seen": ck.get("clips_seen") if isinstance(ck, dict) else None,
     "dev_feature_cache": f"{E['CACHE']}/dev", "probe": probe, "map": probe["map"],
     "map_shuffled": probe["map_shuffled"], "prevalence_floor": probe["prevalence_floor"],
     "map_cv_mean": probe["map_cv_mean"], "map_cv_std": probe["map_cv_std"],
     "map_gloss_ci95": probe["map_gloss_ci95"], "map_gloss_se": probe["map_gloss_se"],
     "scores_file": f"{E['RES']}/probe_scores.npz",
     "protocol": "dev-cv: paper Fig. 3a linear ridge (250 rows, mean-pool, standardize, lambda 100, "
                 "gloss-presence macro-mAP), 5-fold CV on CSL-Daily dev; NOT comparable to the paper's 0.242/0.167",
     "anchors_dev_cv": {"SignRep (data/signrep_features)": 0.1355,
                        "Kinetics-MAE latent = start checkpoint (data/kinetics_latent_features)": 0.0325},
     "limit": int(E["LIMIT"]) or None, "test": bool(E["TEST_ROOT"]),
     "extract_wall_hours": round((int(E["T1"]) - int(E["T0"])) / 3600, 3), "gate_shared_gpu": E["SHARED"],
     "git_commit": E["COMMIT"]}
json.dump(m, open(f"{E['RES']}/metrics.json", "w"), indent=2)
print(json.dumps({k: m[k] for k in ("exp", "checkpoint_clips_seen", "map", "map_cv_std", "map_gloss_ci95", "map_shuffled",
                                    "prevalence_floor")}))
PY
echo "DONE: $RES/metrics.json"
