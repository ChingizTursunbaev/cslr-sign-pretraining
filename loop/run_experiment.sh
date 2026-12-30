#!/usr/bin/env bash
# loop/run_experiment.sh <config> <results_dir> [item]
#
# The ONE tested runner for a CorrNet experiment. loop/next_cmd.sh only calls this; it never
# carries training logic of its own. In order:
#   1. smoke test: same config on the 24-sentence smoke subset, 4 epochs, + a --phase test eval
#   2. GPU gate:   GPU=0 NEED_MB=<12000|48000> source loop/wait_for_gpu.sh (waits, never launches onto a
#                  busy card). 12000 MiB for frozen-head configs (feeder_args.datatype 'feature': cached
#                  features, peak 1.1-1.75 GB per run measured on E1a/E1c/E5), 48000 MiB for everything else
#                  (end-to-end ResNet18 'video' runs peaked at 39-46 GB on E1b/E1d).
#   3. full run:   printf "n\n" | python main.py   (CorrNet/main.py:29 input(); never 'y' = rmtree)
#   4. test eval:  --phase test on work_dir/_best_model.pt (re-scores dev, scores test once)
#   5. metrics.json
#
#   <config>       CorrNet config (e.g. configs/journal/e1a_signrep_frozen_p15_csl_s3.yaml). Copied
#                  to <results_dir>/config.yaml with ONLY the work_dir line rewritten.
#   <results_dir>  results/journal/{YYYYMMDD}_{exp}_s{seed}, a real date, seed == random_seed.
#   [item]         optional STATUS.md item label, stored in metrics.json.
#
# No resume logic. Folders are never reused or overwritten: if <results_dir> exists (an
# interrupted attempt), the run starts from scratch in the first free {exp}_r2, _r3, ...
# If any folder of the series already holds metrics.json, the run is finished: print
# ALREADY FINISHED and exit 0 without running anything (so a multi-seed next_cmd.sh can be re-run).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0          # GPU 0 is ours. GPU 1 is NOT. Torch then sees it as device 0.
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)                         # real NVMe path, never the /path/to/repo symlink

die() { echo "ERROR: $*" >&2; exit 1; }

[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_experiment.sh <config> <results_dir> [item]"
CONFIG=$1
RES=${2%/}
ITEM=${3:-}
COMMIT=$(git rev-parse HEAD)
GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no)" ] && echo false || echo true)

# ---------------- argument checks (before anything is created) ----------------
[ -f "$CONFIG" ] || die "config '$CONFIG' not found"
[ "$(dirname "$RES")" = results/journal ] || die "results_dir must be results/journal/<name>, got '$RES'"
NAME=$(basename "$RES")
[[ "$NAME" =~ ^([0-9]{8})_([A-Za-z0-9_-]+)_s([0-9]+)$ ]] ||
  die "results_dir name must be {YYYYMMDD}_{exp}_s{seed} with a real date, got '$NAME'"
DATE=${BASH_REMATCH[1]} EXP=${BASH_REMATCH[2]} SEED=${BASH_REMATCH[3]}
[ "$(date -d "$DATE" +%Y%m%d 2>/dev/null)" = "$DATE" ] || die "'$DATE' in '$NAME' is not a valid date"
[[ "$EXP" =~ _r[0-9]+$ ]] && die "do not pass an _rN suffix ('$NAME'); the runner numbers retries itself"

CFG_SEED=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["random_seed"])' "$CONFIG")
[ "$CFG_SEED" = "$SEED" ] || die "results_dir says seed $SEED but $CONFIG has random_seed $CFG_SEED"
for key in work_dir dataset num_epoch; do
  [ "$(grep -c "^$key:" "$CONFIG")" -eq 1 ] || die "$CONFIG must have exactly one top-level '$key:' line"
done
DATATYPE=$(python -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])).get("feeder_args") or {}).get("datatype"))' "$CONFIG")
# GPU gate size (human decisions 2026-10-20): frozen heads read cached features and peak at ~1.75 GB,
# so they need 12 GB free; end-to-end (video) peaked at 39-46 GB, so it and anything unknown need 48 GB.
if [ "$DATATYPE" = feature ]; then NEED_MB=12000; else NEED_MB=48000; fi
# Per-runner override (human decision 2026-10-30, E7): loop/run_ft_experiment.sh sets NEED_MB_OVERRIDE=16000 for the
# 3-block fine-tuning runs (measured peak 6.2 GB, up to ~8 GB on full-length videos).
[ -n "${NEED_MB_OVERRIDE:-}" ] && NEED_MB=$NEED_MB_OVERRIDE
DATASET=$(sed -n 's/^dataset: *//p' "$CONFIG")
case "$DATASET" in                     # 24-sentence smoke subsets that exist in CorrNet/preprocess
  CSL-Daily-srft*) SMOKE_DATASET=CSL-Daily-srft-smoke ;;
  CSL-Daily*)      SMOKE_DATASET=CSL-Daily-signrep-smoke ;;
  phoenix2014-T*)  SMOKE_DATASET=phoenix2014-T-smoke ;;
  phoenix2014*)    SMOKE_DATASET=phoenix2014-smoke ;;
  *)               die "no smoke subset for dataset '$DATASET'" ;;
esac

# Series = {DATE}_{EXP}_s{SEED} and its retries {DATE}_{EXP}_rN_s{SEED}. Finished if any has metrics.json.
series() { find results/journal -maxdepth 1 -mindepth 1 -type d -regextype posix-extended \
             -regex "results/journal/$1(_r[0-9]+)?_s$2" | sort; }
for d in $(series "${DATE}_${EXP}" "$SEED"); do
  if [ -e "$d/metrics.json" ]; then
    echo "ALREADY FINISHED: $d/metrics.json exists - not running $NAME again"
    exit 0
  fi
done

# First free folder of a series: {base}_s{seed}, then {base}_r2_s{seed}, _r3, ...
pick_out() {
  local base=$1 out="results/journal/$1_s$SEED" i=2
  while [ -e "$out" ]; do out="results/journal/${base}_r${i}_s$SEED"; i=$((i + 1)); done
  echo "$out"
}

# Copy CONFIG into $1/config.yaml; rewrite work_dir (and, for the smoke, dataset + num_epoch).
# Every other line must equal CONFIG byte for byte.
write_config() {
  local out=$1 smoke=$2 changed='^work_dir:'
  [ ! -e "$out" ] || die "$out already exists, refusing to overwrite"
  mkdir -p "$out"                      # the results folder only; main.py creates work_dir
  if [ "$smoke" = yes ]; then
    sed -e "s#^work_dir: .*#work_dir: $ROOT/$out/work_dir/#" \
        -e "s#^dataset: .*#dataset: $SMOKE_DATASET#" -e "s#^num_epoch: .*#num_epoch: 4#" "$CONFIG" > "$out/config.yaml"
    changed='^(work_dir|dataset|num_epoch):'
  else
    sed "s#^work_dir: .*#work_dir: $ROOT/$out/work_dir/#" "$CONFIG" > "$out/config.yaml"
  fi
  diff <(grep -vE "$changed" "$CONFIG") <(grep -vE "$changed" "$out/config.yaml") > /dev/null ||
    die "$out/config.yaml differs from $CONFIG outside the rewritten lines"
  grep -qx "work_dir: $ROOT/$out/work_dir/" "$out/config.yaml" || die "work_dir not rewritten in $out/config.yaml"
}

# Run main.py from CorrNet/ with 'n' piped in. Log to $1, die with its tail on failure.
run_main() {
  local log=$1; shift
  if ! (cd CorrNet && printf "n\n" | python main.py "$@") > "$log" 2>&1; then
    echo "ERROR: main.py $* failed; tail of $log:" >&2
    tail -n 40 "$log" >&2
    exit 1
  fi
}

# Every 5 min: who is on GPU 0. A pid whose command line does not contain this run's config is "other".
sample_gpu() {
  set +e
  local cfg=$1 pid mem
  while :; do
    nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] || continue
      if ps -o args= -p "$pid" 2>/dev/null | grep -qF "$cfg"; then
        echo "$(date +%s) $pid $mem ours"
      else
        echo "$(date +%s) $pid $mem other"
      fi
    done
    sleep 300
  done
}

# metrics.json from the CorrNet logs. Args: out kind eval_ckpt gate_shared procs_log smoke_dir
write_metrics() {
  OUT=$1 KIND=$2 EVAL_CKPT=$3 SHARED=$4 PROCS=$5 SMOKE_DIR=$6 \
  BASE_CONFIG=$CONFIG DATE=$DATE COMMIT=$COMMIT GIT_DIRTY=$GIT_DIRTY ITEM=$ITEM \
  python - <<'PY'
import json, os, re, sys, yaml
E = os.environ
out, kind = E["OUT"], E["KIND"]
smoke = kind == "smoke_test"
if os.path.exists(f"{out}/metrics.json"):
    sys.exit(f"ERROR: {out}/metrics.json already exists, refusing to overwrite")
cfg = yaml.safe_load(open(f"{out}/config.yaml"))
log = open(f"{out}/work_dir/log.txt").read()
n = cfg["num_epoch"]
devs = [float(x) for x in re.findall(r"Dev WER: ([\d.]+)%", log)]
secs = [int(m) * 60 + int(s) for m, s in re.findall(r"Epoch \d+ costs (\d+) mins (\d+) seconds", log)]
if len(devs) != n or len(secs) != n:
    sys.exit(f"ERROR: {out}: expected {n} epochs, log.txt has {len(devs)} dev evals / {len(secs)} epoch timings")
best = min(devs); best_epoch = devs.index(best)   # main.py saves on a strict improvement: FIRST minimum
if not smoke:                                     # cross-check with main.py's own last Best_dev line
    b = re.findall(r"Best_dev: ([\d.]+), Epoch : (\d+)", log)
    if not b or (float(b[-1][0]), int(b[-1][1])) != (best, best_epoch):
        sys.exit(f"ERROR: {out}: Best_dev line {b[-1] if b else None} != parsed ({best}, {best_epoch})")

def wer(mode):
    m = re.findall(rf"Epoch 6667, {mode}\s+([\d.]+)%", open(f"{out}/test_eval/{mode}.txt").read())
    if len(m) != 1: sys.exit(f"ERROR: {out}/test_eval/{mode}.txt: expected 1 WER line, got {len(m)}")
    return float(m[0])
eval_dev, eval_test = wer("dev"), wer("test")

# Effective split sizes as the feeder reports them ("train N" etc.; len(info) - 1, see README.md)
sizes = {}
for mode, k in re.findall(r"^(train|dev|test) (\d+)$", open(f"{out}/train.log").read(), re.M):
    if sizes.setdefault(mode, int(k)) != int(k):
        sys.exit(f"ERROR: {out}/train.log reports two sizes for {mode}")
if set(sizes) != {"train", "dev", "test"}:
    sys.exit(f"ERROR: {out}/train.log: split sizes not found ({sizes})")

# shared if the gate saw another process at launch, or any sample saw a pid that is not this run
others = sorted({l.split()[1] for l in open(E["PROCS"]) if l.split()[-1:] == ["other"]}) \
    if os.path.exists(E["PROCS"]) else ["procs-log-missing"]
shared = E["SHARED"] != "false" or bool(others)

fa = cfg["feeder_args"]; c2d = cfg["model_args"].get("c2d_type")
cache = re.sub(r"_phoenixT?$", "", os.path.basename(str(fa.get("feature_root", "")).rstrip("/")))
ENC = {"signrep_features": "SignRep (frozen, projected cache)",
       "kinetics_latent_features": "Kinetics-MAE Hiera (frozen, latent cache)",
       "kinetics_sup_features": "K400-supervised Hiera (frozen, latent cache)",
       "resnet18_features": "ResNet18 (frozen cache)"}
if fa.get("datatype") == "feature":
    encoder = ENC.get(cache, f"{cache} (frozen cache)")
else:
    encoder = "ResNet18 (end-to-end)" if c2d == "resnet18" else f"{c2d} (datatype {fa.get('datatype')})"
mfrac = re.search(r"-p(\d+)$", cfg["dataset"])
frac = None if "smoke" in cfg["dataset"] else (int(mfrac.group(1)) / 100 if mfrac else 1.0)

m = {
    "exp": os.path.basename(out)[9:].rsplit("_s", 1)[0], "kind": kind, "date": E["DATE"],
    "item": None if smoke else (E["ITEM"] or None),
    "machine": "lab1", "gpu": "A100 80GB, physical device 0 (CUDA_VISIBLE_DEVICES=0, torch device 0)",
    "dataset": cfg["dataset"], "encoder": encoder, "label_fraction": frac,
    "seed": cfg["random_seed"], "num_epoch": n,
    "config": f"{out}/config.yaml", "base_config": E["BASE_CONFIG"], "results_path": out,
    "smoke_results_path": None if smoke else E["SMOKE_DIR"],
    "dev_wer_by_epoch": devs, "best_dev_wer": best, "best_epoch": best_epoch,
    "eval_checkpoint": E["EVAL_CKPT"],
    "eval_dev_wer": eval_dev, "dev_reproduced": None if smoke else abs(eval_dev - best) < 0.005,
    "test_wer": None if smoke else eval_test, "smoke_eval_test_wer": eval_test if smoke else None,
    "resumed_from_epoch": None,                   # the runner never resumes
    "effective_split_sizes": {k: sizes[k] for k in ("train", "dev", "test")},
    "shared_gpu": shared, "gate_shared_gpu": E["SHARED"], "other_gpu_pids_seen": others,
    # GPU-hours only from an unshared card: sum of the epoch timings in log.txt
    "gpu_hours": None if (shared or smoke) else round(sum(secs) / 3600, 3),
    "evaluate_tool": cfg["evaluate_tool"], "git_commit": E["COMMIT"], "git_dirty": E["GIT_DIRTY"] == "true",
}
json.dump(m, open(f"{out}/metrics.json", "w"), indent=2)
print(json.dumps({k: m[k] for k in ("exp", "kind", "best_dev_wer", "best_epoch", "eval_dev_wer", "test_wer",
                                    "dev_reproduced", "effective_split_sizes", "shared_gpu", "gpu_hours")}))
PY
}

echo "run_experiment: config=$CONFIG results=$RES item='$ITEM' git_commit=$COMMIT dirty=$GIT_DIRTY python=$(command -v python) datatype=$DATATYPE gpu_gate_need_mb=$NEED_MB"

# ---------------- 1) smoke test (no GPU gate: 24 sentences, seconds) ----------------
SMOKE=$(pick_out "${DATE}_smoke_${EXP}")
write_config "$SMOKE" yes
echo "SMOKE: $SMOKE"
run_main "$ROOT/$SMOKE/train.log" --config "$ROOT/$SMOKE/config.yaml" --device 0
# best_dev starts at 100.0 and a 4-epoch smoke stays >= 100, so no _best_model.pt: eval the latest
run_main "$ROOT/$SMOKE/test_eval.log" --config "$ROOT/$SMOKE/config.yaml" --device 0 \
  --phase test --load-weights "$ROOT/$SMOKE/work_dir/_latest_model.pt" --work-dir "$ROOT/$SMOKE/test_eval/"
: > "$SMOKE/gpu_procs.log"
write_metrics "$SMOKE" smoke_test "$SMOKE/work_dir/_latest_model.pt" false "$SMOKE/gpu_procs.log" ""
echo "SMOKE PASS: $SMOKE"

# ---------------- 2) GPU gate ----------------
OUT=$(pick_out "${DATE}_${EXP}")
write_config "$OUT" no
echo "RESULTS: $OUT"
export GPU=0 NEED_MB                   # NEED_MB set from feeder_args.datatype in the argument checks
source loop/wait_for_gpu.sh
printf 'SHARED_GPU=%s\nNEED_MB=%s\n' "$SHARED_GPU" "$NEED_MB" | tee "$OUT/gpu_gate.txt"

# ---------------- 3) full run ----------------
sample_gpu "$OUT/config.yaml" > "$OUT/gpu_procs.log" &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT
run_main "$ROOT/$OUT/train.log" --config "$ROOT/$OUT/config.yaml" --device 0
[ -f "$OUT/work_dir/_best_model.pt" ] || die "no _best_model.pt in $OUT/work_dir (dev WER never went below 100)"

# ---------------- 4) test-phase eval of the best-dev checkpoint ----------------
run_main "$ROOT/$OUT/test_eval.log" --config "$ROOT/$OUT/config.yaml" --device 0 \
  --phase test --load-weights "$ROOT/$OUT/work_dir/_best_model.pt" --work-dir "$ROOT/$OUT/test_eval/"
kill "$SAMPLER" 2>/dev/null || true

# ---------------- 5) metrics.json ----------------
write_metrics "$OUT" full_run "$OUT/work_dir/_best_model.pt" "$SHARED_GPU" "$OUT/gpu_procs.log" "$SMOKE"
echo "SHARED_GPU=$SHARED_GPU"
echo "DONE: $OUT/metrics.json"
