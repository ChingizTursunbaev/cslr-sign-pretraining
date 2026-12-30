#!/usr/bin/env bash
# loop/run_pretrain.sh <corpus> <budget_clips> <seed> <results_dir> [item] [objective]
#
# The ONE tested runner for a Part C continued-pretraining run (EXTENSION_PLAN.md, Part C Phase 1).
# loop/next_cmd_partC.sh only calls this. In order:
#   1. checks:  results_dir and the checkpoint dir must be NEW (never overwritten, no resume)
#   2. GPU gate: GPU=0 NEED_MB=30000 source loop/wait_for_gpu.sh
#   3. train:   scripts/pretrain_continue.py with the Phase 1 recipe (identical for both corpora):
#               K400-MAE ckpt 50bd5631 + decoder, official Hiera pixel MAE, mask 0.9, batch 32,
#               AdamW lr 5e-5, warmup 5% then CONSTANT lr, checkpoints every 500k clips, bf16,
#               time-based 16 x 4/30 s clips, RRC 0.5-1 -> 224, no flip, ImageNet norm
#   4. checks:  no NaN/inf loss, clips done == budget, every expected checkpoint exists, and the
#               final checkpoint loads in the feature extractor (scripts/check_ckpt_loads.py)
#   5. metrics.json in <results_dir>
#
#   <corpus>       kinetics (P-A) | how2sign (P-B) | kinetics_handvisible (P-A', P-C: hand-visible Kinetics) |
#                  how2sign_matched (P-B', P-D': How2Sign subset of the same duration); docs/PC_spec.md option A.
#                  Opt-in: kinetics and how2sign are unchanged.
#   <budget_clips> multiple of 500000 (e.g. 3000000)
#   <seed>         pretraining seed
#   <results_dir>  results/journal/{YYYYMMDD}_{name}_s{seed}  (checkpoints: checkpoints/partC/<name of results_dir>/)
#   [item]         STATUS_partC.md item label, stored in metrics.json
#   [objective]    pixel (default; Phase 1 P-A/P-B) | signrep (Phase 2 P-D, how2sign only: SignRep objective,
#                  mask 0.8, no pixel decoder, everything else identical; docs/pD_objective_spec.md) |
#                  signrep-regmean (= signrep + --reg-norm mean: L_var, L_cov / 768; the P-D objective from
#                  2026-10-22 on, after the pilot failed and pre-registered diagnostic 1 passed) |
#                  pixel-m (B2, opt-in: pixel objective at P-D's settings = --mask-ratio 0.8 --pixel-pairs, i.e. 16 videos
#                  x 2 windows drawn by P-D's sampler; any corpus; prereg/b2_matched_settings.md)
#
# If <results_dir>/metrics.json exists: ALREADY FINISHED, exit 0. If <results_dir> or the checkpoint
# dir exists without it (an interrupted run): refuse; a human decides (no resume, no _rN retries:
# an 11 h run is not restarted from scratch automatically).
# CPU: dataloader workers = min(10, (idle cores - 16 - 1) / 1.6), at least 2, measured at launch
# (the host is shared; 16 cores stay free together with the main loop).
# Test hooks (never set by the loop): PRETRAIN_TEST_ROOT=<dir> puts results + checkpoints under
# <dir>; PRETRAIN_SAVE_EVERY=<clips> overrides 500000; PRETRAIN_WORKERS=<n> overrides the CPU rule.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0          # GPU 0 is ours. GPU 1 is NOT.
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
export SSLCSLR_PROJ=$ROOT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

die() { echo "ERROR: $*" >&2; exit 1; }

[ $# -ge 4 ] && [ $# -le 6 ] || die "usage: loop/run_pretrain.sh <kinetics|how2sign|kinetics_handvisible|how2sign_matched|how2sign_crop> <budget_clips> <seed> <results_dir> [item] [pixel|signrep|signrep-regmean|pixel-m]"
CORPUS=$1 BUDGET=$2 SEED=$3 RES=${4%/} ITEM=${5:-} OBJECTIVE=${6:-pixel}
TEST_ROOT=${PRETRAIN_TEST_ROOT:-}
SAVE_EVERY=${PRETRAIN_SAVE_EVERY:-500000}
COMMIT=$(git rev-parse HEAD)
GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no)" ] && echo false || echo true)

case "$CORPUS" in kinetics|how2sign|kinetics_handvisible|how2sign_matched|how2sign_crop) ;; *) die "corpus must be kinetics, how2sign, kinetics_handvisible, how2sign_matched or how2sign_crop, got '$CORPUS'" ;; esac
case "$OBJECTIVE" in
  pixel)           OBJ_ARGS=(--objective pixel) ;;
  signrep)         OBJ_ARGS=(--objective signrep) ;;
  signrep-regmean) OBJ_ARGS=(--objective signrep --reg-norm mean) ;;
  pixel-m)         OBJ_ARGS=(--objective pixel --mask-ratio 0.8 --pixel-pairs) ;;
  *) die "objective must be pixel, signrep, signrep-regmean or pixel-m, got '$OBJECTIVE'" ;; esac
[[ "$OBJECTIVE" =~ ^pixel(-m)?$ ]] || [ "$CORPUS" != how2sign_crop ] || die "objective $OBJECTIVE needs keypoints; how2sign_crop (crop arm) is pixel only"
[[ "$OBJECTIVE" =~ ^pixel(-m)?$ ]] || [ "$CORPUS" != kinetics ] || die "objective $OBJECTIVE needs a corpus with keypoints (how2sign, kinetics_handvisible, how2sign_matched)"
[[ "$BUDGET" =~ ^[0-9]+$ ]] && [ "$BUDGET" -gt 0 ] || die "budget must be a positive integer"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "seed must be an integer"
[ $((BUDGET % SAVE_EVERY)) -eq 0 ] || die "budget $BUDGET is not a multiple of the checkpoint interval $SAVE_EVERY"
[ $((SAVE_EVERY % 32)) -eq 0 ] || die "checkpoint interval must be a multiple of the batch size 32"
if [ -n "$TEST_ROOT" ]; then
  [ "$(dirname "$RES")" = "$TEST_ROOT" ] || die "in test mode results_dir must be $TEST_ROOT/<name>"
  CKDIR=$TEST_ROOT/checkpoints/$(basename "$RES")
else
  [ -z "${PRETRAIN_SAVE_EVERY:-}${PRETRAIN_WORKERS:-}" ] || die "PRETRAIN_SAVE_EVERY / PRETRAIN_WORKERS are test hooks; they need PRETRAIN_TEST_ROOT"
  [ "$(dirname "$RES")" = results/journal ] || die "results_dir must be results/journal/<name>, got '$RES'"
  CKDIR=checkpoints/partC/$(basename "$RES")
fi
NAME=$(basename "$RES")
[[ "$NAME" =~ ^([0-9]{8})_[A-Za-z0-9_-]+_s([0-9]+)$ ]] || die "results_dir name must be {YYYYMMDD}_{name}_s{seed}, got '$NAME'"
DATE=${BASH_REMATCH[1]}
[ "${BASH_REMATCH[2]}" = "$SEED" ] || die "results_dir says seed ${BASH_REMATCH[2]} but seed is $SEED"
[ "$(date -d "$DATE" +%Y%m%d 2>/dev/null)" = "$DATE" ] || die "'$DATE' in '$NAME' is not a valid date"

if [ -e "$RES/metrics.json" ]; then
  echo "ALREADY FINISHED: $RES/metrics.json exists - not training again"
  echo "RESULTS: $RES"
  exit 0
fi
[ -e "$RES" ] && die "$RES exists without metrics.json (interrupted run?); a human must inspect it"
[ -e "$CKDIR" ] && die "$CKDIR exists; checkpoints are never overwritten"

# CPU budget: workers from measured idle cores
if [ -n "${PRETRAIN_WORKERS:-}" ]; then
  WORKERS=$PRETRAIN_WORKERS
else
  IDLE=$(mpstat 5 1 | awk 'END {print $NF}')
  # nproc --all: plain nproc honours OMP_NUM_THREADS (exported as 2 above) and returned 2, so every run got
  # the 2-worker minimum (P1a/P1b, 2026-10-19..21: ~40-45 windows/s instead of ~74; data unchanged).
  WORKERS=$(python -c "import sys; idle = float(sys.argv[1]) * $(nproc --all) / 100; print(max(2, min(10, int((idle - 16 - 1) / 1.6))))" "$IDLE")
fi

mkdir -p "$RES"
echo "run_pretrain: corpus=$CORPUS budget=$BUDGET seed=$SEED results=$RES ckpt_dir=$CKDIR workers=$WORKERS item='$ITEM' git_commit=$COMMIT dirty=$GIT_DIRTY"
echo "RESULTS: $RES"

sample_gpu() {     # every 5 min: who is on GPU 0; a pid whose command line lacks this run's folder is "other"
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

export GPU=0 NEED_MB=30000
# Per-runner override (human decision 2026-11-03, P7): scripts/followup_run2.sh sets NEED_MB_OVERRIDE=28000 for P7
# pretraining (P-A seed 0 peaked at 14,196 MiB, gpu_procs.log); unset everywhere else, so the default stays 30000.
[ -n "${NEED_MB_OVERRIDE:-}" ] && NEED_MB=$NEED_MB_OVERRIDE
source loop/wait_for_gpu.sh
echo "SHARED_GPU=$SHARED_GPU" | tee "$RES/gpu_gate.txt"
sample_gpu "$RES/train" > "$RES/gpu_procs.log" 2>/dev/null &   # stderr closed: its sleep must not hold callers' pipes
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null || true' EXIT

T0=$(date +%s)
if ! nice -n 10 python scripts/pretrain_continue.py --corpus "$CORPUS" "${OBJ_ARGS[@]}" --budget-clips "$BUDGET" --seed "$SEED" \
      --batch 32 --schedule constant --save-every-clips "$SAVE_EVERY" --workers "$WORKERS" --log-every 20 \
      --out "$RES/train" --ckpt-dir "$CKDIR" > "$RES/train.log" 2>&1; then
  echo "ERROR: pretrain_continue.py failed; tail of $RES/train.log:" >&2
  tail -n 40 "$RES/train.log" >&2
  exit 1
fi
T1=$(date +%s)
kill "$SAMPLER" 2>/dev/null || true

echo "checking the final checkpoint in the feature extractor ..."
if ! python scripts/check_ckpt_loads.py "$CKDIR/last.pth" > "$RES/ckpt_check.json" 2> "$RES/ckpt_check.log"; then
  cat "$RES/ckpt_check.json" >&2
  die "final checkpoint $CKDIR/last.pth does not load in the feature extractor"
fi

OBJECTIVE=$OBJECTIVE RES=$RES CKDIR=$CKDIR CORPUS=$CORPUS BUDGET=$BUDGET SEED=$SEED SAVE_EVERY=$SAVE_EVERY ITEM=$ITEM DATE=$DATE \
COMMIT=$COMMIT GIT_DIRTY=$GIT_DIRTY SHARED=$SHARED_GPU T0=$T0 T1=$T1 WORKERS=$WORKERS TEST_ROOT=$TEST_ROOT \
python - <<'PY'
import hashlib, json, math, os, sys
E = os.environ
res, ckdir, budget, every = E["RES"], E["CKDIR"], int(E["BUDGET"]), int(E["SAVE_EVERY"])
tm = json.load(open(f"{res}/train/metrics.json"))
log = [json.loads(l) for l in open(f"{res}/train/train_log.jsonl")]
bad = [r["step"] for r in log if not math.isfinite(r["loss"])]
if bad:
    sys.exit(f"ERROR: non-finite loss at logged steps {bad[:5]}")
if tm["clips_seen"] != budget or tm["stopped_early"]:
    sys.exit(f"ERROR: clips done {tm['clips_seen']} != budget {budget} (stopped_early={tm['stopped_early']})")
expect = [f"{ckdir}/clips_{c}.pth" for c in range(every, budget + 1, every)] + [f"{ckdir}/last.pth"]
missing = [p for p in expect if not os.path.isfile(p)]
if missing:
    sys.exit(f"ERROR: missing checkpoints {missing}")
chk = json.load(open(f"{res}/ckpt_check.json"))
h = hashlib.md5()
with open(f"{ckdir}/last.pth", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
others = sorted({int(l.split()[1]) for l in open(f"{res}/gpu_procs.log") if l.split()[3:4] == ["other"]})
shared = E["SHARED"] != "false" or bool(others) or bool(tm.get("shared_gpu"))
hours = (int(E["T1"]) - int(E["T0"])) / 3600
m = {
    "exp": os.path.basename(res)[9:], "kind": "pretraining", "date": E["DATE"], "item": E["ITEM"] or None,
    "machine": "lab1", "gpu": "A100 80GB, physical device 0",
    "corpus": E["CORPUS"], "objective": E["OBJECTIVE"], "budget_clips": budget, "seed": int(E["SEED"]),
    "recipe": ("scripts/pretrain_continue.py --schedule constant, lr 5e-5 (8e-4*32/512), warmup 5%, batch 32, mask 0.9, "
               "K400-MAE 50bd5631 + decoder, official Hiera pixel MAE; see EXTENSION_PLAN.md Part C Phase 1")
              if E["OBJECTIVE"] == "pixel" else
              ("scripts/pretrain_continue.py --objective pixel --mask-ratio 0.8 --pixel-pairs --schedule constant, lr 5e-5 "
               "(8e-4*32/512), warmup 5%, batch 32 = 16 videos x 2 windows (P-D's sampler), mask 0.8, K400-MAE 50bd5631 + "
               "decoder, official Hiera pixel MAE; see prereg/b2_matched_settings.md")
              if E["OBJECTIVE"] == "pixel-m" else
              ("scripts/pretrain_continue.py --objective signrep" + (" --reg-norm mean" if E["OBJECTIVE"] == "signrep-regmean" else "")
               + " --schedule constant, lr 5e-5, warmup 5%, batch 32 = 16 videos x 2 windows, mask 0.8, K400-MAE 50bd5631, "
               "no pixel decoder; SignRep sign priors from "
               + ("How2Sign 2D OpenPose" if E["CORPUS"] in ("how2sign", "how2sign_matched") else "the OpenPose port on hand-visible Kinetics")
               + " + var + cov + adversarial style; see docs/pD_objective_spec.md"),
    "reg_norm": tm.get("reg_norm"),
    "max_gpu_mem_gb": tm.get("max_gpu_mem_gb"),
    "clips_done": tm["clips_seen"], "steps": tm["steps"],
    "first_logged_loss": tm["first_logged_loss"], "final_loss": tm["last_logged_loss"],
    "loss_curve": f"{res}/train/train_log.jsonl",
    "checkpoints": expect, "final_checkpoint_md5": h.hexdigest(), "final_checkpoint_loads": chk,
    "dataloader_workers": int(E["WORKERS"]), "clips_per_s_overall": tm["clips_per_s_overall"],
    "test": bool(E["TEST_ROOT"]),
    "shared_gpu": shared, "gate_shared_gpu": E["SHARED"], "other_gpu_pids_seen": others,
    "wall_hours": round(hours, 3), "gpu_hours": None if shared else round(hours, 3),
    "git_commit": E["COMMIT"], "git_dirty": E["GIT_DIRTY"] == "true",
}
json.dump(m, open(f"{res}/metrics.json", "w"), indent=2)
print(json.dumps({k: m[k] for k in ("exp", "corpus", "clips_done", "final_loss", "final_checkpoint_md5", "shared_gpu", "gpu_hours")}))
PY
echo "SHARED_GPU=$SHARED_GPU"
echo "DONE: $RES/metrics.json"
