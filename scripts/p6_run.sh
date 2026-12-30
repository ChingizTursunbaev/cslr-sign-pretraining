#!/usr/bin/env bash
# scripts/p6_run.sh <YYYYMMDD> train|probe|all
#
# P6 mask/batch confound (docs/P6_mask_confound_spec.md; STATUS_partC.md P6), BY HAND (tmux p6). Two 500k-clip
# continued-pretraining runs from the K400-MAE checkpoint, seed 0, How2Sign, the recipe of the P-D diagnostic-1
# run (results/journal/20261021_diag1_pD_regmean_500k_s0/train/config.json: batch 32, warmup 150000, constant
# lr 5e-5, save every 250000), run one after the other, then a dev gloss probe of each 500k checkpoint
# (loop/run_probe.sh) and the paired comparisons (scripts/probe_compare.py):
#   P6a  pixel objective, mask 0.8, 16 videos x 2 windows (--pixel-pairs): P-D minus its loss
#   P6b  SignRep objective (--reg-norm mean) without var, cov, adv (--signrep-off var,cov,adv): pose terms only
# train: both pretraining runs; probe: both probes (needs the 500k checkpoints); all: both stages.
# The verdict is written by scripts/p6_stats.py, not here. P6 is a single-seed post hoc diagnostic.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 2 ] && [[ "$2" =~ ^(train|probe|all)$ ]] || { echo "usage: scripts/p6_run.sh <YYYYMMDD> train|probe|all" >&2; exit 2; }
DATE=$1 MODE=$2
export CUDA_VISIBLE_DEVICES=0
COMMON=(--corpus how2sign --budget-clips 500000 --seed 0 --batch 32 --warmup-clips 150000 --schedule constant
        --save-every-clips 250000 --log-every 20 --workers 6)
declare -A ARGS=([p6a_pB_mask08_pairs]="--objective pixel --mask-ratio 0.8 --pixel-pairs"
                 [p6b_pD_poseonly]="--objective signrep --reg-norm mean --signrep-off var,cov,adv")
declare -A ITEM=([p6a_pB_mask08_pairs]="P6a pixel, mask 0.8, 16x2 (P-D minus its loss) 500k"
                 [p6b_pD_poseonly]="P6b P-D pose terms only (no var/cov/adv) 500k")
for name in p6a_pB_mask08_pairs p6b_pD_poseonly; do
  RES=results/journal/${DATE}_${name}_500k_s0
  CK=checkpoints/partC/${DATE}_${name}_500k_s0
  if [ "$MODE" = probe ]; then
    [ -e "$CK/clips_500000.pth" ] || { echo "ERROR: $CK/clips_500000.pth missing; run the train stage first" >&2; exit 1; }
  elif [ -e "$CK/clips_500000.pth" ]; then
    echo "[$(date '+%F %T')] $name: checkpoint exists, skipping training"
  else
    [ ! -e "$RES" ] || { echo "ERROR: $RES exists without a 500k checkpoint" >&2; exit 1; }
    mkdir -p "$RES"
    echo "[$(date '+%F %T')] $name: training -> $RES"
    GPU=0 NEED_MB=30000 source loop/wait_for_gpu.sh | tee "$RES/gpu_gate.txt"
    # shellcheck disable=SC2086
    nice -n 10 python scripts/pretrain_continue.py "${COMMON[@]}" ${ARGS[$name]} --out "$RES/train" \
      --ckpt-dir "$CK" > "$RES/train.log" 2>&1
  fi
  [ "$MODE" = train ] && continue
  PR=results/journal/${DATE}_probe_${name}_500k
  if [ -e "$PR/metrics.json" ]; then
    echo "[$(date '+%F %T')] $name: probe exists, skipping"
  else
    echo "[$(date '+%F %T')] $name: probe -> $PR"
    bash loop/run_probe.sh "$CK/clips_500000.pth" "$PR" "${ITEM[$name]}"
  fi
done
echo "[$(date '+%F %T')] P6 $MODE done"
