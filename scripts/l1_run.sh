#!/usr/bin/env bash
# scripts/l1_run.sh pilot [YYYYMMDD]
# scripts/l1_run.sh main  [YYYYMMDD]
#
# L1a LoRA learning-rate pilot, BY HAND (STATUS.md L1a; docs/L1_lora_spec.md; human decision 2026-10-30): the 4
# pilot configs in 2 groups, one per lora_lr (2e-4, then 8e-4); within a group the SignRep and Kinetics-MAE runs go in
# parallel (peak 20.3 GB each, pilot gpu_procs.log). Each call is loop/run_lora_experiment.sh (its smoke, GPU gate,
# metrics.json, ALREADY FINISHED).
# A group starts when the previous one has ended; any failed call stops the script after its group.
# Re-running with the same date skips finished runs. Results:
#   results/journal/<date>_l1a_lora_<arm>_p10_csl_lr<lr>_s0
#
# L1b main runs (STATUS.md L1b; lora_lr 2e-4 chosen by the L1a rule, approved by the human 2026-11-01): the 2 configs
# configs/journal/l1b_lora_{signrep,kinetics}_p10_csl_s0.yaml in parallel, as one group. GPU gate 24000 MiB per run
# (NEED_MB_OVERRIDE; measured peak 20.3 GB + margin) instead of the 48000 video default. Results:
#   results/journal/<date>_l1b_lora_<arm>_p10_csl_s0
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}
[ "$MODE" = pilot ] || [ "$MODE" = main ] || { echo "usage: scripts/l1_run.sh pilot|main [YYYYMMDD]" >&2; exit 2; }
DATE=${2:-$(date +%Y%m%d)}
declare -A ARM_LABEL=([signrep]="SignRep" [kinetics]="Kinetics-MAE")

# Run one group (the given config names) in parallel; stop the script if any run fails.
group() {
  local item=$1; shift
  local pids=() name rc=0
  for name in "$@"; do
    local arm=${name#*_lora_}; arm=${arm%%_*}
    bash loop/run_lora_experiment.sh configs/journal/$name.yaml results/journal/${DATE}_$name \
      "$item ${ARM_LABEL[$arm]}" > logs/l1_${DATE}_$name.log 2>&1 &
    pids+=($!)
    sleep 60                       # stagger the smoke tests (and the GPU gate checks)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "ERROR: a run of group '$item' failed; see logs/l1_${DATE}_<name>.log for: $*" >&2; exit 1; }
}

if [ "$MODE" = pilot ]; then
  for lr in 2e-4 8e-4; do
    echo "[$(date '+%F %T')] L1a group: lora_lr $lr"
    group "L1a lora_lr $lr" l1a_lora_signrep_p10_csl_lr${lr}_s0 l1a_lora_kinetics_p10_csl_lr${lr}_s0
  done
  echo "[$(date '+%F %T')] L1a pilot done"
else
  export NEED_MB_OVERRIDE=24000
  echo "[$(date '+%F %T')] L1b: both arms, lora_lr 2e-4, gate $NEED_MB_OVERRIDE MiB"
  group "L1b" l1b_lora_signrep_p10_csl_s0 l1b_lora_kinetics_p10_csl_s0
  echo "[$(date '+%F %T')] L1b done"
fi
