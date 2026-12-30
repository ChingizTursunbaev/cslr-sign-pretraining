#!/usr/bin/env bash
# scripts/h1_run.sh [YYYYMMDD]
#
# H1 full runs, BY HAND (STATUS.md H1; docs/H1_heads_spec.md): 12 frozen-head runs on CSL-Daily 100% in 4 groups of 3
# parallel calls of loop/run_h1_experiment.sh (its smoke, GPU gate 12000 MiB, metrics.json, ALREADY FINISHED):
#   TLP SignRep s0-2, TLP Kinetics-MAE s0-2, Transformer SignRep s0-2, Transformer Kinetics-MAE s0-2.
# A group starts when the previous one has ended; any failed call stops the script after its group.
# Re-running with the same date skips finished runs (ALREADY FINISHED). Results:
#   results/journal/<date>_h1_<head>_<arm>_frozen_csl_s<seed>
set -euo pipefail
cd "$(dirname "$0")/.."
DATE=${1:-$(date +%Y%m%d)}
declare -A ARM_LABEL=([signrep]="SignRep" [kinetics]="Kinetics-MAE")
declare -A HEAD_LABEL=([tlp]="TLP" [transformer]="Transformer")
for head in tlp transformer; do
  for arm in signrep kinetics; do
    echo "[$(date '+%F %T')] H1 group: $head $arm"
    pids=()
    for s in 0 1 2; do
      name=h1_${head}_${arm}_frozen_csl
      bash loop/run_h1_experiment.sh configs/journal/${name}_s$s.yaml results/journal/${DATE}_${name}_s$s \
        "H1 ${HEAD_LABEL[$head]} head ${ARM_LABEL[$arm]} seed $s" > logs/h1_${DATE}_${name}_s$s.log 2>&1 &
      pids+=($!)
      sleep 30                       # stagger the smoke tests
    done
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] || { echo "ERROR: a run of group $head $arm failed; see logs/h1_${DATE}_h1_${head}_${arm}_*.log" >&2; exit 1; }
  done
done
echo "[$(date '+%F %T')] H1 done"
