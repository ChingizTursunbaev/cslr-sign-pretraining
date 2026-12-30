#!/usr/bin/env bash
# scripts/p7_run.sh <YYYYMMDD> pretrain|eval|all [--phoenix]
#
# P7: P-A pretraining seed 1 (docs/P7_pA_seed1_spec.md; STATUS_partC.md P7), BY HAND (tmux p7). Identical to P1a
# (P-A seed 0) except --seed 1, and its evaluation identical to P1d/P1f (CSL-Daily) and, with --phoenix, P4a/P4c:
#   1. loop/run_pretrain.sh kinetics 3000000 1 (pixel MAE, mask 0.9, 32x1, constant lr after 150k warmup)
#   2. loop/run_extraction_partC.sh on its clips_3000000.pth -> data/partC_pA_ps1_3M_<ds>
#   3. 3 frozen CorrNet heads (head seeds 0-2, in parallel) with configs/journal/partC_pA_ps1_3M_frozen_<ds>_s<h>.yaml
# Every wrapper keeps its own gate, checks, metrics.json and ALREADY FINISHED: re-running with the same date skips
# finished steps; an interrupted step is refused by its wrapper and needs a human.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] && [[ "$2" =~ ^(pretrain|eval|all)$ ]] || { echo "usage: scripts/p7_run.sh <YYYYMMDD> pretrain|eval|all [--phoenix]" >&2; exit 2; }
DATE=$1 STAGE=$2
DS="csl"; [ "${3:-}" = --phoenix ] && DS="csl phoenix"
PRE=results/journal/${DATE}_pretrain_pA_kinetics_3M_s1
CK=checkpoints/partC/${DATE}_pretrain_pA_kinetics_3M_s1/clips_3000000.pth
if [ "$STAGE" != eval ]; then
  echo "[$(date '+%F %T')] P7a pretraining -> $PRE"
  bash loop/run_pretrain.sh kinetics 3000000 1 "$PRE" "P7a P-A 3M seed 1"
fi
[ -f "$CK" ] || { echo "ERROR: $CK missing (pretraining not finished)" >&2; exit 1; }
[ "$STAGE" = pretrain ] && { echo "[$(date '+%F %T')] P7a done"; exit 0; }
for ds in $DS; do
  LAB=$([ "$ds" = csl ] && echo CSL-Daily || echo PHOENIX-2014)
  echo "[$(date '+%F %T')] P7b extraction $ds"
  bash loop/run_extraction_partC.sh "$CK" "$ds" "partC_pA_ps1_3M_$ds" \
    "results/journal/${DATE}_extract_pA_ps1_3M_$ds" "P7b P-A seed 1 $LAB"
  echo "[$(date '+%F %T')] P7c frozen heads $ds (3 in parallel)"
  pids=()
  for h in 0 1 2; do
    name=partC_pA_ps1_3M_frozen_${ds}_s$h
    bash loop/run_experiment.sh configs/journal/$name.yaml results/journal/${DATE}_$name \
      "P7c P-A seed 1 $LAB head seed $h" > logs/p7_${DATE}_$name.log 2>&1 &
    pids+=($!)
    sleep 60
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "ERROR: a P7c head failed; see logs/p7_${DATE}_partC_pA_ps1_*.log" >&2; exit 1; }
done
echo "[$(date '+%F %T')] P7 done; next: python scripts/p7_stats.py"
