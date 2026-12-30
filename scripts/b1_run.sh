#!/usr/bin/env bash
# scripts/b1_run.sh <date>   B1 Q2 (prereg/b1_readout_and_controls.md section 2), run by hand, never by the loops.
# For each 500k checkpoint, in order: PHOENIX-2014 frozen extraction (loop/run_extraction_partC.sh: gate 28000 MiB,
# 2 shards, verification), then its 3 frozen heads (loop/run_experiment.sh: smoke test, gate 12000 MiB, full run,
# test eval) in the background while the next extraction waits at its own gate. Checkpoints and cache names are those
# of scripts/make_b1_configs.py (ARMS). No WER is read here; scripts/b1_stats.py refuses until all 12 heads finished.
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 1 ] || { echo "usage: scripts/b1_run.sh <YYYYMMDD>" >&2; exit 2; }
DATE=$1
mkdir -p logs
declare -A CK=(
  [p6a]=checkpoints/partC/20261102_p6a_pB_mask08_pairs_500k_s0/clips_500000.pth
  [pB]=checkpoints/partC/20261020_pretrain_pB_how2sign_3M_s0/clips_500000.pth
  [pDdiag1]=checkpoints/partC/20261021_diag1_pD_regmean_500k_s0/clips_500000.pth
  [p6b]=checkpoints/partC/20261102_p6b_pD_poseonly_500k_s0/clips_500000.pth
)
for arm in p6a pB pDdiag1 p6b; do
  cache=partC_b1_${arm}_500k_phoenix
  echo "[$(date '+%F %T')] extraction $arm -> data/$cache"
  if ! bash loop/run_extraction_partC.sh "${CK[$arm]}" phoenix "$cache" "results/journal/${DATE}_b1_extract_${arm}_500k_phoenix" \
       "B1 $arm 500k PHOENIX-2014 extraction" > "logs/${DATE}_b1_extract_${arm}.log" 2>&1; then
    echo "[$(date '+%F %T')] ERROR: extraction $arm failed (logs/${DATE}_b1_extract_${arm}.log); stopping, heads already started keep running"
    wait; exit 1
  fi
  for h in 0 1 2; do
    n=b1_${arm}_500k_frozen_phoenix_s${h}
    echo "[$(date '+%F %T')] head $n"
    bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "B1 $arm head $h" \
      > "logs/${DATE}_${n}.log" 2>&1 &
  done
done
wait
echo "[$(date '+%F %T')] B1 done (all extractions and heads exited); next: python scripts/b1_stats.py --date $DATE"
