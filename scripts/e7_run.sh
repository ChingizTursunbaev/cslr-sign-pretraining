#!/usr/bin/env bash
# scripts/e7_run.sh [YYYYMMDD] [PARALLEL]
#
# E7 full runs, BY HAND (STATUS.md E7; docs/E7_phoenix_ft_spec.md): SignRep 3-block fine-tuning on PHOENIX-2014,
# 5% then 10% labels, seeds 0-2. Each call is loop/run_ft_experiment.sh (its smoke, GPU gate, metrics.json,
# ALREADY FINISHED). PARALLEL (default 1) runs per group, staggered 120 s; a group starts when the previous one has
# ended; any failed call stops the script after its group. With run_experiment.sh's 48000 MiB gate for video configs,
# use PARALLEL=1 unless the gate has been changed. Re-running with the same date skips finished runs. Results:
#   results/journal/<date>_e7_signrep_ft3_<frac>_phoenix_s<seed>
set -euo pipefail
cd "$(dirname "$0")/.."
DATE=${1:-$(date +%Y%m%d)}
PAR=${2:-1}
runs=()
for frac in p05 p10; do for s in 0 1 2; do runs+=("$frac $s"); done; done
i=0
while [ $i -lt ${#runs[@]} ]; do
  pids=()
  echo "[$(date '+%F %T')] E7 group: ${runs[*]:$i:$PAR}"
  for r in "${runs[@]:$i:$PAR}"; do
    set -- $r
    name=e7_signrep_ft3_$1_phoenix_s$2
    pct=$((10#${1#p}))
    bash loop/run_ft_experiment.sh configs/journal/$name.yaml results/journal/${DATE}_$name \
      "E7 SignRep 3-block fine-tuning ${pct}% seed $2" > logs/e7_${DATE}_$name.log 2>&1 &
    pids+=($!)
    sleep 120
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "ERROR: a run of this group failed; see logs/e7_${DATE}_*.log" >&2; exit 1; }
  i=$((i + PAR))
done
echo "[$(date '+%F %T')] E7 done"
