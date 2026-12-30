#!/usr/bin/env bash
# scripts/e8_run.sh <YYYYMMDD> e8b|e8a|all [E8A_GATE_MB]
#
# E8 full runs, BY HAND (STATUS.md E8; docs/E8_phoenix_augmentation_spec.md), PHOENIX-2014 5% and 10% labels:
#   E8b  frozen SignRep with feature-level temporal resampling (loop/run_featresample_experiment.sh): all 8 runs in
#        parallel (frozen heads peak ~1.2 GB; run_experiment.sh's 12000 MiB feature gate), staggered 60 s
#   E8a  ResNet18 end-to-end without temporal rescaling (loop/run_experiment.sh): one run at a time, after E8b,
#        with the GPU gate E8A_GATE_MB (NEED_MB_OVERRIDE; E5b/E5f peaked at 25-31 GB; default 34000, human decision)
# Each call does its own smoke run, gate, metrics.json and ALREADY FINISHED; a failed call stops the script after its
# group. Re-running with the same date skips finished runs. Results: results/journal/<date>_<config name>.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] && [[ "$2" =~ ^(e8a|e8b|all)$ ]] || { echo "usage: scripts/e8_run.sh <YYYYMMDD> e8b|e8a|all [E8A_GATE_MB]" >&2; exit 2; }
DATE=$1 MODE=$2
GATE=${3:-34000}
pct() { echo $((10#${1#p})); }

if [ "$MODE" != e8a ]; then
echo "[$(date '+%F %T')] E8b group (8 runs in parallel)"
pids=()
for r in "p05 0" "p05 1" "p05 2" "p05 3" "p05 4" "p10 0" "p10 1" "p10 2"; do
  set -- $r
  name=e8b_signrep_frozen_resample_$1_phoenix_s$2
  bash loop/run_featresample_experiment.sh configs/journal/$name.yaml results/journal/${DATE}_$name \
    "E8b SignRep resampled $(pct $1)% seed $2" > logs/e8_${DATE}_$name.log 2>&1 &
  pids+=($!)
  sleep 60
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "ERROR: an E8b run failed; see logs/e8_${DATE}_e8b_*.log" >&2; exit 1; }
fi
[ "$MODE" = e8b ] && { echo "[$(date '+%F %T')] E8b done"; exit 0; }

echo "[$(date '+%F %T')] E8a (one at a time, gate $GATE MiB)"
for r in "p05 0" "p05 1" "p05 2" "p05 3" "p05 4" "p10 0" "p10 1" "p10 2"; do
  set -- $r
  name=e8a_resnet18_e2e_norescale_$1_phoenix_s$2
  NEED_MB_OVERRIDE=$GATE bash loop/run_experiment.sh configs/journal/$name.yaml results/journal/${DATE}_$name \
    "E8a ResNet18 e2e no-rescale $(pct $1)% seed $2" > logs/e8_${DATE}_$name.log 2>&1 ||
    { echo "ERROR: $name failed; see logs/e8_${DATE}_$name.log" >&2; exit 1; }
done
echo "[$(date '+%F %T')] E8 done; next: python scripts/e8_stats.py"
