#!/usr/bin/env bash
# scripts/pc_run.sh <YYYYMMDD> <stage> [args]
#
# Size-matched 2x2 at duration H (option A, human decision 2026-11-12; docs/PC_spec.md, prereg/pc_decision_rule.md):
#   P-A' pixel, hand-visible Kinetics      P-C  pose (P-D's signrep-regmean), hand-visible Kinetics
#   P-B' pixel, How2Sign subset of H        P-D' pose, the same How2Sign subset
# BY HAND in tmux, one stage at a time, never by the loops; nothing runs before the human confirms the prereg.
# <YYYYMMDD> is the campaign date used in every name. GPU 0 only (exclusive since 2026-11-12; the gates stay).
# CPU stages run under nice and keep >= 16 cores free.
#
# Stages (order and decision points in docs/PC_spec.md):
#   screen-widened            GPU  screening of the widened pool (scripts/pc_screen_kinetics.py --widened)
#   select | select-apply     CPU  hand-visible Kinetics: dry run (prints H) / write the list
#   h2s-subset | h2s-subset-apply  CPU  How2Sign subset of duration H: dry run / write (one list for P-B' and P-D')
#   resize                    CPU  256 px clips of hand-visible Kinetics (scripts/resize_clips.py, the P-A recipe)
#   coverage                  GPU  window coverage of hand-visible Kinetics with the port + table vs How2Sign   -> D2
#   extract <shards>          GPU  keypoints of every frame of hand-visible Kinetics (scripts/pc_extract_keypoints.py)
#   pretrain <arm> <seed>     GPU  3M clips; arm = pAprime | pBprime | pC | pDprime
#   probes500k                GPU  dev-cv probes: P-A seed 0 @500k, P-A seed 1 @1M (noise reference), P-A' / P-B' / P-C
#                                  seed 0 @500k, + the early check and the subset checks (prereg sections 7, 8)       -> D3
#   probes <arm> <seed> [N..] GPU  dev-cv probes at N M clips (default 1 2 3; pixel arms: 1 3, docs/PC_spec.md)
#   features <arm> <seed>     GPU  frozen latent caches, CSL-Daily and PHOENIX-2014 (loop/run_extraction_partC.sh)
#   paperprobe <arm> <seed>   CPU  paper-protocol probe on the CSL-Daily cache
#   heads <arm> <seed>        GPU  6 frozen CorrNet heads (3 head seeds x 2 datasets), 3 at a time
#   features1M <arm> 0        GPU  prereg section 9: caches of the 1M checkpoint (P-C and P-D' seed 0 only)
#   heads1M <arm> 0           GPU  prereg section 9: 6 frozen heads on the 1M caches (configs: make_pc_configs.py --budget 1M)
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n 2,23p "$0" >&2; exit 2; }
DATE=$1 STAGE=$2; shift 2
[[ "$DATE" =~ ^[0-9]{8}$ ]] || { echo "ERROR: date must be YYYYMMDD" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0
# clips differ in resolution, so input shapes vary: without this the caching allocator kept 18.6 GB for a 7.2 GB peak
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="nice -n 10 python"
declare -A CORPUS=([pAprime]=kinetics_handvisible [pC]=kinetics_handvisible [pBprime]=how2sign_matched [pDprime]=how2sign_matched)
declare -A OBJ=([pAprime]=pixel [pBprime]=pixel [pC]=signrep-regmean [pDprime]=signrep-regmean)
arm_ok() { [ -n "${CORPUS[$1]:-}" ] || { echo "ERROR: arm must be pAprime, pBprime, pC or pDprime" >&2; exit 2; }; }
s9_ok() { [[ "$1" =~ ^(pC|pDprime)$ && "$2" = 0 ]] || { echo "ERROR: section 9 (1M) is P-C and P-D' seed 0 only" >&2; exit 2; }; }
RUN_NAME() { echo "${DATE}_pretrain_$1_${CORPUS[$1]}_${OBJ[$1]/signrep-/}_3M_s$2"; }
CK() { echo "checkpoints/partC/$(RUN_NAME "$1" "$2")"; }
SUF() { [ "$1" = 0 ] && echo "" || echo "_ps$1"; }        # seed 1 caches/configs carry _ps1, as P-D's
gate() { GPU=0 NEED_MB=$1 source loop/wait_for_gpu.sh; }
log() { echo "[$(date '+%F %T')] $*"; }

case "$STAGE" in
  screen-widened)
    gate 18000      # port peak 14.4 GB allocated (timing pilot 2026-11-12, 720p, 16-frame batches) + 4 GB margin
    $PY scripts/pc_screen_kinetics.py --widened --limit 1000000 --workers 8 \
      --out data/subsets/kinetics_handvisible_screening_seed0.csv ;;
  select)           $PY scripts/pc_select_subset.py ;;
  select-apply)     $PY scripts/pc_select_subset.py --apply ;;
  h2s-subset)       $PY scripts/make_how2sign_subset.py ;;
  h2s-subset-apply) $PY scripts/make_how2sign_subset.py --apply ;;
  resize)
    $PY scripts/resize_clips.py --list data/subsets/kinetics_handvisible_seed0.tsv \
      --out-dir data/kinetics_handvisible_256 --procs 12 --keep-free 16 ;;
  coverage)
    gate 18000
    OUT=results/journal/${DATE}_keypoint_coverage_handvisible_port.json
    $PY scripts/keypoint_coverage.py --corpus kinetics_handvisible --source port --out-json "$OUT"
    $PY scripts/keypoint_coverage.py --table results/journal/20261111_keypoint_coverage_how2sign.json "$OUT" \
      --table-out "results/journal/${DATE}_keypoint_coverage_table.md" ;;
  extract)
    [ $# -eq 1 ] || { echo "usage: extract <shards>" >&2; exit 2; }
    gate $((15000 * $1 + 4000))      # 14.4 GB per process (timing pilot) + 4 GB margin
    for s in $(seq 0 $(($1 - 1))); do
      $PY scripts/pc_extract_keypoints.py --shard "$s" --num-shards "$1" >> "logs/hv_extract_${DATE}_shard${s}.log" 2>&1 &     # append: keep the log of a resumed run
    done
    wait; tail -n 2 logs/hv_extract_${DATE}_shard*.log ;;
  pretrain)
    [ $# -eq 2 ] || { echo "usage: pretrain <arm> <seed>" >&2; exit 2; }
    arm_ok "$1"
    bash loop/run_pretrain.sh "${CORPUS[$1]}" 3000000 "$2" "results/journal/$(RUN_NAME "$1" "$2")" "P8 $1 seed $2" "${OBJ[$1]}" ;;
  probes500k)
    declare -A CKS=([pA_500k]=checkpoints/partC/20261019_pretrain_pA_kinetics_3M_s0/clips_500000.pth
                    [pA_ps1_1M]=checkpoints/partC/20261102_pretrain_pA_kinetics_3M_s1/clips_1000000.pth
                    [pAprime_500k]=$(CK pAprime 0)/clips_500000.pth
                    [pBprime_500k]=$(CK pBprime 0)/clips_500000.pth
                    [pC_500k]=$(CK pC 0)/clips_500000.pth)
    for k in pA_500k pA_ps1_1M pAprime_500k pBprime_500k pC_500k; do
      [ -e "${CKS[$k]}" ] || { echo "ERROR: ${CKS[$k]} missing" >&2; exit 1; }
      bash loop/run_probe.sh "${CKS[$k]}" "results/journal/${DATE}_probe_${k}" "P8 probe $k"
    done
    P=results/journal/${DATE}_probe_
    # early check (prereg section 6): P-C above P-A' at 500k; subset checks (section 7): inside P-A's / P-B's interval
    $PY scripts/probe_compare.py ${P}pAprime_500k/probe_scores.npz ${P}pC_500k/probe_scores.npz | tee "results/journal/${DATE}_pc_early_check.json"
    $PY scripts/pc_subset_check.py --date "$DATE" | tee "results/journal/${DATE}_pc_subset_check.json" ;;
  probes)
    [ $# -ge 2 ] || { echo "usage: probes <arm> <seed> [millions ...]" >&2; exit 2; }
    arm_ok "$1"
    A=$1 S=$2; shift 2
    for n in ${@:-1 2 3}; do [[ "$n" =~ ^[123]$ ]] || { echo "ERROR: probe budgets are 1, 2 or 3 (M clips)" >&2; exit 2; }; done
    for n in ${@:-1 2 3}; do
      bash loop/run_probe.sh "$(CK "$A" "$S")/clips_${n}000000.pth" "results/journal/${DATE}_probe_${A}$(SUF "$S")_${n}M" "P8 $A seed $S ${n}M"
    done ;;
  features)
    [ $# -eq 2 ] || { echo "usage: features <arm> <seed>" >&2; exit 2; }
    arm_ok "$1"
    for ds in csl phoenix; do
      bash loop/run_extraction_partC.sh "$(CK "$1" "$2")/clips_3000000.pth" "$ds" "partC_$1$(SUF "$2")_3M_${ds}" \
        "results/journal/${DATE}_extract_$1$(SUF "$2")_3M_${ds}" "P8 $1 seed $2 ${ds}"
    done ;;
  paperprobe)
    [ $# -eq 2 ] || { echo "usage: paperprobe <arm> <seed>" >&2; exit 2; }
    arm_ok "$1"
    C=data/partC_$1$(SUF "$2")_3M_csl
    $PY scripts/gloss_probe.py --mode paper --dev "$C/dev" --train "$C/train" --out-dir "results/journal/${DATE}_probe_paper_$1$(SUF "$2")_3M" ;;
  heads)
    [ $# -eq 2 ] || { echo "usage: heads <arm> <seed>" >&2; exit 2; }
    arm_ok "$1"
    for ds in csl phoenix; do
      for h in 0 1 2; do
        n=partC_$1$(SUF "$2")_3M_frozen_${ds}_s${h}
        bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "P8 $1 seed $2 ${ds} head $h" \
          > "logs/${DATE}_${n}.log" 2>&1 &
      done
      wait
    done ;;
  features1M)
    [ $# -eq 2 ] || { echo "usage: features1M <arm> 0" >&2; exit 2; }
    s9_ok "$1" "$2"
    for ds in csl phoenix; do
      bash loop/run_extraction_partC.sh "$(CK "$1" 0)/clips_1000000.pth" "$ds" "partC_$1_1M_${ds}" \
        "results/journal/${DATE}_extract_$1_1M_${ds}" "P8 section 9 $1 seed 0 1M ${ds}"
    done ;;
  heads1M)
    [ $# -eq 2 ] || { echo "usage: heads1M <arm> 0" >&2; exit 2; }
    s9_ok "$1" "$2"
    for ds in csl phoenix; do
      for h in 0 1 2; do
        n=partC_$1_1M_frozen_${ds}_s${h}
        bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "P8 section 9 $1 ${ds} head $h" \
          > "logs/${DATE}_${n}.log" 2>&1 &
      done
      wait
    done ;;
  *) echo "ERROR: unknown stage $STAGE" >&2; exit 2 ;;
esac
log "pc_run $STAGE done"
