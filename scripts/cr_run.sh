#!/usr/bin/env bash
# scripts/cr_run.sh <YYYYMMDD> <stage> [args]
#
# Crop arm Sign-Pix-C (internal pBc, run tag cr; prereg/c1_signer_crop.md; OSF Addendum 2; scheduling per Addendum 3:
# may run in parallel with B2, deadline 2026-12-27 24:00 KST). BY HAND in tmux, never by the loops. GPU 0 only.
# Recipe = Sign-Pix-M's (loop/run_pretrain.sh objective pixel-m, 3M clips), corpus how2sign_crop (the 26,051 clips of
# Sign-Pix-M cropped to the signer by scripts/cr_signer_crop.py render). Evaluation = B2's latent evaluation: CSL-Daily
# and PHOENIX-2014 latent caches (loop/run_extraction_partC.sh), 6 frozen heads per checkpoint
# (configs/journal/cr_pBc_ps<s>_3M_frozen_<ds>_s<h>.yaml, scripts/make_cr_configs.py), train-split gloss probe (CPU,
# descriptive).
#
# Stages:
#   smoke                CPU+GPU  pretraining smoke: 640 clips of the cropped corpus, test root (no checkpoints kept in
#                                 results/journal); the CorrNet smokes run inside loop/run_experiment.sh as for B2
#   pretrain <0|1|2>     GPU  3M clips, pretraining seed s
#   features <0|1|2>     GPU  CSL-Daily latent cache, then PHOENIX-2014 latent cache (loop/run_extraction_partC.sh)
#   paperprobe <0|1|2>   CPU  train-split gloss probe (paper protocol) on the CSL-Daily cache (descriptive)
#   heads <0|1|2>        GPU  6 frozen CorrNet heads (3 head seeds x 2 datasets), 3 at a time (as B2)
#   chain                     seeds 0, 1, 2 in turn: pretrain -> features -> paperprobe (background) -> heads.
#                             ONE GPU job of this arm at a time (memory beside the B2 chain, measured: B2 runs at most
#                             2 extractions = 2 x 24.2 GB, or one Block E end-to-end run <= 46 GB; this arm adds at most
#                             24.2 GB (extraction; pretraining 14.8 GB), so every B2 gate (28000 / 48000 MiB) still
#                             passes). Before each GPU stage: the projected end of the arm (now + the longest measured
#                             duration of each remaining stage on this machine in B2: pretraining 22.7 h, features
#                             36.9 h, heads 18.9 h) must be on or before the deadline, else nothing starts (Addendum 3
#                             section 3). Markers in logs/cr_chain_<date>/.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n 2,29p "$0" >&2; exit 2; }
DATE=$1 STAGE=$2; shift 2
[[ "$DATE" =~ ^[0-9]{8}$ ]] || { echo "ERROR: date must be YYYYMMDD" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0
PY="nice -n 10 python"
DEADLINE=$(TZ=Asia/Seoul date -d '2026-12-28 00:00' +%s)        # 2026-12-27 24:00 KST
DRY=${CR_DRY:-0}                                                  # test hook: chain logic only, no stage runs
if [ "$DRY" = 1 ]; then DEADLINE=${CR_DRY_DEADLINE:-$DEADLINE}; else [ -z "${CR_DRY_DEADLINE:-}${CR_STATE_DIR:-}" ] || { echo "ERROR: CR_DRY_DEADLINE / CR_STATE_DIR need CR_DRY=1" >&2; exit 2; }; fi
declare -A EST_H=([pretrain]=22.7 [features]=36.9 [heads]=18.9)
log() { echo "[$(date '+%F %T')] $*"; }
seed_ok() { [[ "${1:-}" =~ ^[012]$ ]] || { echo "ERROR: pretraining seed must be 0, 1 or 2, got '${1:-}'" >&2; exit 2; }; }
RUN_NAME() { echo "${DATE}_pretrain_pBc_how2signcrop_pixelm_3M_s$1"; }
CK() { echo "checkpoints/partC/$(RUN_NAME "$1")/clips_3000000.pth"; }
CACHE() { echo "partC_cr_pBc_ps$1_3M_$2"; }
run_heads() {        # config names; 3 at a time, as B2
  local i=0
  for n in "$@"; do
    [ -f "configs/journal/${n}.yaml" ] || { echo "ERROR: configs/journal/${n}.yaml missing" >&2; exit 1; }
    bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "cr ${n}" > "logs/${DATE}_${n}.log" 2>&1 &
    i=$((i + 1)); [ $((i % 3)) -eq 0 ] && wait
  done
  wait
}

case "$STAGE" in
  smoke)
    [ $# -eq 0 ] || { echo "usage: smoke" >&2; exit 2; }
    python scripts/make_cr_configs.py --check
    ROOT=logs/cr_smoke_${DATE}
    mkdir -p "$ROOT"
    PRETRAIN_TEST_ROOT=$ROOT PRETRAIN_SAVE_EVERY=320 PRETRAIN_WORKERS=4 \
      bash loop/run_pretrain.sh how2sign_crop 640 0 "$ROOT/${DATE}_smoke_pretrain_pBc_s0" "cr smoke" pixel-m ;;
  pretrain)
    [ $# -eq 1 ] || { echo "usage: pretrain <seed>" >&2; exit 2; }
    seed_ok "$1"
    bash loop/run_pretrain.sh how2sign_crop 3000000 "$1" "results/journal/$(RUN_NAME "$1")" "cr pBc seed $1" pixel-m ;;
  features)
    [ $# -eq 1 ] || { echo "usage: features <seed>" >&2; exit 2; }
    seed_ok "$1"
    for ds in csl phoenix; do
      bash loop/run_extraction_partC.sh "$(CK "$1")" "$ds" "$(CACHE "$1" "$ds")" \
        "results/journal/${DATE}_extract_cr_pBc_ps$1_3M_${ds}" "cr pBc seed $1 $ds"
    done ;;
  paperprobe)
    [ $# -eq 1 ] || { echo "usage: paperprobe <seed>" >&2; exit 2; }
    seed_ok "$1"
    C=data/$(CACHE "$1" csl)
    $PY scripts/gloss_probe.py --mode paper --dev "$C/dev" --train "$C/train" --out-dir "results/journal/${DATE}_probe_paper_cr_pBc_ps$1_3M" ;;
  heads)
    [ $# -eq 1 ] || { echo "usage: heads <seed>" >&2; exit 2; }
    seed_ok "$1"
    run_heads $(for ds in csl phoenix; do for h in 0 1 2; do echo "cr_pBc_ps$1_3M_frozen_${ds}_s${h}"; done; done) ;;
  chain)
    [ $# -eq 0 ] || { echo "usage: chain" >&2; exit 2; }
    STATE=${CR_STATE_DIR:-logs/cr_chain_${DATE}}
    mkdir -p "$STATE" logs
    python scripts/make_cr_configs.py --check
    PLAN=()
    for s in 0 1 2; do PLAN+=("pretrain $s" "features $s" "heads $s"); done
    PROBES=()
    for i in "${!PLAN[@]}"; do
      set -- ${PLAN[$i]}
      [ -e "$STATE/done_$1_$2" ] && { log "skip $1 $2 (marker)"; continue; }
      rem=0
      for j in $(seq "$i" $((${#PLAN[@]} - 1))); do rem=$(python -c "print($rem + ${EST_H[${PLAN[$j]% *}]})"); done
      end=$(python -c "print(int($(date +%s) + $rem * 3600))")
      if [ "$end" -gt "$DEADLINE" ]; then
        log "DEADLINE: projected end $(date -d "@$end" '+%F %T') after 2026-12-27 24:00 KST; $1 $2 not started"
        touch "$STATE/deadline_stop"; exit 1
      fi
      log "START $1 $2 (projected end of the arm $(date -d "@$end" '+%F %T'))"
      if [ "$DRY" = 1 ]; then log "DRY $1 $2"; touch "$STATE/done_$1_$2"; continue; fi
      if bash "$0" "$DATE" "$1" "$2" > "logs/${DATE}_cr_$1_$2.log" 2>&1; then
        log "DONE  $1 $2"; touch "$STATE/done_$1_$2"
      else
        log "FAILED $1 $2 (logs/${DATE}_cr_$1_$2.log); the rest waits for the human"; touch "$STATE/failed"; exit 1
      fi
      if [ "$1" = features ]; then
        ( bash "$0" "$DATE" paperprobe "$2" > "logs/${DATE}_cr_paperprobe_$2.log" 2>&1 \
            && log "DONE  paperprobe $2" || log "paperprobe $2 failed (descriptive; logs/${DATE}_cr_paperprobe_$2.log)" ) &
        PROBES+=($!)
      fi
    done
    for p in "${PROBES[@]}"; do wait "$p" || true; done
    touch "$STATE/arm_done"
    log "cr chain: all stages done" ;;
  *) echo "ERROR: unknown stage $STAGE" >&2; exit 2 ;;
esac
log "cr_run $STAGE done"
