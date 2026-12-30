#!/usr/bin/env bash
# scripts/b2_chain.sh <YYYYMMDD>
#
# B2 launcher (prereg/b2_matched_settings.md sections 8-9). Scheduling only: every job is an existing scripts/b2_run.sh
# stage, run unchanged; nothing here reads a WER. Started by hand in tmux after the OSF registration (2026-11-30).
#   lane A  pretraining, serial in launch order: pBm 0, 1, 2, pD 2 (block 1a), then pAm 0, 1, 2 (block 1b);
#           pd2losscheck after pD 2; then the 1b evaluation (features, paperprobe, heads) of pAm 0, 1, 2.
#   lane B  1a evaluation, each checkpoint as soon as lane A has finished it: features, paperprobe (CPU, background),
#           latent heads, for pBm 0, 1, 2, then pD 2; then readoutsPD 0, 1 and the grid heads of pBm and pD.
#   after both lanes: grid heads of pAm (completes block 2), Block E (block 3), stage-3 heads of pBm and pD (block 4).
# A failed stage stops its lane (and lanes waiting for it); reruns of infrastructure failures are decided by hand.
# B2_DRY=1: print the stages instead of running them (test of the order).
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 1 ] && [[ "$1" =~ ^[0-9]{8}$ ]] || { echo "usage: scripts/b2_chain.sh <YYYYMMDD>" >&2; exit 2; }
DATE=$1 DRY=${B2_DRY:-0}
STATE=${B2_STATE_DIR:-logs/b2_chain_${DATE}}         # B2_STATE_DIR: test hook (dry runs)
mkdir -p "$STATE" logs
log() { echo "[$(date '+%F %T')] $*"; }
stage() {            # one b2_run.sh stage; log under logs/
  local tag; tag=$(echo "$*" | tr ' ' '_')
  if [ "$DRY" = 1 ]; then log "DRY b2_run $DATE $*"; return 0; fi
  log "START $*"
  if bash scripts/b2_run.sh "$DATE" "$@" > "logs/${DATE}_b2_${tag}.log" 2>&1; then log "DONE  $*"
  else log "FAILED $* (logs/${DATE}_b2_${tag}.log)"; return 1; fi
}
wait_for() {         # marker file; give up if the lane that writes it failed
  local m=$1 lane=$2
  until [ -e "$STATE/$m" ]; do
    [ -e "$STATE/${lane}_failed" ] && { log "lane $lane failed; not waiting for $m"; return 1; }
    sleep $([ "$DRY" = 1 ] && echo 1 || echo 300)
  done
}
evaluate() {         # features, paperprobe (CPU, background), latent heads of one checkpoint
  local arm=$1 s=$2
  stage features "$arm" "$s" || return 1
  stage paperprobe "$arm" "$s" &
  PROBES+=($!)
  stage heads "$arm" "$s" || return 1
}

lane_a() {
  for as in "pBm 0" "pBm 1" "pBm 2" "pD 2" "pAm 0" "pAm 1" "pAm 2"; do
    set -- $as
    stage pretrain "$1" "$2" || return 1
    touch "$STATE/pretrained_$1_$2"
    [ "$1:$2" = pD:2 ] && { stage pd2losscheck || true; }      # descriptive only
  done
  for s in 0 1 2; do evaluate pAm "$s" || return 1; done
  touch "$STATE/block1b_heads_done"
}
lane_b() {
  for as in "pBm 0" "pBm 1" "pBm 2" "pD 2"; do
    set -- $as
    wait_for "pretrained_$1_$2" A || return 1
    evaluate "$1" "$2" || return 1
  done
  touch "$STATE/block1a_heads_done"
  stage readoutsPD 0 || return 1
  stage readoutsPD 1 || return 1
  for arm in pBm pD; do for s in 0 1 2; do stage readoutheads grid2x2 "$arm" "$s" || return 1; done; done
}

PROBES=()
( PROBES=(); lane_a; rc=$?; for p in "${PROBES[@]}"; do wait "$p"; done; [ $rc -eq 0 ] && touch "$STATE/A_done" || touch "$STATE/A_failed"; exit $rc ) \
  > >(sed -u 's/^/A /') 2>&1 &
PA=$!
( PROBES=(); lane_b; rc=$?; for p in "${PROBES[@]}"; do wait "$p"; done; [ $rc -eq 0 ] && touch "$STATE/B_done" || touch "$STATE/B_failed"; exit $rc ) \
  > >(sed -u 's/^/B /') 2>&1 &
PB=$!
wait "$PA"; RA=$?
wait "$PB"; RB=$?
[ $RA -eq 0 ] && [ $RB -eq 0 ] || { log "STOP: lane A exit $RA, lane B exit $RB; the rest waits for the human"; exit 1; }
for s in 0 1 2; do stage readoutheads grid2x2 pAm "$s" || exit 1; done
touch "$STATE/block2_grid_done"
stage blockE || exit 1
touch "$STATE/block3_blockE_done"
for arm in pBm pD; do for s in 0 1 2; do stage readoutheads stage3 "$arm" "$s" || exit 1; done; done
touch "$STATE/block4_stage3_done"
log "b2_chain: all stages done"
