#!/usr/bin/env bash
# scripts/pc_phase2_chain.sh <YYYYMMDD> <run|hold>
#
# Phase 2 of the size-matched 2x2 (docs/PC_spec.md; prereg/pc_decision_rule.md incl. Addenda 1-2), unattended, in tmux
# (pcchain2). STARTED ONLY BY THE HUMAN after D3. <run|hold>: P-C seed 1 and P-D' seed 1 are started (run) or not
# (hold: resource rule A2 held them, or the human decided so). Jobs run in parallel (human decision 2026-11-12):
#   pretraining lane (background): P-D' seed 0 at once, then [P-C seed 1, P-D' seed 1], each started when fewer than
#     MAX_PRETRAIN pretraining processes run (the P-A' and P-C seed-0 runs of phase 1 count), 10 min apart (memory gates)
#   evaluation lane (foreground, one item at a time, each waits for its checkpoint): per 3M run features -> heads ->
#     paperprobe -> probes (pose arms 1M/2M/3M, pixel arms 1M/3M); section 9 (1M caches + heads) for P-C and P-D' seed 0.
# The statistics are not run here: scripts/pc_stats.py is run by hand when every run has finished.
# PC_DRY=1 prints the order of work instead of running it (no GPU, no tmux, no waiting).
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 2 ] && [[ "$2" =~ ^(run|hold)$ ]] || { echo "usage: scripts/pc_phase2_chain.sh <YYYYMMDD> <run|hold>" >&2; exit 2; }
D=$1 SEED1=$2
MAX_PRETRAIN=3                # 3 x ~14 GB pretraining + one 2-shard extraction (~28 GB) or 3 heads fit in 80 GB
log() { echo "[$(date '+%F %T')] $*"; }
declare -A CORPUS=([pAprime]=kinetics_handvisible_pixel [pBprime]=how2sign_matched_pixel [pC]=kinetics_handvisible_regmean
                   [pDprime]=how2sign_matched_regmean)
CK() { echo "checkpoints/partC/${D}_pretrain_$1_${CORPUS[$1]}_3M_s$2/clips_$3.pth"; }
DRY=${PC_DRY:-}
pc() { if [ -n "$DRY" ]; then echo "DRY pc_run.sh $D $*"; else bash scripts/pc_run.sh "$D" "$@"; fi; }
wait_for() { [ -n "$DRY" ] && { echo "DRY wait for $1"; return; }; while [ ! -e "$1" ]; do sleep 300; done; sleep 120; }
# pretraining runs, not processes: each run's dataloader workers carry the same command line, so only processes whose
# parent is not itself pretrain_continue.py are counted (2026-11-14: counting all of them saw 11 for one run)
n_pretrain() {
  [ -n "$DRY" ] && { echo 0; return; }
  local n=0 p pp
  for p in $(pgrep -f "^[^ ]*python[^ ]* scripts/pretrain_continue[.]py"); do
    pp=$(ps -o ppid= -p "$p" | tr -d ' ')
    [ -n "$pp" ] && ps -o cmd= -p "$pp" 2>/dev/null | grep -q "[p]retrain_continue.py" || n=$((n + 1))
  done
  echo $n
}

pretrain_lane() {
  local jobs=("pDprime 0") first=1
  [ "$SEED1" = run ] && jobs+=("pC 1" "pDprime 1")
  for job in "${jobs[@]}"; do
    set -- $job
    if [ -z "$DRY" ] && { tmux has-session -t "pc$1$2" 2>/dev/null || [ -d "results/journal/$(basename "$(dirname "$(CK "$1" "$2" 0)")")" ]; }; then
      log "pretraining lane: $1 seed $2 already started; not started again"      # resume (2026-11-14: hold relaunch)
      continue
    fi
    [ $first = 1 ] || [ -n "$DRY" ] || sleep 600
    first=0
    while [ "$(n_pretrain)" -ge $MAX_PRETRAIN ]; do sleep 300; done
    log "pretraining lane: start $1 seed $2 (tmux pc$1$2)"
    [ -n "$DRY" ] || tmux new-session -d -s "pc$1$2" "bash scripts/pc_run.sh $D pretrain $1 $2 > logs/pc_pretrain_$1_s$2_$D.log 2>&1"
  done
}

evaluate() {      # <arm> <seed> <probe budgets...>
  local arm=$1 seed=$2; shift 2
  wait_for "$(CK "$arm" "$seed" 3000000)"
  log "evaluate $arm seed $seed: features, heads, paperprobe, probes $*"
  pc features "$arm" "$seed"
  pc heads "$arm" "$seed"
  pc paperprobe "$arm" "$seed"
  pc probes "$arm" "$seed" "$@"
}

section9() {      # <arm>: seed 0, 1M checkpoint
  wait_for "$(CK "$1" 0 1000000)"
  log "section 9: $1 seed 0 at 1M: features1M, heads1M"
  pc features1M "$1" 0
  pc heads1M "$1" 0
}

if [ -n "$DRY" ]; then pretrain_lane; else pretrain_lane > "logs/pc_phase2_pretrain_lane_$D.log" 2>&1 & fi
evaluate pBprime 0 1 3
evaluate pAprime 0 1 3
section9 pC
evaluate pC 0 1 2 3
section9 pDprime
evaluate pDprime 0 1 2 3
if [ "$SEED1" = run ]; then
  evaluate pC 1 1 2 3
  evaluate pDprime 1 1 2 3
fi
wait
log "phase 2 done; run scripts/pc_stats.py by hand"
