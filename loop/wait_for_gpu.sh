#!/usr/bin/env bash
# loop/wait_for_gpu.sh - gate a run on free memory of OUR gpu.
#
# Usage (must be SOURCED, so that it can export SHARED_GPU):
#     GPU=0 NEED_MB=30000 source loop/wait_for_gpu.sh
# The calling script MUST run under `set -e`; a sourced script that returns
# nonzero then aborts the caller. PLAN_PROMPT.md mandates `set -euo pipefail`.
#
# The A100s of the original server were shared, so a run launched while the
# other job holds the card will OOM or crawl. This blocks until there is room.
GPU="${GPU:-0}"                  # our device. GPU 1 is not ours.
NEED_MB="${NEED_MB:-30000}"      # 30 GB
EVERY="${EVERY:-600}"            # retry every 10 min
MAX_WAIT="${MAX_WAIT:-43200}"    # give up after 12 h so the loop cannot hang forever

export GPU_GATE_FAILED=0
_gate_fail() {                   # loud, and nonzero for the caller's set -e
  echo "[gpu-gate] FAILED: $1" >&2
  export GPU_GATE_FAILED=1
  export SHARED_GPU=unknown
}

_gate_run() {
  # device must exist: nvidia-smi prints "No devices were found" on a bad --id,
  # which is not a number and used to fall straight into the wait loop.
  local ngpu
  ngpu=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
  if ! [[ "$ngpu" =~ ^[0-9]+$ ]] || [ "$ngpu" -eq 0 ]; then
    _gate_fail "nvidia-smi listed no GPUs at all"; return 1
  fi
  if ! [[ "$GPU" =~ ^[0-9]+$ ]] || [ "$GPU" -ge "$ngpu" ]; then
    _gate_fail "GPU='$GPU' is not a valid device index (this host has $ngpu)"; return 1
  fi

  local waited=0 free_mb
  while :; do
    free_mb=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -cd '0-9')
    if ! [[ "$free_mb" =~ ^[0-9]+$ ]]; then
      _gate_fail "no numeric memory reading for GPU $GPU (got '$free_mb')"; return 1
    fi
    if [ "$free_mb" -ge "$NEED_MB" ]; then
      echo "[gpu-gate] GPU $GPU has ${free_mb} MiB free (need ${NEED_MB}) - starting after ${waited}s of waiting"
      break
    fi
    if [ "$waited" -ge "$MAX_WAIT" ]; then
      _gate_fail "GPU $GPU still only ${free_mb} MiB free after ${waited}s (need ${NEED_MB}) - giving up"
      return 1
    fi
    echo "[gpu-gate] $(date +%H:%M:%S) GPU $GPU has ${free_mb} MiB free, need ${NEED_MB}. Waiting ${EVERY}s."
    sleep "$EVERY"
    waited=$((waited + EVERY))
  done

  # Record who else is on the card: GPU-hours from a shared device are not reportable.
  local others
  others=$(nvidia-smi --id="$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep -c . || true)
  if [ "${others:-0}" -gt 0 ]; then export SHARED_GPU=true; else export SHARED_GPU=false; fi
  echo "[gpu-gate] other compute processes on GPU $GPU at launch: ${others:-0} (SHARED_GPU=$SHARED_GPU)"
  return 0
}

_gate_run
