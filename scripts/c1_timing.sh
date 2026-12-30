#!/usr/bin/env bash
# scripts/c1_timing.sh [--smoke] <point>... | all
#
# C1 compute benchmark (EXTENSION_PLAN.md Part D, C1; human decision 2026-10-28): short UNSHARED timing runs, one seed,
# one job at a time on GPU 0. WER is NOT measured here (it comes from the multi-seed runs); only time per epoch / per clip
# / per window, which scripts/c1_summary.py turns into GPU-hours. Run BY HAND when both loops are idle (STATUS.md item C1).
#
# Per point, in order:
#   1. results/journal/<YYYYMMDD>_c1_<point>[_smoke]/ is created (refuses if it exists; nothing is ever overwritten)
#   2. exclusive gate: waits until GPU 0 has NO compute process for 2 polls 60 s apart (gives up after 12 h)
#      (--smoke skips the gate: a smoke only tests the code path, its timing is marked invalid)
#   3. the job runs in its own process group (setsid), nice -n 10 like the real runs; samplers log every 10 s which
#      PIDs are on GPU 0 (own = in our process group) and every 30 s the host CPU load (mpstat)
#   4. scripts/c1_timing_parse.py writes timing.json: per-epoch / per-clip / per-window times, "exclusive" true only if
#      no foreign PID was ever seen on GPU 0 during the job
#
# Points (CSL-Daily; templates are the configs the journal runs used, only dataset / work_dir / num_epoch changed):
#   frozen_signrep_p{10,15,20,25,50,100}  CorrNet frozen head, template configs/journal/e1c_signrep_frozen_p20_csl_s0.yaml,
#                                         6 epochs (epoch 0 = warm-up, not counted; epochs 1-5 timed)
#   frozen_kinetics_p{10,100}             same head on the Kinetics-MAE latent cache, template configs/kinetics_latent_frozen_csl.yaml
#   e2e_resnet18_p{10,15,20,25,50,100}    CorrNet ResNet18 end-to-end, template configs/journal/e1d_resnet18_e2e_p20_csl_s0.yaml,
#                                         3 epochs (epochs 1-2 timed)
#   extract_signrep                       scripts/extract_signrep_features.py (the extractor that built data/signrep_features),
#                                         SignRep backbone, 1 process, first 300 CSL-Daily train videos, per-video timers
#   extract_fast                          scripts/extract_ckpt_features.py (Part C extractor, GPU windowing) on the P-B 3M
#                                         checkpoint, 2 shard processes x 150 videos, as loop/run_extraction_partC.sh runs it
#   pretrain_{pixel_kinetics,pixel_how2sign,signrep_how2sign}
#                                         scripts/pretrain_continue.py with run_pretrain.sh's recipe (batch 32, constant lr,
#                                         10 workers; signrep = --objective signrep --reg-norm mean), 48,000 clips, --no-save
# "all" = every point above, in that order. Features written by the extract points stay inside their results folder.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0          # GPU 0 is ours. GPU 1 is NOT.
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
export SSLCSLR_PROJ=$ROOT
PY=python
DATE=$(date +%Y%m%d)
COMMIT=$(git rev-parse HEAD)

die() { echo "ERROR: $*" >&2; exit 1; }

SMOKE=no
[ "${1:-}" = --smoke ] && { SMOKE=yes; shift; }
[ $# -ge 1 ] || die "usage: scripts/c1_timing.sh [--smoke] <point>... | all"
FRACS="10 15 20 25 50 100"
ALL=""
for f in $FRACS; do ALL+=" frozen_signrep_p$f"; done
ALL+=" frozen_kinetics_p10 frozen_kinetics_p100"
for f in $FRACS; do ALL+=" e2e_resnet18_p$f"; done
ALL+=" extract_signrep extract_fast pretrain_pixel_kinetics pretrain_pixel_how2sign pretrain_signrep_how2sign"
if [ "$*" = all ]; then POINTS=$ALL; else POINTS="$*"; fi
for p in $POINTS; do [[ " $ALL " == *" $p "* ]] || die "unknown point '$p' (known:$ALL)"; done

dataset_of() { [ "$1" = 100 ] && echo CSL-Daily || echo "CSL-Daily-p$1"; }

# Copy a CorrNet template to $1/config.yaml with ONLY dataset, work_dir and num_epoch rewritten (checked by diff).
write_config() {
  local out=$1 tpl=$2 dataset=$3 epochs=$4 changed='^(dataset|work_dir|num_epoch):'
  [ -f "$tpl" ] || die "template $tpl not found"
  sed -e "s#^work_dir: .*#work_dir: $ROOT/$out/work_dir/#" -e "s#^dataset: .*#dataset: $dataset#" \
      -e "s#^num_epoch: .*#num_epoch: $epochs#" "$tpl" > "$out/config.yaml"
  diff <(grep -vE "$changed" "$tpl") <(grep -vE "$changed" "$out/config.yaml") > /dev/null ||
    die "$out/config.yaml differs from $tpl outside dataset/work_dir/num_epoch"
  [ -d "CorrNet/preprocess/$dataset" ] || die "dataset $dataset not in CorrNet/preprocess"
}

# Prints the job's shell command for point $1 with results folder $2 (and writes its config if any).
job_of() {
  local p=$1 out=$2 f ep
  case "$p" in
    frozen_signrep_p*|frozen_kinetics_p*|e2e_resnet18_p*)
      f=${p##*_p}
      case "$p" in
        frozen_signrep_*)  tpl=configs/journal/e1c_signrep_frozen_p20_csl_s0.yaml; ep=6 ;;
        frozen_kinetics_*) tpl=configs/kinetics_latent_frozen_csl.yaml; ep=6 ;;
        e2e_*)             tpl=configs/journal/e1d_resnet18_e2e_p20_csl_s0.yaml; ep=3 ;;
      esac
      local ds; ds=$(dataset_of "$f")
      [ "$SMOKE" = yes ] && { ds=CSL-Daily-signrep-smoke; ep=2; }
      write_config "$out" "$tpl" "$ds" "$ep"
      echo "cd CorrNet && printf 'n\\n' | nice -n 10 python main.py --config $ROOT/$out/config.yaml --device 0" ;;
    extract_signrep)
      local n=300; [ "$SMOKE" = yes ] && n=3
      echo "nice -n 10 $PY scripts/c1_extract_timed.py --extractor signrep --limit $n --out-root $out/features --timing $out/videos_shard0.jsonl" ;;
    extract_fast)
      local n=150; [ "$SMOKE" = yes ] && n=2
      local ck=checkpoints/partC/20261020_pretrain_pB_how2sign_3M_s0/clips_3000000.pth
      [ -f "$ck" ] || die "$ck not found"
      echo "nice -n 10 $PY scripts/c1_extract_timed.py --extractor fast --ckpt $ck --shard 0 --num-shards 2 --limit $n --out-root $out/features --timing $out/videos_shard0.jsonl > $out/shard0.log 2>&1 & p0=\$!; nice -n 10 $PY scripts/c1_extract_timed.py --extractor fast --ckpt $ck --shard 1 --num-shards 2 --limit $n --out-root $out/features --timing $out/videos_shard1.jsonl > $out/shard1.log 2>&1 & p1=\$!; wait \$p0; r0=\$?; wait \$p1; r1=\$?; exit \$((r0 | r1))" ;;
    pretrain_*)
      local obj corpus clips=48000; [ "$SMOKE" = yes ] && clips=3200
      case "$p" in
        pretrain_pixel_kinetics)   obj="--objective pixel"; corpus=kinetics ;;
        pretrain_pixel_how2sign)   obj="--objective pixel"; corpus=how2sign ;;
        pretrain_signrep_how2sign) obj="--objective signrep --reg-norm mean"; corpus=how2sign ;;
      esac
      echo "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 nice -n 10 $PY scripts/pretrain_continue.py --corpus $corpus $obj --budget-clips $clips --seed 0 --batch 32 --schedule constant --workers 10 --log-every 20 --no-save --out $out/train --ckpt-dir $out/no_checkpoints" ;;
  esac
}

gpu_pids() { nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -v '^$' || true; }

exclusive_gate() {   # 2 consecutive empty polls 60 s apart; 12 h max
  local t0=$SECONDS empty=0
  while :; do
    if [ -z "$(gpu_pids)" ]; then empty=$((empty + 1)); [ $empty -ge 2 ] && return 0; else empty=0; fi
    [ $((SECONDS - t0)) -lt 43200 ] || die "GPU 0 not free of other processes for 12 h"
    echo "  [$(date '+%F %T')] waiting for an empty GPU 0 (now: $(gpu_pids | tr '\n' ' '))"
    sleep 60
  done
}

sample_gpu() {   # every 10 s: time pid mem_MiB own|other
  local pg=$1 pid mem
  set +e
  while :; do
    nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] || continue
      if [ "$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$pg" ]; then w=own; else w=other; fi
      echo "$(date +%s) $pid $mem $w"
    done
    sleep 10
  done
}

for p in $POINTS; do
  out=results/journal/${DATE}_c1_$p; [ "$SMOKE" = yes ] && out+=_smoke
  out+=${C1_SUFFIX:-}                  # optional, e.g. C1_SUFFIX=_r2 for a repeat on the same day
  [ ! -e "$out" ] || die "$out exists; results are never overwritten (use another date or remove it by hand)"
  mkdir -p "$out"
  cmd=$(job_of "$p" "$out")
  echo "[$(date '+%F %T')] C1 point $p -> $out"
  if [ "$SMOKE" = yes ]; then echo "smoke: no exclusive gate" > "$out/gate.txt"; else exclusive_gate; echo "exclusive at $(date '+%F %T')" > "$out/gate.txt"; fi
  printf '%s\n' "$cmd" > "$out/command.txt"
  t_start=$(date +%s.%N)
  # the job's bash is a session (and process-group) leader after setsid; it writes its pid = its pgid first
  setsid -w bash -c "echo \$\$ > $out/job.pgid; $cmd" > "$out/job.log" 2>&1 &
  job=$!
  for _ in $(seq 50); do [ -s "$out/job.pgid" ] && break; sleep 0.2; done
  pg=$(cat "$out/job.pgid" 2>/dev/null) || die "job of point $p did not start"
  sample_gpu "$pg" > "$out/gpu_samples.log" &
  sg=$!
  LC_ALL=C mpstat 30 > "$out/host_load.log" 2>&1 &
  hl=$!
  rc=0; wait "$job" || rc=$?
  t_end=$(date +%s.%N)
  kill "$sg" "$hl" 2>/dev/null || true; wait "$sg" "$hl" 2>/dev/null || true
  [ $rc -eq 0 ] || { tail -n 30 "$out/job.log" >&2; die "point $p failed (exit $rc); log $out/job.log"; }
  $PY scripts/c1_timing_parse.py "$out" --point "$p" --t-start "$t_start" --t-end "$t_end" --commit "$COMMIT" \
      --smoke "$SMOKE" || die "parsing $out failed"
done
echo "[$(date '+%F %T')] C1 done: $POINTS"
