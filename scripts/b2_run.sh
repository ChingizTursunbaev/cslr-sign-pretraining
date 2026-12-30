#!/usr/bin/env bash
# scripts/b2_run.sh <YYYYMMDD> <stage> [args]
#
# B2 matched-settings experiment (prereg/b2_matched_settings.md). BY HAND in tmux, one stage at a time, never by the
# loops. NOTHING runs before the human confirms the OSF registration (Part C of the plan). GPU 0 only.
# Arms (internal IDs; NOTE_ARM_NAMING.md): pBm = P-B-M [Sign-Pix-M], pAm = P-A-M [Kin-Pix-M], pD = P-D [Sign-Pose].
# Priority if compute is cut (A9, 2026-11-30): pBm x3 > P-D seed 2 > pAm x3 > grid readout heads (pBm, pD, pAm) > Block E >
# stage-3 heads (each arm with its extraction and latent heads). Launch order: block 1a (pBm x3, then pD 2) first, then
# block 1b (pAm x3), then by priority; if GPU 0 is shared, pretraining first and Block E only when GPU 0 would idle.
# GPU 0 is ours exclusively from 2026-11-30: launch only when nvidia-smi shows no other process on it (wait, never kill).
#
# Stages:
#   pretrain <pBm|pAm> <0|1|2>  GPU  3M clips, pixel at P-D's settings (loop/run_pretrain.sh objective pixel-m)
#   pretrain pD 2               GPU  3M clips, P-D recipe (signrep-regmean), pretraining seed 2
#   pd2losscheck                CPU  P-D seed 2 vs seeds 0-1: mean logged loss per 10k-clip bin over the first 50k clips
#   features <arm> <seed>       GPU  CSL-Daily latent cache (loop/run_extraction_partC.sh) + PHOENIX-2014 latent, grid2x2 and
#                                    stage3 caches in one pass (loop/run_extraction_readouts.sh); arm pBm|pAm (0-2), pD (2)
#   readoutsPD <0|1>            GPU  P-D seed 0/1 3M checkpoints: PHOENIX-2014 latent + grid2x2 + stage3 caches, then the
#                                    re-extracted latent is compared with the existing cache (must be bitwise equal)
#   paperprobe <arm> <seed>     CPU  train-split gloss probe (paper protocol) on the CSL-Daily latent cache (descriptive)
#   heads <arm> <seed>          GPU  6 frozen CorrNet heads on the latent caches (3 head seeds x 2 datasets), 3 at a time
#   readoutheads <grid2x2|stage3> <arm> <seed>  GPU  3 PHOENIX-2014 heads on a readout cache, 3 at a time; arm pBm|pD for
#                                    both readouts, pAm for grid2x2 only (grid corpus comparison)
#   blockE                      GPU  A6: 15 ResNet18 end-to-end runs with temporal rescaling (one at a time), then 8 frozen
#                                    SignRep heads on the A100 (CSL-Daily 10% seeds 0-4, 15% seeds 0-2), 3 at a time
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n 2,27p "$0" >&2; exit 2; }
DATE=$1 STAGE=$2; shift 2
[[ "$DATE" =~ ^[0-9]{8}$ ]] || { echo "ERROR: date must be YYYYMMDD" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0
PY="nice -n 10 python"
declare -A CORPUS=([pBm]=how2sign [pAm]=kinetics [pD]=how2sign)
declare -A OBJ=([pBm]=pixel-m [pAm]=pixel-m [pD]=signrep-regmean)
declare -A TAG=([pBm]=pixelm [pAm]=pixelm [pD]=regmean)
declare -A PD_CK=([0]=checkpoints/partC/20261022_pretrain_pD_how2sign_regmean_3M_s0
                  [1]=checkpoints/partC/20261023_pretrain_pD_how2sign_regmean_3M_s1)
declare -A PD_CACHE=([0]=data/partC_pD_3M_phoenix [1]=data/partC_pD_ps1_3M_phoenix)
log() { echo "[$(date '+%F %T')] $*"; }
arm_seed_ok() {      # new pretraining runs only: pBm/pAm seeds 0-2, pD seed 2
  case "$1:$2" in pBm:[012]|pAm:[012]|pD:2) ;; *) echo "ERROR: arm/seed must be pBm|pAm 0-2 or pD 2, got $1 $2" >&2; exit 2 ;; esac
}
RUN_NAME() { echo "${DATE}_pretrain_$1_${CORPUS[$1]}_${TAG[$1]}_3M_s$2"; }
CK() { if [ "$1" = pD ] && [ "$2" != 2 ]; then echo "${PD_CK[$2]}"; else echo "checkpoints/partC/$(RUN_NAME "$1" "$2")"; fi; }
CACHE() { echo "partC_b2_$1_ps$2_3M_$3"; }
run_heads() {        # config names; 3 at a time, as Part C
  local i=0
  for n in "$@"; do
    [ -f "configs/journal/${n}.yaml" ] || { echo "ERROR: configs/journal/${n}.yaml missing" >&2; exit 1; }
    bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "B2 ${n}" > "logs/${DATE}_${n}.log" 2>&1 &
    i=$((i + 1)); [ $((i % 3)) -eq 0 ] && wait
  done
  wait
}

case "$STAGE" in
  pretrain)
    [ $# -eq 2 ] || { echo "usage: pretrain <arm> <seed>" >&2; exit 2; }
    arm_seed_ok "$1" "$2"
    bash loop/run_pretrain.sh "${CORPUS[$1]}" 3000000 "$2" "results/journal/$(RUN_NAME "$1" "$2")" "B2 $1 seed $2" "${OBJ[$1]}" ;;
  pd2losscheck)
    $PY - "$(RUN_NAME pD 2)" <<'PY'
import json, sys
runs = {"seed 0": "results/journal/20261022_pretrain_pD_how2sign_regmean_3M_s0", "seed 1": "results/journal/20261023_pretrain_pD_how2sign_regmean_3M_s1",
        "seed 2": "results/journal/" + sys.argv[1]}
print("mean logged weighted loss per 10k-clip bin, first 50k clips (descriptive, no rule)")
for name, d in runs.items():
    log = [json.loads(l) for l in open(d + "/train/train_log.jsonl")]
    bins = {}
    for r in log:
        c = r["step"] * 32
        if c <= 50000:
            bins.setdefault(min(c // 10000, 4), []).append(r["loss"])
    print(name, " ".join(f"{10 * b}-{10 * b + 10}k: {sum(v) / len(v):.3f}" for b, v in sorted(bins.items())))
PY
    ;;
  features)
    [ $# -eq 2 ] || { echo "usage: features <arm> <seed>" >&2; exit 2; }
    arm_seed_ok "$1" "$2"
    C=$(CK "$1" "$2")/clips_3000000.pth
    bash loop/run_extraction_partC.sh "$C" csl "$(CACHE "$1" "$2" csl)" "results/journal/${DATE}_extract_b2_$1_ps$2_3M_csl" "B2 $1 seed $2 csl"
    bash loop/run_extraction_readouts.sh "$C" phoenix "$(CACHE "$1" "$2" phoenix)" \
      "results/journal/${DATE}_extract_b2_$1_ps$2_3M_phoenix" "B2 $1 seed $2 phoenix + readouts" ;;
  readoutsPD)
    [ $# -eq 1 ] && [[ "$1" =~ ^[01]$ ]] || { echo "usage: readoutsPD <0|1>" >&2; exit 2; }
    bash loop/run_extraction_readouts.sh "$(CK pD "$1")/clips_3000000.pth" phoenix "$(CACHE pD "$1" phoenix)" \
      "results/journal/${DATE}_extract_b2_pD_ps$1_3M_phoenix" "B2 P-D seed $1 phoenix readouts (re-extraction)"
    $PY - "data/$(CACHE pD "$1" phoenix)" "${PD_CACHE[$1]}" <<'PY' | tee "results/journal/${DATE}_extract_b2_pD_ps$1_3M_phoenix/latent_equal_to_existing.txt"
import os, sys
import numpy as np, torch
new, old = sys.argv[1:3]
n = bad = 0
for split in ("train", "dev", "test"):
    for f in sorted(os.listdir(f"{old}/{split}")):
        a = torch.as_tensor(np.load(f"{old}/{split}/{f}", allow_pickle=True).item()["features"])
        b = torch.as_tensor(np.load(f"{new}/{split}/{f}", allow_pickle=True).item()["features"])
        n += 1; bad += not torch.equal(a, b)
print(f"{new} vs {old}: {n} files, {bad} not bitwise equal")
sys.exit(1 if bad else 0)
PY
    ;;
  paperprobe)
    [ $# -eq 2 ] || { echo "usage: paperprobe <arm> <seed>" >&2; exit 2; }
    arm_seed_ok "$1" "$2"
    C=data/$(CACHE "$1" "$2" csl)
    $PY scripts/gloss_probe.py --mode paper --dev "$C/dev" --train "$C/train" --out-dir "results/journal/${DATE}_probe_paper_b2_$1_ps$2_3M" ;;
  heads)
    [ $# -eq 2 ] || { echo "usage: heads <arm> <seed>" >&2; exit 2; }
    arm_seed_ok "$1" "$2"
    run_heads $(for ds in csl phoenix; do for h in 0 1 2; do echo "b2_$1_ps$2_3M_frozen_${ds}_s${h}"; done; done) ;;
  readoutheads)
    [ $# -eq 3 ] && [[ "$1:$2" =~ ^(grid2x2:(pBm|pD|pAm)|stage3:(pBm|pD))$ && "$3" =~ ^[012]$ ]] ||
      { echo "usage: readoutheads <grid2x2|stage3> <pBm|pD|pAm (grid2x2 only)> <0|1|2>" >&2; exit 2; }
    run_heads $(for h in 0 1 2; do echo "b2_$2_ps$3_3M_$1_frozen_phoenix_s${h}"; done) ;;
  blockE)
    for f in 10 15 20; do for s in 0 1 2 3 4; do
      n=b2e_resnet18_e2e_rescale_p${f}_csl_s${s}
      bash loop/run_experiment.sh "configs/journal/${n}.yaml" "results/journal/${DATE}_${n}" "B2 E ${n}" > "logs/${DATE}_${n}.log" 2>&1
    done; done
    run_heads $(for s in 0 1 2 3 4; do echo b2e_signrep_frozen_p10_csl_s$s; done) $(for s in 0 1 2; do echo b2e_signrep_frozen_p15_csl_s$s; done) ;;
  *) echo "ERROR: unknown stage $STAGE" >&2; exit 2 ;;
esac
log "b2_run $STAGE done"
