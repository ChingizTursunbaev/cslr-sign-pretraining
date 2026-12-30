#!/usr/bin/env bash
# loop/run_ft_experiment.sh <config> <results_dir> [item]
#
# E7 (3-block SignRep fine-tuning on PHOENIX-2014) runner = loop/run_experiment.sh, unchanged, with corrnet_ext/ on
# PYTHONPATH so that CorrNet/main.py's import_class finds `model: ft_slr.SignRepFTSLRModel` (corrnet_ext/ft_slr.py) in
# the smoke run, the full run and the --phase test eval alike. CorrNet/ itself is never edited. Everything else
# (smoke, GPU gate, results folder rules, metrics.json, ALREADY FINISHED) is run_experiment.sh's. Refuses any config
# that does not select this model. Spec: docs/E7_phoenix_ft_spec.md.
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "ERROR: $*" >&2; exit 1; }
[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_ft_experiment.sh <config> <results_dir> [item]"
[ -f "$1" ] || die "config '$1' not found"
grep -qx "model: ft_slr.SignRepFTSLRModel" "$1" ||
  die "$1 does not select model: ft_slr.SignRepFTSLRModel; use loop/run_experiment.sh"
export PYTHONPATH="$(pwd -P)/corrnet_ext${PYTHONPATH:+:$PYTHONPATH}"
export NEED_MB_OVERRIDE=16000          # GPU gate for E7 (human decision 2026-10-30; peak 6.2 GB measured, ~8 GB expected)
exec bash loop/run_experiment.sh "$@"
