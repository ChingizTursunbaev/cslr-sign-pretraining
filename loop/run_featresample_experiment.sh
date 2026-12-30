#!/usr/bin/env bash
# loop/run_featresample_experiment.sh <config> <results_dir> [item]
#
# E8b (frozen features with temporal resampling) runner = loop/run_experiment.sh, unchanged, with corrnet_ext/ on
# PYTHONPATH so that CorrNet/main.py's import_class finds `feeder: feat_resample.ResampleFeeder`
# (corrnet_ext/feat_resample.py) in the smoke run, the full run and the --phase test eval alike. CorrNet/ itself is
# never edited. Everything else (smoke, GPU gate, results folder rules, metrics.json, ALREADY FINISHED) is
# run_experiment.sh's. Refuses any config that does not select the resampling feeder.
# Spec: docs/E8_phoenix_augmentation_spec.md.
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "ERROR: $*" >&2; exit 1; }
[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_featresample_experiment.sh <config> <results_dir> [item]"
[ -f "$1" ] || die "config '$1' not found"
grep -qx "feeder: feat_resample.ResampleFeeder" "$1" ||
  die "$1 does not select feeder: feat_resample.ResampleFeeder; use loop/run_experiment.sh"
export PYTHONPATH="$(pwd -P)/corrnet_ext${PYTHONPATH:+:$PYTHONPATH}"
exec bash loop/run_experiment.sh "$@"
