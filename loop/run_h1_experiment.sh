#!/usr/bin/env bash
# loop/run_h1_experiment.sh <config> <results_dir> [item]
#
# H1 (third / fourth recognition head) runner = loop/run_experiment.sh, unchanged, with corrnet_ext/ on PYTHONPATH so
# that CorrNet/main.py's import_class finds `model: h1_heads.TLPSLRModel` or `model: h1_heads.TransformerSLRModel`
# (corrnet_ext/h1_heads.py) in the smoke run, the full run and the --phase test eval alike. CorrNet/ itself is never
# edited. Everything else (smoke, GPU gate, results folder rules, metrics.json, ALREADY FINISHED) is
# run_experiment.sh's. Refuses any config that does not select an H1 head. Spec: docs/H1_heads_spec.md.
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "ERROR: $*" >&2; exit 1; }
[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: loop/run_h1_experiment.sh <config> <results_dir> [item]"
[ -f "$1" ] || die "config '$1' not found"
grep -qxE "model: h1_heads\.(TLPSLRModel|TransformerSLRModel)" "$1" ||
  die "$1 does not select model: h1_heads.TLPSLRModel or h1_heads.TransformerSLRModel; use loop/run_experiment.sh"
export PYTHONPATH="$(pwd -P)/corrnet_ext${PYTHONPATH:+:$PYTHONPATH}"
exec bash loop/run_experiment.sh "$@"
