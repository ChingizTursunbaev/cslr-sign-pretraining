#!/usr/bin/env bash
# Fetch the pinned upstream code this project builds on and apply our CorrNet changes. Needs git and network access.
set -euo pipefail
cd "$(dirname "$0")"
fetch() {  # dir url commit
  if [ -e "$1" ]; then echo "exists, kept: $1"; return; fi
  git init -q "$1"; git -C "$1" fetch -q --depth 1 "$2" "$3"; git -C "$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
  echo "$1 at $3"
}
new=0; [ -e CorrNet ] || new=1
fetch CorrNet https://github.com/hulianyuyy/CorrNet a812814f4deefda0b75ab1dcc90b106c62912263
fetch SignRep https://github.com/ryanwongsa/SignRep 06f40b5d287867b24e0dd2dc380b40b3f2ae8ac2
if [ "$new" = 1 ]; then
  patch -d CorrNet -p1 < corrnet_patch/corrnet.patch
  cp -r corrnet_patch/files/. CorrNet/
fi
mkdir -p CorrNet/software checkpoints/pretrained_encoders
echo "Next: link sclite to CorrNet/software/sclite, then run tools/set_root.py --apply and tools/rebuild_label_subsets.py"
