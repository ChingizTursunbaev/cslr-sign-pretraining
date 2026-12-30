#!/usr/bin/env bash
# scripts/how2sign_fetch.sh - fetch How2Sign frontal RGB clips + 2D keypoints into data/how2sign/
# with retries. Run from anywhere; nice/ionice it yourself.
#
# Why not just run the official data/how2sign/download_how2sign.sh: its Google Drive cookie/confirm
# trick no longer works for large files (Drive returns a 2.4 KB "Virus scan warning" HTML page),
# and the files are often rate-limited ("Quota exceeded ... up to 24 hours"). This script:
#   - takes the file IDs from the official script (no hand-copied IDs),
#   - downloads from drive.usercontent.google.com with confirm=t into <name>.part,
#   - accepts a file only if it passes `unzip -tq` / `gzip -t`, then renames it to <name>,
#   - retries every RETRY_MIN minutes (default 60) for up to MAX_HOURS (default 48),
#   - unpacks with the official script's commands into the official folder layout, but KEEPS the
#     archives (the official script deletes them).
set -uo pipefail
cd "$(dirname "$0")/../data/how2sign"
RETRY_MIN=${RETRY_MIN:-60}
MAX_HOURS=${MAX_HOURS:-48}
OFFICIAL=download_how2sign.sh
FILES="train_rgb_front_clips.zip val_rgb_front_clips.zip test_rgb_front_clips.zip
       train_2D_keypoints.tar.gz val_2D_keypoints.tar.gz test_2D_keypoints.tar.gz"

file_id() {  # the id= in the official script's wget line that writes -O <name>
  grep -E -- "-O +$1( |$)" "$OFFICIAL" | grep -o "id=[A-Za-z0-9_-]*\"" | tr -d '"' | cut -d= -f2 | head -1
}
valid() {  # valid <file> <type name>: the type comes from the TARGET name, never from <file>.part
  [ -s "$1" ] || return 1
  case "$2" in
    *.zip)    unzip -tq "$1" > /dev/null 2>&1 ;;
    *.tar.gz) gzip -t "$1" 2> /dev/null ;;
    *)        return 1 ;;
  esac
}
verified() { [ -f "$1.verified" ] && [ "$(cat "$1.verified")" = "$(stat -c %s "$1" 2>/dev/null)" ]; }

for f in $FILES; do [ -n "$(file_id "$f")" ] || { echo "ERROR: no id for $f in $OFFICIAL"; exit 1; }; done
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while :; do
  pending=0
  for f in $FILES; do
    verified "$f" && continue
    id=$(file_id "$f")
    echo "$(date '+%F %T') try $f (id $id)"
    wget --no-verbose -O "$f.part" "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
    if valid "$f.part" "$f"; then
      mv -f "$f.part" "$f" && stat -c %s "$f" > "$f.verified"
      echo "$(date '+%F %T') OK $f ($(du -h "$f" | cut -f1))"
    else
      msg=$(sed 's/<[^>]*>/ /g' "$f.part" 2>/dev/null | grep -o -E "Quota exceeded|Too many users|Virus scan warning" | head -1)
      echo "$(date '+%F %T') not yet: $f (${msg:-invalid archive, $(stat -c %s "$f.part" 2>/dev/null) bytes})"
      pending=$((pending + 1))
    fi
  done
  [ "$pending" -eq 0 ] && break
  [ "$(date +%s)" -lt "$deadline" ] || { echo "GAVE UP after $MAX_HOURS h: $pending file(s) still missing"; exit 1; }
  echo "$(date '+%F %T') $pending file(s) pending; retry in $RETRY_MIN min"
  sleep $((RETRY_MIN * 60))
done

echo "$(date '+%F %T') all archives valid; unpacking (official layout, archives kept)"
for s in train val test; do
  mkdir -p "How2Sign/sentence_level/$s/rgb_front/features"
  unzip -q -n "${s}_rgb_front_clips.zip" -d "./How2Sign/sentence_level/$s/rgb_front" || { echo "ERROR unzip $s"; exit 1; }
  tar -xf "${s}_2D_keypoints.tar.gz" -C "./How2Sign/sentence_level/$s/rgb_front/features" || { echo "ERROR tar $s"; exit 1; }
done
echo "$(date '+%F %T') DONE"
