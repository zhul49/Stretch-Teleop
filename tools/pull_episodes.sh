#!/bin/bash
# Pull recorded teleop episodes off the robot (rsync if available, else tar over ssh; finished episodes only).
# Usage: tools/pull_episodes.sh <user>@<robot ip> [dest (default ./teleop_episodes)]
ROBOT=${1:?usage: pull_episodes.sh <user>@<robot ip> [dest]}
DEST=${2:-./teleop_episodes}
mkdir -p "$DEST"
if command -v rsync >/dev/null; then
  rsync -a --info=progress2 "$ROBOT:stretch_teleop_data/" "$DEST/"
else
  HAVE=$(cd "$DEST" && find . -name episode.json | sed "s#/episode.json##; s#^\./##" | sort)
  LIST=$(mktemp)
  ssh "$ROBOT" "cd stretch_teleop_data && find . -name episode.json | sed 's#/episode.json##; s#^\./##' | sort" | comm -23 - <(echo "$HAVE") > "$LIST"
  echo "$(wc -l < "$LIST") new episode(s)"
  [ -s "$LIST" ] && ssh "$ROBOT" "cd stretch_teleop_data && tar cf - $(tr "\n" " " < "$LIST")" | tar xf - -C "$DEST"
  rm -f "$LIST"
fi
echo "episodes under $DEST:"; find "$DEST" -name episode.json | sort | sed 's#/episode.json##'
echo "unfinished (still open or crashed):"; find "$DEST" -name recording.json | sed 's#/recording.json##'
