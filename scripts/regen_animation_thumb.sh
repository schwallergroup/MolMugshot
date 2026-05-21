#!/usr/bin/env bash
# Regenerate data/animation_thumb.png from data/animation.mp4.
# Called by the pre-commit hook when the mp4 changes; auto-stages the
# refreshed PNG so it lands in the same commit.
set -euo pipefail

SRC="data/animation.mp4"
DST="data/animation_thumb.png"
# Pick a frame from the "hold best" tail so the thumb shows the settled view.
TIMESTAMP=36

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "regen_animation_thumb: ffmpeg not found on PATH" >&2
  exit 1
fi

ffmpeg -y -ss "$TIMESTAMP" -i "$SRC" -frames:v 1 -update 1 -q:v 2 "$DST" \
  -loglevel error
git add "$DST"
