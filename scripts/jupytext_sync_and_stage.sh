#!/usr/bin/env bash
# Sync each staged notebook source/output pair with jupytext and re-stage
# the paired file so the commit contains both halves.
set -euo pipefail

for f in "$@"; do
    python -m jupytext --sync "$f"
    case "$f" in
        *.py)    paired="${f%.py}.ipynb" ;;
        *.ipynb) paired="${f%.ipynb}.py" ;;
        *)       continue ;;
    esac
    [ -f "$paired" ] && git add "$paired"
done
