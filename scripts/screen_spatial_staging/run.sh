#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/screen-spatial
cd "$r/code"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python; s=scripts/screen_spatial_staging
case "${1:-}" in bind|stage|run) a=$1; shift ;; *) exit 2 ;; esac
"$p" "$s/bind.py" "$r" "$r/../spatial-motion"
case "$a" in
 stage)
  test "$(git branch --show-current)" = experiment/screen-spatial
  test -z "$(git status --porcelain --untracked-files=no)"
  git push -u origin experiment/screen-spatial
  "$p" -m cloudrun push-data "$r/reserved" data/screen-spatial-78m-v1 > "$r/upload-scenes.log"
  "$p" -m cloudrun push-data "$r/qualified" data/screen-spatial-weights-v1 > "$r/upload-weights.log"
  "$p" "$s/market.py" > "$r/quote.log"
  ;;
 run)
  "$p" "$s/market.py" "$@" > "$r/plan.log"
  "$p" "$s/market.py" "$@" --launch > "$r/cloud.log" 2>&1
  "$p" -m cloudrun status screen-spatial > "$r/status.log"
  "$p" -m cloudrun pull screen-spatial "$r/results" > "$r/pull.log"
  ;;
esac
