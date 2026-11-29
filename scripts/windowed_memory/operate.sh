#!/bin/bash
set -eu
r=/mnt/data/jepamath/windowed-memory
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
  stage)
    "$p" scripts/windowed_memory/qualify.py > "$r/qualification.log"
    git add scripts/windowed_memory/identity.json
    if ! git diff --cached --quiet; then git commit -m 'Bind qualified independent event-window panel'; fi
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/windowed-memory
    "$p" -m cloudrun push-data "$r/inputs" data/windowed-memory-110m-v1 > "$r/upload.log"
    "$p" scripts/windowed_memory/market.py > "$r/quote.log"
    ;;
  run)
    shift
    "$p" scripts/windowed_memory/market.py "$@" --launch > "$r/cloud.log" 2>&1
    "$p" -m cloudrun status windowed-memory > "$r/status.log"
    "$p" -m cloudrun pull windowed-memory "$r/results" > "$r/pull.log"
    "$p" scripts/windowed_memory/run.py audit history "$r/../two-trip-score/weights-history" "$r/inputs" "$r/../site-choice-s0/payload" "$r/results" > "$r/audit.log"
    ;;
  *) exit 2;;
esac
