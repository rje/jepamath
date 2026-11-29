#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/two-trip-score
source="$r/../two-trip-confirm/reserved"
p=/home/rje/anaconda3/bin/python
cd "$r/code";export PYTHONPATH="$PWD/src:$PWD/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
fam=$1;action=$2;shift 2
case "$fam" in direct|history) ;; *) exit 2;; esac
job="hidden-one-two-trip-$fam"
"$p" scripts/two_trip_confirmation/bind.py "$fam"
case "$action" in
  bind) ;;
  quote)
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "two-trip-$fam"
    ;;
  stage)
    test "$(git branch --show-current)" = experiment/two-trip-score
    test -z "$(git status --porcelain --untracked-files=no)"
    git push origin HEAD:refs/heads/experiment/two-trip-score
    "$p" -m cloudrun push-data "$source" data/two-trip-90m-v1 > "$r/upload-scenes-$fam.log"
    "$p" -m cloudrun push-data "$r/weights-$fam" "data/two-trip-90m-models-$fam-v1" > "$r/upload-weights-$fam.log"
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "two-trip-$fam"
    ;;
  run)
    test -s "$r/quote-two-trip-$fam.json"
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "two-trip-$fam" "$@" --launch > "$r/cloud-$fam.log" 2>&1
    "$p" -m cloudrun status "$job" > "$r/status-$fam.log"
    "$p" -m cloudrun pull "$job" "$r/results-$fam" > "$r/pull-$fam.log"
    "$p" scripts/two_trip_confirmation/run.py audit "$fam" "$r/weights-$fam" "$source" "$r/../site-choice-s0/payload" "$r/results-$fam" > "$r/audit-$fam.log"
    ;;
  *) exit 2;;
esac
