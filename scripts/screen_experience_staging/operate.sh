#!/bin/bash
set -eu
r=/mnt/data/jepamath/screen-experience
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH="$PWD/src:$PWD/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "$1" in
    stage-fit)
        test -s "$r/payload/manifest.json"
        "$p" -m cloudrun push-data "$r/payload" data/screen-experience-fit-v1
        "$p" scripts/screen_experience_staging/market.py 0
        "$p" scripts/screen_experience_staging/market.py 1
        ;;
    run-fit)
        i=$2
        test "$i" = 0 || test "$i" = 1
        shift 2
        mkdir -p "$r/s$i"
        "$p" scripts/screen_experience_staging/market.py "$i" "$@" --launch > "$r/s$i/cloud.log" 2>&1
        "$p" -m cloudrun status "screen-experience-s$i" > "$r/s$i/status.log"
        "$p" -m cloudrun pull "screen-experience-s$i" "$r/s$i/results" > "$r/s$i/pull.log"
        for k in 5000 30000 100000; do
            "$p" scripts/screen_experience_results.py "$r/payload/manifest.json" "$r/s$i/results" "plain$i" "$k" "$r/s$i/analysis-$k.json"
        done
        ;;
    stage-confirm)
        "$p" scripts/screen_experience_staging/bind.py "$r"
        "$p" -m cloudrun push-data "$r/held" data/screen-experience-held75-v1
        "$p" -m cloudrun push-data "$r/qualified" data/screen-experience-qualified-v1
        "$p" scripts/screen_experience_staging/market.py confirm
        ;;
    run-confirm)
        shift
        "$p" scripts/screen_experience_staging/bind.py "$r"
        "$p" scripts/screen_experience_staging/market.py confirm "$@" --launch > "$r/confirm-cloud.log" 2>&1
        "$p" -m cloudrun status screen-experience-confirm > "$r/confirm-status.log"
        "$p" -m cloudrun pull screen-experience-confirm "$r/confirm-results" > "$r/confirm-pull.log"
        ;;
    *) exit 2 ;;
esac
