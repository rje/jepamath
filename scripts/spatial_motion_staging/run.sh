#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/spatial-motion
cd "$r/code"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
dir=scripts/spatial_motion_staging
case "$1" in
 stage)
   test -s "$r/qualification.json"
   "$p" -m cloudrun push-data "$r/payload" data/spatial-motion-77m-v1 > "$r/upload.log"
   "$p" "$dir/verify_upload.py" > "$r/remote-verify.log"
   for i in 0 1; do "$p" "$dir/market.py" "$i" > "$r/quote-s$i.log"; done
   ;;
 run)
   shift; i=$1; shift
   o="$r/s$i"; mkdir -p "$o"
   "$p" "$dir/market.py" "$i" "$@" > "$o/plan.log"
   "$p" "$dir/market.py" "$i" "$@" --launch > "$o/cloud.log" 2>&1
   "$p" -m cloudrun status "spatial-motion-s$i" > "$o/status.log"
   "$p" -m cloudrun pull "spatial-motion-s$i" "$o/results" > "$o/pull.log"
   "$p" scripts/spatial_motion_results.py "$r" "plain$i" > "$o/analysis.log"
   ;;
 *) exit 2 ;;
esac
