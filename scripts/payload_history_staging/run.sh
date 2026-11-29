#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/payload-history
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
d=scripts/payload_history_staging
case "$1" in
 stage)
   "$p" "$d/package.py" package
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/payload-history
   "$p" -m cloudrun push-data "$r/payload" data/payload-history-81m-v1 > "$r/upload.log"
   "$p" "$d/verify_upload.py" > "$r/verify-upload.log"
   ;;
 quote)
   "$p" "$d/market.py" "$2"
   ;;
 run)
   shift; i=$1; shift
   o="$r/s$i"; mkdir -p "$o"
   "$p" "$d/market.py" "$i" "$@" > "$o/plan.log"
   "$p" "$d/market.py" "$i" "$@" --launch > "$o/cloud.log" 2>&1
   "$p" -m cloudrun status "payload-history-s$i" > "$o/status.log"
   "$p" -m cloudrun pull "payload-history-s$i" "$o/results" > "$o/pull.log"
   "$p" "$d/verify_fit.py" "$i" > "$o/fit-verification.log"
   ;;
 *) exit 2;;
esac
