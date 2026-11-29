#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/phase-routing
cd "$r/code"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
s=scripts/phase_routing_staging
case "$1" in
 stage)
  "$p" "$s/package.py" "$r" > "$r/package.log"
  "$p" -m cloudrun push-data "$r/payload" data/phase-routing-71m-v1 > "$r/upload.log"
  "$p" "$s/verify_upload.py" > "$r/remote-verify.log"
  "$p" "$s/market.py" > "$r/quote.log"
 ;;
 run)
  shift
  "$p" "$s/market.py" "$@" > "$r/plan.log"
  "$p" "$s/market.py" "$@" --launch > "$r/cloud.log" 2>&1
  "$p" -m cloudrun status phase-routing > "$r/status.log"
  "$p" -m cloudrun pull phase-routing "$r/results" > "$r/pull.log"
  "$p" scripts/phase_routing_results.py "$r" > "$r/analysis.log"
 ;;
 *) exit 2;;
esac
