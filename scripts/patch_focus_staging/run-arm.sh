#!/bin/bash
set -eu
r=/mnt/data/jepamath/patch-focus
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
seed=$1
shift
mkdir -p "$r/s$seed"
"$p" scripts/patch_focus_staging/market.py "$seed" "$@" --launch > "$r/s$seed/cloud.log" 2>&1
"$p" -m cloudrun status "patch-focus-s$seed" > "$r/s$seed/status.log"
"$p" -m cloudrun pull "patch-focus-s$seed" "$r/s$seed/results" > "$r/s$seed/pull.log"
for step in 5000 30000 100000; do
    "$p" scripts/mixed_motion_results.py "$r/payload/manifest.json" "$r/s$seed/results" "plain$seed" "$step" --patch-focus > "$r/s$seed/analysis-$step.tmp"
    mv "$r/s$seed/analysis-$step.tmp" "$r/s$seed/analysis-$step.json"
done
