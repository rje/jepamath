#!/bin/bash
set -eu
r=/mnt/data/jepamath/phase-coverage
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
seed=$1
shift
mkdir -p "$r/s$seed"
"$p" scripts/patch_focus_staging/market.py "$seed" --study phase-coverage "$@" --launch > "$r/s$seed/cloud.log" 2>&1
"$p" -m cloudrun status "phase-coverage-s$seed" > "$r/s$seed/status.log"
"$p" -m cloudrun pull "phase-coverage-s$seed" "$r/s$seed/results" > "$r/s$seed/pull.log"
for step in 5000 30000 100000; do
    "$p" scripts/phase_coverage_results.py "$r/payload/manifest.json" "$r/s$seed/results" "plain$seed" "$step" "$r/s$seed/analysis-$step.json"
done
