#!/bin/bash
set -eu
r=/mnt/data/jepamath/late-experience
cd "$r/code"
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
i=$1;shift
mkdir -p "$r/s$i"
"$p" scripts/late_experience_staging/market.py "$i" "$@" --launch > "$r/s$i/cloud.log" 2>&1
"$p" -m cloudrun status "late-experience-s$i" > "$r/s$i/status.log"
"$p" -m cloudrun pull "late-experience-s$i" "$r/s$i/results" > "$r/s$i/pull.log"
"$p" scripts/late_experience_staging/verify.py "$r" "$i"
