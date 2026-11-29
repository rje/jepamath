#!/bin/bash
set -eu
r=/mnt/data/jepamath/screen-experience
cd "$r/renderer"
export PYTHONPATH="/mnt/data/jepamath/direction-pair/native:$r/renderer/src:$r/renderer/scripts:$r/code/src:$r/code/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /home/rje/anaconda3/bin/python "$r/code/scripts/screen_experience_staging/package.py" "$r" "$1"
