#!/bin/bash
set -eu
r=/mnt/data/jepamath/patch-focus
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/home/rje/anaconda3/bin/python
if ! test -s "$r/payload/weights.npz"; then
    "$p" scripts/patch_focus.py "$r/../mixed-motion/payload" "$r/payload/weights.npz"
fi
"$p" scripts/patch_focus_staging/qualify.py "$r"
"$p" scripts/patch_focus_staging/package.py "$r"
for i in 0 1; do
    "$p" scripts/patch_focus_staging/market.py "$i" > "$r/quote-s$i.log"
done
