#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/screen-routing
for c in 0 1 2 3; do
 while systemctl --user is-active --quiet "screen-routing-input-$c"; do sleep 4; done
 test -s "$r/scenes/cell-$c/manifest.json"
 while ! test -s "$r/../phase-routing/ordinary-confirm/test-$c/manifest.json"; do sleep 4; done
done
cd "$r/renderer"
export PYTHONPATH="/mnt/data/jepamath/direction-pair/native:$r/renderer/src:$r/renderer/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan
exec /home/rje/anaconda3/bin/python "$r/code/scripts/screened_confirmation/qualify_reserved.py" "$r" 72000000
