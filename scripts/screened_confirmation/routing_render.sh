#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/screen-routing
cd "$r/renderer"
export PYTHONPATH="/mnt/data/jepamath/direction-pair/native:$r/renderer/src:$r/renderer/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan
exec /home/rje/anaconda3/bin/python scripts/hidden_one_items.py "$r/scenes" "$1" --first 72000000 --count 64
