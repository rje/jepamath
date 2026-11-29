#!/bin/bash
set -eu
r=/mnt/data/jepamath/screen-experience
family=$1
cell=$2
if test "$family" = ordinary; then
    exec bash /mnt/data/jepamath/order-learning/render-ordinary.sh "$r/ordinary" test "$cell" --count 64 --first-seed 74000000
fi
case "$family" in
    fit) base=73000000; count=256 ;;
    confirm) base=75000000; count=64 ;;
    *) exit 2 ;;
esac
cd "$r/renderer"
export PYTHONPATH="/mnt/data/jepamath/direction-pair/native:$r/renderer/src:$r/renderer/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WGPU_BACKEND=vulkan
exec /home/rje/anaconda3/bin/python scripts/hidden_one_items.py "$r/$family" "$cell" --first "$base" --count "$count"
