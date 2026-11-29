#!/bin/bash
set -eu
r=/mnt/data/jepamath/patch-focus
c=$1
bash /mnt/data/jepamath/order-learning/render-ordinary.sh "$r/ordinary-confirm" test "$c" --count 64 --first-seed 66000000
bash /mnt/data/jepamath/direction-pair/render.sh "$r/exact-confirm" "$c" --count 32 --base 67000000
bash /mnt/data/jepamath/position-direction/render.sh "$r/crossed-confirm" "$c" --count 32 --base 68000000
