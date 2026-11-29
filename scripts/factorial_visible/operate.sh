#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/visible-factorial/confirmation
p=/home/rje/anaconda3/bin/python
cd "$r/../code"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
action=$1; shift
case "$action" in
 stage)
   test -s scripts/factorial_visible/input-identity.json
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/factorial-visible
   "$p" -m cloudrun push-data "$r/inputs" data/visible-factorial-103m-v1 > "$r/upload.log"
   ;;
 quote) "$p" scripts/factorial_visible/market.py;;
 run)
   "$p" scripts/factorial_visible/market.py "$@" --launch > "$r/cloud.log" 2>&1
   "$p" -m cloudrun status visible-factorial-103m > "$r/status.log"
   "$p" -m cloudrun pull visible-factorial-103m "$r/results" > "$r/pull.log"
   "$p" scripts/factorial_visible/score.py audit "$r/inputs" /mnt/data/jepamath/site-choice-s0/payload "$r/results" > "$r/audit.log"
   ;;
 *) exit 2;;
esac
