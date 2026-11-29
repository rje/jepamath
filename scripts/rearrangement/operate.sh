#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/visible-rearrangements
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
action=$1
shift
case "$action" in
 stage-fit)
   for split in train arrays heldout; do test -s "scripts/rearrangement/$split-identity.json"; done
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/rearrangement-learning
   "$p" -m cloudrun push-data "$r/train/inputs" data/rearrangement-105m-v1 > "$r/upload-fit.log"
   ;;
 quote) "$p" scripts/rearrangement/market.py "$@" ;;
 run)
   i=$1; shift
   dest="$r/s$i"; mkdir -p "$dest"
   "$p" scripts/rearrangement/market.py "rearrangement-s$i" "$@" --launch > "$dest/cloud.log" 2>&1
   "$p" -m cloudrun status "rearrangement-s$i" > "$dest/status.log"
   "$p" -m cloudrun pull "rearrangement-s$i" "$dest/results" > "$dest/pull.log"
   ;;
 stage-eval)
   "$p" scripts/rearrangement/bind.py
   git add scripts/rearrangement/models-identity.json
   if ! git diff --cached --quiet; then git commit -m 'Bind four audited rearrangement learning heads'; fi
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/rearrangement-learning
   "$p" -m cloudrun push-data "$r/heldout/inputs" data/rearrangement-106m-v1 > "$r/upload-heldout.log"
   "$p" -m cloudrun push-data "$r/arrays/inputs" data/rearrangement-107m-v1 > "$r/upload-arrays.log"
   "$p" -m cloudrun push-data "$r/weights" data/rearrangement-models-v1 > "$r/upload-weights.log"
   ;;
 run-eval)
   "$p" scripts/rearrangement/market.py rearrangement-eval "$@" --launch > "$r/eval-cloud.log" 2>&1
   "$p" -m cloudrun status rearrangement-eval > "$r/eval-status.log"
   "$p" -m cloudrun pull rearrangement-eval "$r/results" > "$r/eval-pull.log"
   "$p" scripts/rearrangement/evaluate.py audit "$r/heldout/inputs" "$r/arrays/inputs" "$r/weights" /mnt/data/jepamath/site-choice-s0/payload "$r/results" > "$r/eval-audit.log"
   "$p" scripts/rearrangement/challenge.py score > "$r/challenge-audit.log"
   ;;
 *) exit 2 ;;
esac
