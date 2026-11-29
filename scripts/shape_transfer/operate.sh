#!/bin/bash
set -eu
r=/mnt/data/jepamath/shape-confirmation
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
 stage)
   "$p" scripts/shape_transfer/qualify.py > "$r/qualification.log"
   git add scripts/shape_transfer/identity.json
   if ! git diff --cached --quiet; then git commit -m 'Bind physically qualified 119M comparisons'; fi
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/shape-confirmation
   "$p" -m cloudrun push-data "$r/inputs" data/shape-confirmation-119m-v1 > "$r/upload.log"
   "$p" scripts/shape_transfer/market.py > "$r/quote.log"
   ;;
 run)
   shift
   "$p" scripts/shape_transfer/market.py "$@" --launch > "$r/cloud.log" 2>&1
   "$p" -m cloudrun status shape-confirmation > "$r/status.log"
   "$p" -m cloudrun pull shape-confirmation "$r/results" > "$r/pull.log"
   "$p" scripts/shape_transfer/evaluate.py audit "$r/inputs" "$r/../visible-rearrangements/weights" "$r/../site-choice-s0/payload" "$r/results/plain" > "$r/audit.log"
   "$p" scripts/shape_transfer/evaluate.py audit "$r/inputs" "$r/../object-pretraining/weights" "$r/../object-pretraining/refs" "$r/results/object" --prefix object >> "$r/audit.log"
   "$p" scripts/object_pretraining/shape_comparison.py > "$r/paired-audit.log"
   ;;
 *) exit 2;;
esac
