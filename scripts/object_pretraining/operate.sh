#!/bin/bash
set -eu
r=/mnt/data/jepamath/object-pretraining
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
act=$1; shift
case "$act" in
 stage)
   test -s scripts/object_pretraining/parents.json
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/object-pretraining
   for i in 0 1; do "$p" -m cloudrun push-data "$r/refs/object$i" "data/object-comparison-ref-v1/object$i" > "$r/upload-$i.log"; done
   ;;
 quote) "$p" scripts/object_pretraining/market.py "$@";;
 run)
   i=$1; shift
   d="$r/s$i"; mkdir -p "$d"
   "$p" scripts/object_pretraining/market.py "object-comparison-s$i" "$@" --launch > "$d/cloud.log" 2>&1
   "$p" -m cloudrun status "object-comparison-s$i" > "$d/status.log"
   "$p" -m cloudrun pull "object-comparison-s$i" "$d/results" > "$d/pull.log"
   ;;
 stage-eval)
   "$p" -c 'from pathlib import Path; from rearrangement.bind import bind; bind(Path("/mnt/data/jepamath/object-pretraining"),"object")'
   git add scripts/object_pretraining/models-identity.json
   if ! git diff --cached --quiet; then git commit -m 'Bind both renderer-ID comparison fits'; fi
   test -z "$(git status --porcelain)"
   git push origin HEAD:refs/heads/experiment/object-pretraining
   "$p" -m cloudrun push-data "$r/weights" data/object-comparison-models-v1 > "$r/upload-models.log"
   ;;
 run-eval)
   "$p" scripts/object_pretraining/market.py object-comparison-eval "$@" --launch > "$r/eval-cloud.log" 2>&1
   "$p" -m cloudrun status object-comparison-eval > "$r/eval-status.log"
   "$p" -m cloudrun pull object-comparison-eval "$r/results" > "$r/eval-pull.log"
   "$p" scripts/rearrangement/evaluate.py audit "$r/heldout/inputs" "$r/arrays/inputs" "$r/weights" "$r/refs" "$r/results" --prefix object > "$r/eval-audit.log"
   "$p" scripts/object_pretraining/compare.py > "$r/paired-audit.log"
   ;;
 *) exit 2;;
esac
