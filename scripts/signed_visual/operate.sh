#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/signed-learning
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
action=$1
shift
case "$action" in
  stage-fit)
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/signed-visual-learning
    "$p" -m cloudrun push-data "$r/payload" data/signed-learning-97m-v1 > "$r/upload-fit.log"
    ;;
  quote) "$p" scripts/signed_visual/market.py "$@";;
  run)
    i=$1; shift
    dest="$r/s$i"; mkdir -p "$dest"
    "$p" scripts/signed_visual/market.py "$i" "$@" --launch > "$dest/cloud.log" 2>&1
    "$p" -m cloudrun status "signed-learning-s$i" > "$dest/status.log"
    "$p" -m cloudrun pull "signed-learning-s$i" "$dest/results" > "$dest/pull.log"
    ;;
  stage-eval)
    "$p" scripts/signed_visual/bind.py
    "$p" -m cloudrun push-data "$r/weights" data/signed-learning-99m-models-v1 > "$r/upload-models.log"
    "$p" -m cloudrun push-data "$r/heldout" data/signed-learning-99m-v1 > "$r/upload-heldout.log"
    ;;
  quote-eval) "$p" scripts/signed_visual/eval_market.py;;
  run-eval)
    "$p" scripts/signed_visual/eval_market.py "$@" --launch > "$r/eval-cloud.log" 2>&1
    "$p" -m cloudrun status hidden-one-signed-learning > "$r/eval-status.log"
    "$p" -m cloudrun pull hidden-one-signed-learning "$r/results" > "$r/eval-pull.log"
    "$p" scripts/signed_visual/evaluate.py audit "$r/heldout" "$r/weights" /mnt/data/jepamath/site-choice-s0/payload "$r/results" > "$r/eval-audit.log"
    ;;
  *) exit 2;;
esac
