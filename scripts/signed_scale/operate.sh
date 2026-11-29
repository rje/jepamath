#!/bin/bash
set -eu
r=/mnt/data/jepamath/signed-scale
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
action=$1
shift
case "$action" in
  freeze)
    "$p" scripts/signed_scale/prepare.py "$1" > "$r/qualification-$1.log"
    ;;
  stage-fit)
    test -s "$r/renderer-replay.json"
    test -s scripts/signed_scale/test-identity.json
    test -s scripts/signed_scale/fit-identity.json
    git add scripts/signed_scale/fit-identity.json scripts/signed_scale/test-identity.json
    if ! git diff --cached --quiet; then git commit -m 'Bind expanded signed fit and independent evaluation movies'; fi
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/signed-scale
    "$p" -m cloudrun push-data "$r/payload" data/signed-scale-111m-v1 > "$r/upload-fit.log"
    "$p" -m cloudrun push-data "$r/test" data/signed-scale-112m-v1 > "$r/upload-test.log"
    ;;
  quote) "$p" scripts/signed_scale/market.py "$@";;
  run)
    i=$1; shift
    d="$r/s$i"; mkdir -p "$d"
    "$p" scripts/signed_scale/market.py "signed-scale-s$i" "$@" --launch > "$d/cloud.log" 2>&1
    "$p" -m cloudrun status "signed-scale-s$i" > "$d/status.log"
    "$p" -m cloudrun pull "signed-scale-s$i" "$d/results" > "$d/pull.log"
    ;;
  stage-eval)
    "$p" scripts/signed_scale/bind.py
    git add scripts/signed_scale/models-identity.json
    if ! git diff --cached --quiet; then git commit -m 'Bind both training populations and their checkpoint histories'; fi
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/signed-scale
    "$p" -m cloudrun push-data "$r/weights" data/signed-scale-models-v1 > "$r/upload-weights.log"
    ;;
  run-eval)
    "$p" scripts/signed_scale/market.py signed-scale-eval "$@" --launch > "$r/eval-cloud.log" 2>&1
    "$p" -m cloudrun status signed-scale-eval > "$r/eval-status.log"
    "$p" -m cloudrun pull signed-scale-eval "$r/results" > "$r/eval-pull.log"
    "$p" scripts/signed_scale/evaluate.py audit "$r/test" "$r/weights" "$r/../site-choice-s0/payload" "$r/results" > "$r/eval-audit.log"
    ;;
  *) exit 2;;
esac
