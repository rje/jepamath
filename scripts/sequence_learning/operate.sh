#!/bin/bash
set -eu
r=/mnt/data/jepamath/sequence-learning
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
action=$1
shift
case "$action" in
  freeze)
    "$p" scripts/sequence_learning/package.py "$1" > "$r/qualification-$1.log"
    ;;
  stage-fit)
    test -s "$r/renderer-replay.json"
    test -s scripts/sequence_learning/test-identity.json
    test -s scripts/sequence_learning/fit-identity.json
    git add scripts/sequence_learning/fit-identity.json scripts/sequence_learning/test-identity.json
    if ! git diff --cached --quiet; then git commit -m 'Bind recurrent training and independent evaluation movies'; fi
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/sequence-learning
    "$p" -m cloudrun push-data "$r/payload" data/sequence-learning-117m-v1 > "$r/upload-fit.log"
    "$p" -m cloudrun push-data "$r/heldout" data/sequence-learning-118m-v1 > "$r/upload-test.log"
    ;;
  quote) "$p" scripts/sequence_learning/market.py "$@";;
  run)
    i=$1; shift
    d="$r/s$i"; mkdir -p "$d"
    "$p" scripts/sequence_learning/market.py "sequence-learning-s$i" "$@" --launch > "$d/cloud.log" 2>&1
    "$p" -m cloudrun status "sequence-learning-s$i" > "$d/status.log"
    "$p" -m cloudrun pull "sequence-learning-s$i" "$d/results" > "$d/pull.log"
    ;;
  stage-eval)
    "$p" scripts/sequence_learning/bind.py
    git add scripts/sequence_learning/models-identity.json
    if ! git diff --cached --quiet; then git commit -m 'Bind both recurrent fits and their matched controls'; fi
    test -z "$(git status --porcelain)"
    git push origin HEAD:refs/heads/experiment/sequence-learning
    "$p" -m cloudrun push-data "$r/weights" data/sequence-learning-models-v1 > "$r/upload-weights.log"
    ;;
  run-eval)
    "$p" scripts/sequence_learning/market.py sequence-learning-eval "$@" --launch > "$r/eval-cloud.log" 2>&1
    "$p" -m cloudrun status sequence-learning-eval > "$r/eval-status.log"
    "$p" -m cloudrun pull sequence-learning-eval "$r/results" > "$r/eval-pull.log"
    "$p" scripts/sequence_learning/evaluate.py audit "$r/heldout" "$r/weights" "$r/../site-choice-s0/payload" "$r/results" > "$r/eval-audit.log"
    "$p" scripts/sequence_learning/comparator.py audit "$r/heldout" "$r/weights" "$r/../two-trip-score/weights-history" "$r/../site-choice-s0/payload" "$r/results" >> "$r/eval-audit.log"
    ;;
  *) exit 2;;
esac
