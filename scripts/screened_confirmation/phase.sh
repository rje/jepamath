#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/screen-phase
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
s=scripts/screened_confirmation
case "${1:-}" in
  bind|stage|run) action=$1; shift ;;
  *) echo "Usage: bash phase.sh bind|stage|run [--mode bid|on-demand --machines ID --max-estimate USD]" >&2; exit 2 ;;
esac
"$p" "$s/prepare_phase.py" "$r" "$r/../phase-coverage" "$r/../site-choice-s0/payload" "$r/../mixed-motion"
case "$action" in
  stage)
    test "$(git branch --show-current)" = experiment/screen-phase
    test -z "$(git status --porcelain --untracked-files=no)"
    git push origin HEAD:refs/heads/experiment/screen-phase
    "$p" -m cloudrun push-data "$r/reserved" data/screen-phase-70m-v1 > "$r/upload-scenes.log"
    "$p" -m cloudrun push-data "$r/qualified-phase" data/hidden-one-phase-weights-v1 > "$r/upload-heads.log"
    "$p" "$s/market_ordinary8192.py" --profile phase
    ;;
  run)
    test -s "$r/quote-phase.json"
    "$p" "$s/market_ordinary8192.py" --profile phase "$@" --launch > "$r/cloud.log" 2>&1
    "$p" -m cloudrun status hidden-one-phase > "$r/status.log"
    "$p" -m cloudrun pull hidden-one-phase "$r/results" > "$r/pull.log"
    ;;
esac
