#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/screen-routing
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
s=scripts/screened_confirmation
case "${1:-}" in
  bind|stage|run) action=$1; shift ;;
  *) echo "Usage: bash routing.sh bind|stage|run [--mode bid|on-demand --machines ID --max-estimate USD]" >&2; exit 2 ;;
esac
"$p" "$s/prepare_routing.py" "$r" "$r/../phase-routing" "$r/../site-choice-s0/payload"
case "$action" in
  stage)
    test "$(git branch --show-current)" = experiment/screen-routing
    test -z "$(git status --porcelain --untracked-files=no)"
    git push origin HEAD:refs/heads/experiment/screen-routing
    "$p" -m cloudrun push-data "$r/reserved" data/screen-routing-72m-v1 > "$r/upload-scenes.log"
    "$p" -m cloudrun push-data "$r/qualified-routing" data/hidden-one-routing-weights-v1 > "$r/upload-heads.log"
    "$p" "$s/market_ordinary8192.py" --profile routing
    ;;
  run)
    test -s "$r/quote-routing.json"
    "$p" "$s/market_ordinary8192.py" --profile routing "$@" --launch > "$r/cloud.log" 2>&1
    "$p" -m cloudrun status hidden-one-routing > "$r/status.log"
    "$p" -m cloudrun pull hidden-one-routing "$r/results" > "$r/pull.log"
    ;;
esac
