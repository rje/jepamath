#!/bin/bash
set -eu
r=/mnt/data/jepamath/hidden-one
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
scripts=scripts/screened_confirmation
case "${1:-}" in
    bind|stage|run) action=$1; shift ;;
    *) echo "Usage: bash patch-focus.sh bind|stage|run [--mode bid|on-demand --machines ID...]" >&2; exit 2 ;;
esac
"$p" "$scripts/prepare_patch_focus.py" "$r/../patch-focus" "$r/../ordinary-scale" "$r" "$r/../mixed-motion" "$r/../site-choice-s0/payload" "$r/qualified-patch-focus"
case "$action" in
    stage)
        test "$(git branch --show-current)" = experiment/screened-confirmation
        test -z "$(git status --porcelain --untracked-files=no)"
        git push origin HEAD:refs/heads/experiment/screened-confirmation
        "$p" -m cloudrun push-data "$r/reserved" data/hidden-one-reserved-v1 > "$r/upload-patch-focus-scenes.log"
        "$p" -m cloudrun push-data "$r/qualified-patch-focus" data/hidden-one-patch-focus-weights-v1 > "$r/upload-patch-focus-heads.log"
        "$p" "$scripts/market_ordinary8192.py" --profile patch-focus
        ;;
    run)
        test -s "$r/quote-patch-focus.json"
        "$p" "$scripts/market_ordinary8192.py" --profile patch-focus "$@" --launch > "$r/cloud-patch-focus.log" 2>&1
        "$p" -m cloudrun status hidden-one-patch-focus > "$r/status-patch-focus.log"
        "$p" -m cloudrun pull hidden-one-patch-focus "$r/patch-focus-results" > "$r/pull-patch-focus.log"
        ;;
esac
