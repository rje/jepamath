#!/bin/bash
set -eu
r=/mnt/data/jepamath/hidden-one
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" PYTHONUNBUFFERED=1
p=/home/rje/anaconda3/bin/python
scripts=scripts/screened_confirmation
case "${1:-}" in
    bind|stage|run) action=$1; shift ;;
    *) echo "Usage: bash ordinary8192.sh bind|stage|run [--mode bid|on-demand --machines ID...]" >&2; exit 2 ;;
esac
"$p" "$scripts/prepare_ordinary_scale.py" "$r/../ordinary-scale" "$r" "$r/../site-choice-s0/payload" "$r/qualified-ordinary8192"
case "$action" in
    stage)
        test "$(git branch --show-current)" = experiment/screened-confirmation
        test -z "$(git status --porcelain --untracked-files=no)"
        git push origin HEAD:refs/heads/experiment/screened-confirmation
        "$p" -m cloudrun push-data "$r/reserved" data/hidden-one-reserved-v1 > "$r/upload-ordinary8192-scenes.log"
        "$p" -m cloudrun push-data "$r/qualified-ordinary8192" data/hidden-one-ordinary8192-weights-v1 > "$r/upload-ordinary8192-heads.log"
        "$p" "$scripts/market_ordinary8192.py"
        ;;
    run)
        test -s "$r/quote-ordinary8192.json"
        "$p" "$scripts/market_ordinary8192.py" "$@" --launch > "$r/cloud-ordinary8192.log" 2>&1
        "$p" -m cloudrun status hidden-one-ordinary8192 > "$r/status-ordinary8192.log"
        "$p" -m cloudrun pull hidden-one-ordinary8192 "$r/ordinary8192-results" > "$r/pull-ordinary8192.log"
        ;;
esac
