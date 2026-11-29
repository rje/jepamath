#!/bin/bash
set -eu
r=/mnt/data/jepamath/postlanding-80m
p=/home/rje/anaconda3/bin/python
s=scripts/postlanding_staging
market=scripts/screened_confirmation/market_ordinary8192.py
cd "$r/code"
export PYTHONPATH="$r/code/src:$r/code/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
stage=$1
shift
case "$stage" in open|opaque) ;; *) exit 2 ;; esac
action=$1
shift
profile="postlanding-$stage"
job="hidden-one-$profile"
"$p" "$s/bind.py" "$r" "$r/../late-experience" "$r/../site-choice-s0/payload"
if test "$stage" = opaque; then
    "$p" "$s/audit.py" "$r" open > "$r/open-release-check.log"
    "$p" -c 'from pathlib import Path; from postlanding_score import read,verify_open_release; p=Path("/mnt/data/jepamath/postlanding-80m"); a=read(p/"open-audit.json"); assert a["intact_both_pass"] is True and read(p/"release/release.json")==a; verify_open_release(p/"release",read(p/"weights/weights.json"),read(p/"opaque/manifest.json"))'
fi
case "$action" in
    stage)
        test "$(git branch --show-current)" = experiment/postlanding-80m
        test -z "$(git status --porcelain --untracked-files=no)"
        git push origin HEAD:refs/heads/experiment/postlanding-80m
        "$p" -m cloudrun push-data "$r/weights" data/postlanding-80m-weights-v1 > "$r/upload-weights.log"
        "$p" -m cloudrun push-data "$r/$stage" "data/postlanding-80m-$stage-v1" > "$r/upload-$stage.log"
        if test "$stage" = opaque; then
            "$p" -m cloudrun push-data "$r/release" data/postlanding-80m-open-release-v1 > "$r/upload-release.log"
        fi
        "$p" "$market" --profile "$profile"
        ;;
    run)
        test -s "$r/quote-$profile.json"
        "$p" "$market" --profile "$profile" "$@" --launch > "$r/cloud-$stage.log" 2>&1
        "$p" -m cloudrun status "$job" > "$r/status-$stage.log"
        "$p" -m cloudrun pull "$job" "$r/$stage-results" > "$r/pull-$stage.log"
        "$p" "$s/audit.py" "$r" "$stage" > "$r/audit-$stage.log"
        ;;
    bind) ;;
    *) exit 2 ;;
esac
