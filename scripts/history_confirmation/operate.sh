#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/history-confirm
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH="$PWD/src:$PWD/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
stage=$1;action=$2;shift 2
case "$stage" in
  payload) source="$r/../history-82m/reserved";prefix=data/history-82m-payload-v1;;
  open|opaque) source="$r/../history-83m/$stage";prefix="data/history-83m-$stage-v1";;
  *) exit 2;;
esac
profile="history-$stage";job="hidden-one-$profile"
"$p" scripts/history_confirmation/bind.py
if test "$stage" = opaque; then
    "$p" scripts/history_confirmation/run.py audit open "$r/weights" "$r/../history-83m/open" "$r/../site-choice-s0/payload" "$r/open-results" --release "$r/release" > "$r/open-release-check.log"
    "$p" -c 'from pathlib import Path; from history_confirmation.run import read,released; from history_confirmation.common import verify_rows; r=Path("/mnt/data/jepamath/history-confirm"); released(read(r/"weights/models.json"),r/"release",verify_rows(read(r.parent/"history-83m/opaque/manifest.json")["rows"],83))'
fi
case "$action" in
  bind) ;;
  stage)
    test "$(git branch --show-current)" = experiment/history-confirm
    test -z "$(git status --porcelain --untracked-files=no)"
    git push origin HEAD:refs/heads/experiment/history-confirm
    "$p" -m cloudrun push-data "$r/weights" data/history-81m-models-v1 > "$r/upload-weights.log"
    "$p" -m cloudrun push-data "$source" "$prefix" > "$r/upload-$stage.log"
    if test "$stage" = opaque; then "$p" -m cloudrun push-data "$r/release" data/history-83m-open-release-v1 > "$r/upload-release.log"; fi
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "$profile"
    ;;
  run)
    test -s "$r/quote-$profile.json"
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "$profile" "$@" --launch > "$r/cloud-$stage.log" 2>&1
    "$p" -m cloudrun status "$job" > "$r/status-$stage.log"
    "$p" -m cloudrun pull "$job" "$r/$stage-results" > "$r/pull-$stage.log"
    "$p" scripts/history_confirmation/run.py audit "$stage" "$r/weights" "$source" "$r/../site-choice-s0/payload" "$r/$stage-results" --release "$r/release" > "$r/audit-$stage.log"
    ;;
  *) exit 2;;
esac
