#!/bin/bash
set -eu
r=/mnt/data/jepamath/empty-claw-confirm
cd "$r/code"
p=/home/rje/anaconda3/bin/python
export PYTHONPATH="$r/code/src:$r/code/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
 pack) exec "$p" scripts/payload_staging/prepare.py pack "$r";;
 bind|stage|run) action=$1; shift;;
 *) exit 2;;
esac
"$p" scripts/payload_staging/prepare.py bind "$r"
case "$action" in
 bind) ;;
 stage)
  test "$(git branch --show-current)" = experiment/empty-claw-confirm
  test -z "$(git status --porcelain --untracked-files=no)"
  git push origin HEAD:refs/heads/experiment/empty-claw-confirm
  "$p" -m cloudrun push-data "$r/reserved" data/empty-claw-79m-v1 > "$r/upload-scenes.log"
  "$p" -m cloudrun push-data "$r/release" data/empty-claw-79m-direct-release-v1 > "$r/upload-release.log"
  "$p" scripts/screened_confirmation/market_ordinary8192.py --profile payload-direct
  ;;
 run)
  "$p" scripts/screened_confirmation/market_ordinary8192.py --profile payload-direct "$@" --launch > "$r/cloud.log" 2>&1
  "$p" -m cloudrun status hidden-one-payload-direct > "$r/status.log"
  "$p" -m cloudrun pull hidden-one-payload-direct "$r/results" > "$r/pull.log"
  ;;
esac
