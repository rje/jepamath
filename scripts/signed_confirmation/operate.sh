#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/signed-payload
p=/home/rje/anaconda3/bin/python
weights=/mnt/data/jepamath/two-trip-score/weights-history
profile=signed-transfer
cd "$r/score"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
action=$1
shift
# Both 90M and 96M use the same, independently verified 82M and 83M eligibility.
"$p" scripts/two_trip_confirmation/bind.py history
case "$action" in
  stage)
    git push origin HEAD:refs/heads/experiment/signed-score
    "$p" -m cloudrun push-data "$r/confirm/reserved" data/signed-transfer-96m-v1
    "$p" -m cloudrun push-data "$weights" data/two-trip-90m-models-history-v1
    ;;
  quote) "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "$profile" ;;
  run)
    "$p" scripts/screened_confirmation/market_ordinary8192.py --profile "$profile" "$@" --launch
    "$p" -m cloudrun status hidden-one-signed-transfer > "$r/confirm/status.log"
    "$p" -m cloudrun pull hidden-one-signed-transfer "$r/confirm/results"
    "$p" scripts/signed_confirmation/run.py audit "$weights" "$r/confirm/reserved" /mnt/data/jepamath/site-choice-s0/payload "$r/confirm/results"
    ;;
  *) exit 2 ;;
esac
