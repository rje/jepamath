#!/bin/bash
set -euo pipefail
r=/mnt/data/jepamath/history-confirm
p=/home/rje/anaconda3/bin/python
cd "$r/code"
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
for i in 0 1; do
  while ! test -s "$r/../payload-history/s$i/results/complete.json" || ! test -s "$r/../payload-history/s$i/results/head-true-100000.pt" || ! test -s "$r/../payload-history/s$i/results/head-swapped-100000.pt"; do sleep 7; done
done
for stage in payload open opaque; do
  if test "$stage" = opaque; then
    "$p" - "$r/open-results/complete.json" <<'PY'
import json,sys
if json.load(open(sys.argv[1]))['intact_both_pass'] is not True:
    print('83M open qualification failed. Stop before the opaque evaluation.',flush=True);sys.exit(42)
PY
  fi
  bash "$r/operate.sh" "$stage" stage > "$r/stage-$stage.log" 2>&1
  selection=$("$p" scripts/history_confirmation/market_decision.py "$stage")
  read -r -a pieces <<< "$selection"
  echo "$stage fresh quote, ${pieces[0]}, machines ${pieces[*]:2}"
  bash "$r/operate.sh" "$stage" run --mode "${pieces[0]}" --machines "${pieces[@]:2}" --max-estimate "${pieces[1]}"
  echo "$stage raw audit complete"
done
