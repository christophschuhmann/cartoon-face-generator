#!/usr/bin/env bash
# Execute only once the additional training, baselines and final confirmation samples are ready.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${WAKE_PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work="${WAKE_V2_WORK:-$HOME/.cache/robby-wake-v2}"
while pgrep -f "^.*/python -u v2/evaluate.py crowdval " >/dev/null; do sleep 3; done
if [[ ! -s "$work/crowdval-depth2-step8300.npy" || ! -s "$work/crowdval-depth4-step8300.npy" ]]; then
"$py" -u v2/evaluate.py crowdval depth2-step4400 depth2-step6350 depth2-step8300 --gpu 0 >v2/crowdval2.log 2>&1 &
compact_pid=$!
"$py" -u v2/evaluate.py crowdval depth4-step4400 depth4-step6350 depth4-step8300 --gpu 1 >v2/crowdval4.log 2>&1 &
large_pid=$!
wait "$compact_pid"
wait "$large_pid"
fi
"$py" -u v2/score.py freeze-crowd depth2-step4400 depth2-step6350 depth2-step8300 depth4-step4400 depth4-step6350 depth4-step8300 >v2/crowd-freeze.log 2>&1
mapfile -t keys < <("$py" -c 'import json;print(json.load(open("v2/config.json"))["checkpoint"]);print(json.load(open("v2/alternate/config.json"))["checkpoint"])')
"$py" -u v2/evaluate.py legacy "${keys[@]}" --gpu 0 >v2/final-legacy.log 2>&1 &
legacy_pid=$!
(
 "$py" -u v2/evaluate.py new "${keys[@]}" --gpu 1 >v2/final-new.log 2>&1
 "$py" -u v2/evaluate.py confirm "${keys[@]}" --gpu 1 >v2/final-confirm.log 2>&1
) &
extra_pid=$!
"$py" -u v2/export.py >v2/final-export.log 2>&1
wait "$legacy_pid"
wait "$extra_pid"
"$py" -u v2/check_scores.py >v2/final-parity.log 2>&1
while [[ ! -s "$work/v1-confirm.jsonl" ]] || ! rg -q "^done$" v2/old-confirm.log; do
  if rg -q "^Traceback" v2/old-confirm.log; then exit 1; fi
  sleep 4
done
"$py" -u v2/score.py compare crowdval legacy new confirm
"$py" -u v2/runtime_check.py
"$py" -u v2/package.py
