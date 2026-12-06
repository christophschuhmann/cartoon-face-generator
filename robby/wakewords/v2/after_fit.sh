#!/usr/bin/env bash
# Calibrate both model sizes on validation and freeze the choice before opening either test panel.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${WAKE_PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work="${WAKE_V2_WORK:-$HOME/.cache/robby-wake-v2}"
for depth in 2 4; do
  [[ -s "$work/depth${depth}-step1700.pt" ]] || { echo "Training checkpoints are incomplete"; exit 1; }
done
for depth in 2 4; do
  gpu=$((depth/2-1))
  if [[ ! -s "$work/depth${depth}-step4400.pt" ]]; then
    "$py" -u v2/fit.py "$depth" --gpu "$gpu" --resume-step 1700 --steps 2700 >"v2/extend${depth}.log" 2>&1 &
    pid=$!
    if [[ $depth -eq 2 ]]; then compact_fit=$pid; else large_fit=$pid; fi
  fi
done
if [[ -n ${compact_fit:-} ]]; then wait "$compact_fit"; fi
if [[ -n ${large_fit:-} ]]; then wait "$large_fit"; fi
"$py" -u v2/evaluate.py val depth2-step1700 depth2-step4400 --gpu 0 >v2/validation2.log 2>&1 &
compact_pid=$!
"$py" -u v2/evaluate.py val depth4-step1700 depth4-step4400 --gpu 1 >v2/validation4.log 2>&1 &
large_pid=$!
wait "$compact_pid"
wait "$large_pid"
while ! rg -q '^done$' v2/old-val.log; do
  if rg -q '^Traceback' v2/old-val.log; then exit 1; fi
  sleep 5
done
"$py" -u v2/score.py freeze depth2-step1700 depth2-step4400 depth4-step1700 depth4-step4400 >v2/freeze.log 2>&1
key="$("$py" -c 'import json;print(json.load(open("v2/config.json"))["checkpoint"])')"
alternative="$("$py" -c 'import json;print(json.load(open("v2/alternate/config.json"))["checkpoint"])')"
"$py" -u v2/evaluate.py legacy "$key" "$alternative" --gpu 0 >v2/legacy.log 2>&1 &
legacy_pid=$!
"$py" -u v2/evaluate.py new "$key" "$alternative" --gpu 1 >v2/new.log 2>&1 &
new_pid=$!
"$py" -u v2/export.py >v2/export.log 2>&1
wait "$legacy_pid"
wait "$new_pid"
while ! rg -q "^done$" v2/old-new.log; do
  if rg -q "^Traceback" v2/old-new.log; then exit 1; fi
  sleep 5
done
"$py" -u v2/score.py compare val legacy new
"$py" -u v2/runtime_check.py
