#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${WAKE_PYTHON:-$HOME/moss15v2/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -u mine.py > mining.log 2>&1
"$py" -u train.py --depth 4 --gpu "${WAKE_MAIN_GPU:-1}" --mined --steps 3000 > fit-mined.log 2>&1
"$py" -u evaluate_six.py trace --split val --keys d4-s6700 d4-s8200 --gpu "${WAKE_MAIN_GPU:-1}" > validation-mined.log 2>&1
for d in 2 4; do
 if [[ ! -s "${WAKE_V3_WORK:-$HOME/.cache/robby-wake-v3}/val-d$d-s5200.npy" ]]; then
   "$py" -u evaluate_six.py trace --split val --keys "d$d-s2600" "d$d-s5200" --gpu "${WAKE_COMPACT_GPU:-0}" > "validation-$d.log" 2>&1
 fi
done
"$py" -u average.py
"$py" -u evaluate_six.py trace --split val --keys d4-avg2 d4-avg3 --gpu "${WAKE_MAIN_GPU:-1}" > validation-avg.log
"$py" -u evaluate_six.py freeze --keys d2-s2600 d2-s5200 d4-s2600 d4-s5200 d4-s6700 d4-s8200 d4-avg2 d4-avg3 > freeze.log
key=$("$py" -c 'import json;print(json.load(open("config.json"))["checkpoint"])')
"$py" -u confirmation.py > confirmation.log
for split in test regression fresh; do
 "$py" -u evaluate_six.py trace --split "$split" --keys "$key" v2 --gpu "${WAKE_MAIN_GPU:-1}" > "$split.log"
 "$py" -u evaluate_six.py report --split "$split" >> "$split.log"
done
"$py" -u package_six.py > export.log 2>&1
"$py" -u phase_check.py
"$py" -u write_results.py
"$py" -c 'from package_six import build_bundle; build_bundle()'
"$py" -u bundle_manifests.py
