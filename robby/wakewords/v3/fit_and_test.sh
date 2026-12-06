#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${WAKE_PYTHON:-$HOME/moss15v2/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -u train.py --admit > admission.log 2>&1
fit(){
 local d=$1 gpu=$2
 "$py" -u train.py --depth "$d" --gpu "$gpu" > "fit-$d.log" 2>&1
 "$py" -u evaluate_six.py trace --split val --keys "d$d-s2600" "d$d-s5200" --gpu "$gpu" > "validation-$d.log" 2>&1
}
small_gpu=${WAKE_COMPACT_GPU:-0}
main_gpu=${WAKE_MAIN_GPU:-1}
if [[ ${WAKE_SEQUENTIAL:-0} == 1 ]]; then
 fit 2 "$small_gpu"
 fit 4 "$main_gpu"
else
 fit 2 "$small_gpu" &
 small=$!
 fit 4 "$main_gpu" &
 large=$!
 wait "$small"
 wait "$large"
fi
bash finish.sh
