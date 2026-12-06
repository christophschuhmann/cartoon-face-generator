#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${WAKE_PYTHON:-$HOME/moss15v2/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -u synthesize.py > synthesis.log 2>&1
"$py" -u english_background.py > background.log 2>&1
"$py" -u short_commands.py > real-words.log 2>&1
bash fit_and_test.sh
