#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lab="${ROBBY_HARU_LAB:-$(realpath ../haru-dialogues)}"
export PYTHONPATH="$lab:$lab/pydeps:$lab/upstream/haru:$lab/upstream/haru_llama"
export ROBBY_HARU_LAB="$lab" HARU_LLAMA_HOME="$lab/runtime" HARU_PAIR=1
export HARU_FIRST_GPU_LAYERS="${HARU_FIRST_GPU_LAYERS:-5}" HARU_GPU_LAYERS="${HARU_GPU_LAYERS:-7}"
if [[ -f "$lab/runtime/libharu_planner.so" ]]; then
    export HARU_LLAMA_LIB="${HARU_LLAMA_LIB:-$lab/runtime/libharu_planner.so}"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "${ROBO_PYTHON:-$HOME/moss15v2/.venv/bin/python}" -u haru_live.py
