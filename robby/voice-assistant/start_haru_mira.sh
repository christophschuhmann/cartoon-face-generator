#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="${ROBBY_MIRA_GPU:-1}" ACTING_DEVICE=cuda:0
export HF_HOME="${ROBBY_MIRA_HF_HOME:-/mnt/nvme/hf_cache}" HF_HUB_OFFLINE=1
export HUMANENESS_RL_CACHE="$HF_HOME/hub" HVS_RL_PRECISION=bf16_merged
export ACTING_COMPILE_GLOBAL=0 HVS_SEMANTIC_CUDA_GRAPH=0 HVS_CODEC_GRAPH=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "${ROBO_PYTHON:-$HOME/moss15v2/.venv/bin/python}" -u haru_mira_worker.py
