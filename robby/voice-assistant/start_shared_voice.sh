#!/usr/bin/env bash
# Launch the classic CPU profile, or the GPU speech frontend for the resident Small RL service.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
python_bin="${ROBO_PYTHON:-python3}"
photon_python="${ROBO_PHOTON_PYTHON:-$HOME/.cache/robby-photon/venv/bin/python}"
export ROBO_TYGER_SOURCE="$root/.runtime/tyger-cpu"
export PYTHONPATH="$root/.runtime/piper-lib${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' ROBO_SHARED_GPU=1 ROBO_WEB_ONLY=0
export ROBO_SPEAKER_GPU_URL='' ROBO_SENTENCE_STREAM=1 ROBO_DIRECTOR_MODE=bolt ROBO_ASR_MODEL=parakeet_redux
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ROBO_DIRECTOR_BASE=http://127.0.0.1:18826 ROBO_DIRECTOR_MODEL=gemma-4-26b-a4b-q4
command_model="$HOME/.cache/robby-command-whisper/0d3d19a32d3338f10357c0889762bd8d64bbdeba"
if [[ -s "$command_model/model.bin" ]]; then
  export ROBO_COMMAND_WHISPER_DIR="${ROBO_COMMAND_WHISPER_DIR:-$command_model}"
fi
ecapa_cache="$HOME/.cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
if [[ -d "$ecapa_cache" ]]; then export ROBO_ECAPA_ROOT="${ROBO_ECAPA_ROOT:-$ecapa_cache}"; fi
unset LD_LIBRARY_PATH
mkdir -p .runtime logs
if [[ "${ROBO_TTS_MODEL:-}" == small_rl ]]; then
  export CUDA_VISIBLE_DEVICES="${ROBO_EARS_GPU:-1}" ROBO_TYGER_SOURCE="$root/vendor/tyger-s2s"
  export ROBO_SPEAKER_GPU_URL=http://127.0.0.1:8823
else
  if [[ ! -e "$ROBO_TYGER_SOURCE/.git" ]]; then
    git -C vendor/tyger-s2s worktree add --detach "$ROBO_TYGER_SOURCE" 97d011dcd4c8d2a117e54f00bf5b2d457cefa160
  fi
  if git -C "$ROBO_TYGER_SOURCE" apply --check "$root/tyger-cpu.patch" 2>/dev/null; then
    git -C "$ROBO_TYGER_SOURCE" apply "$root/tyger-cpu.patch"
  else
    git -C "$ROBO_TYGER_SOURCE" apply --reverse --check "$root/tyger-cpu.patch"
  fi
fi
if ! curl -fsS -o /dev/null --max-time 2 http://127.0.0.1:8822/models; then
  HF_HUB_OFFLINE=1 nohup "$photon_python" -m uvicorn photon_asr_worker:app --host 127.0.0.1 --port 8822 --no-access-log >>logs/photon-cpu.log 2>&1 </dev/null &
fi
if ! curl -fsS -o /dev/null --max-time 2 http://127.0.0.1:18826/v1/models; then
  "$python_bin" start_gemma26.py --cpu
fi
exec "$python_bin" manage.py start
