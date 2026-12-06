# Running Robby while other jobs own both GPUs

The regular deployment offers local Gemma and Humaneness voices. On a training workstation the shared profile runs streaming Nemotron and TYGER on CPU, Parakeet Redux for the final transcript, and Piper for German or English speech. Piper synthesizes one completed sentence at a time. It does not reproduce Humaneness voice acting or clone a reference voice. The browser continues to run the Buddy wakeword detectors. Local Gemma remains the default chat model and runs from system RAM with this profile. Inkling 2 Mini and Qwen are selectable. A cold local Gemma request can take significantly longer while it reads Robby's system prompt. Selecting an OpenRouter model sends conversation text to that provider. The owner key stays in the existing server credential store.

## Start

Use the voice assistant environment and the standard installation of TYGER, ECAPA, the wakeword assets and the Photon Redux worker. The CPU patch applies to a separate worktree of TYGER at the revision pinned in `paths.py`. The GPU checkout stays available for the normal deployment.

1. Install the optional Piper runtime into this deployment. The regular voice environment already supplies NumPy, SciPy and ONNX Runtime.

   ```sh
   uv pip install --python "$ROBO_PYTHON" --no-deps --target .runtime/piper-lib 'piper-tts==1.3.0'
   ```

2. Fetch the pinned German and English voices into the local voice cache.

   ```sh
   root="${ROBO_PIPER_DIR:-$HOME/.cache/robby-piper}"
   mkdir -p "$root"
   repo='https://huggingface.co/rhasspy/piper-voices/resolve/7d1912925c997866f80a3948d2122926c87a6058'
   for stem in de/de_DE/thorsten/medium/de_DE-thorsten-medium en/en_US/lessac/medium/en_US-lessac-medium; do
     for ext in onnx onnx.json; do
       curl --fail --location --retry 3 "$repo/$stem.$ext" -o "$root/${stem##*/}.$ext"
     done
     curl --fail --location "$repo/${stem%/*}/MODEL_CARD" -o "$root/${stem##*/}.MODEL_CARD"
   done
   ```

3. Set `ROBO_GEMMA26_DIR` to the directory containing the existing Gemma GGUF, set `ROBO_PYTHON` to the voice environment's Python and run `./start_shared_voice.sh`. The launcher reuses the current tunnel and any running Photon worker. It replaces a web-only Robby process. To change the profile of an already running **voice** process, use its own `"$ROBO_PYTHON" manage.py stop` first. After startup, `/api/state` should report `ready: true` and `/api/tts/models` should list Piper. A web-only process deliberately reports that speaking is paused. While in the shared profile, CUDA-only auxiliary services require their own available hardware.

If the host has faster-whisper installed, it can also check an ambiguous **Go Buddy** on the last 2.4 seconds, in English. A recognized command is required before the request is sent. Install `Systran/faster-whisper-tiny.en` at revision `0d3d19a32d3338f10357c0889762bd8d64bbdeba` in `$HOME/.cache/robby-command-whisper/<revision>` or point `ROBO_COMMAND_WHISPER_DIR` to the local model. Set `ROBO_ASR_DEPS` if faster-whisper lives in a separate dependency directory.

## Verify

Open `/desk-robot/`, enable the microphone, and say **Hey Buddy**, your question, then **Go Buddy**. For example, ask “Wie viele Beine hat eine Katze?” and listen for the spoken answer. **Stop Buddy** discards an open recording. The route uses the model ID `thinkingmachines/inkling-2-mini` with OpenRouter's latency-based provider sorting. The provider can change between calls. Model selection lives in the Language model menu.

With the existing acoustic fixtures, run `BUDDY_TEST_MODEL=inkling ROBBY_DEMO_URL=https://YOUR-HOST/desk-robot/ python browser_buddy_check.py` in the Playwright environment. It tests a rejected take, a submitted take, model selection and browser playback. Point `BUDDY_REQUEST_WAV` at a German recording to exercise that language. Run `python -m unittest test_llm_backends test_buddy_wake` for the routing and command-confirmation regressions.

The November 30 public Chromium check began with local Gemma selected. It clicked **Start talking**, switched to Inkling, discarded one take with **Stop Buddy**, and submitted “Wie viele Beine hat eine Katze?” with **Go Buddy** using prerecorded microphone input. The reply included the correct answer and the browser scheduled its audio. OpenRouter routed that turn to Prime Intellect. From reply generation start the first sentence took 1,162 ms and first server PCM took 1,404 ms. Those timings exclude capture, wakeword confirmation, network delivery of audio and speaker hardware. The cold local Gemma comparison took about 55 seconds to its first sentence while loading Robby's prompt into the CPU model's context.
