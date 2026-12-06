# German wakewords, second training round

The two commands are **Hey Robby** (wake) and **Los bitte** (send). This directory holds a waveform classifier and the controlled comparison with the previous full release. Each 160 ms it scores the last two seconds of normalized 16 kHz mono PCM. Both commands share one model pass. The detector starts with zero history, so a command can be the first sound in a session.

## Running the model

Install NumPy, SciPy, SoundFile and ONNX Runtime. Place the ONNX file and its matching configuration next to the detector and run `python detect_v2.py example.wav`. For microphone applications, keep one `Listener` per stream, call `feed(pcm)` as audio arrives and call `reset()` after discontinuities. The returned timestamps are relative to the beginning of that stream. Clients should map the two event names to their own wake/send actions.

In a browser, provide ONNX Runtime Web, host the model and configuration in a common directory and import `GermanWakewords` from `wakewords.js`. Call `await GermanWakewords.load(ort, './models/')`, then serially await `detector.step(pcm)` with successive 2,560-sample Float32Arrays. Call `reset()` when switching input devices. The output contains `seconds`, `scores` and `events`. Simultaneous calls on a single instance are unsupported.

## What was trained

We initialized the convolutional frontend and either two or four encoder blocks from the multilingual Whisper tiny checkpoint. We fine-tuned all retained layers and trained a new classifier for ordinary speech, each target and each family of confusable phrases. Six ordered summaries preserve where a word occurs in the two-second window. This uses the encoder alone, with no transcription decoder and no ASR dependency at inference. The exported graph consumes PCM directly. Large weights are stored as FP16 and converted to FP32 during initialization for compatibility with the browser runtime. The two command scores come from a five-way training objective; each has its own confirmation count and trigger threshold.

The extra training recordings use 100 seeded German Silero voice variants, three German Piper voices and seven eSpeak NG voice settings. A random synthesizer identity is not a recorded human speaker. Punctuation, pronunciation, carrier phrases, speed and close phonetic negatives vary. Examples include *Hej Robbi*, *Hey Body*, *Hey Modi*, *Hey Dodi*, *Bitte los*, *Los danke* and *Bloß bitte*. We fingerprint all new validation and test FLACs and exclude exact recording matches and duplicates from the training pool. Previously admitted Humaneness takes are retained. The second round adds newly synthesized Piper, Silero and eSpeak material.

We generate augmentations during training. These include tempo/pitch resampling, independently warping the mel frequency axis, early reflections and diffuse room tails, real environmental noise, German competing speech, speech directly adjacent to a command, microphone band limiting, gain variation, clipping/companding, brief dropouts and time/frequency masking. The same seeds and training order are used for both model sizes. A random prefix of a positive example can be explicitly labeled as incomplete. Augmented presentations and source recordings are counted separately.

## Evaluation protocol

1. Hold out the original split plus ten new Silero validation identities. Select among two sizes and two training checkpoints using **validation only**. Thresholds must satisfy the previous full detector's observed validation background-alarm count, with additional bounds on confusable and other negative trials. Score both the pooled and the per-synthesis-family recall.
2. Freeze the graph choice, thresholds and confirmation counts. Replay the old test collection on both releases. Its previously published operating results make it a regression benchmark.
3. Separately test sixteen additional Silero identities and the previously unused German Dii Piper checkpoint. Each take is evaluated clean, at 5–15 dB SNR against a single recorded distractor, and with both competing speech and environmental noise. The prior full model receives exactly the same samples. Report all attempts; a separate subset checks whether independent Parakeet Redux recognized the two target words.
4. Count repeated false triggers on continuous real recordings with a two-second per-command refractory period. Reset the listener between separate recordings. New German distractor utterances exclude all previously used IDs and sentences. Some come from the upstream FLEURS training split, so speaker overlap with its original training partition is possible.
5. A target counts as detected if the **first** trigger lands between 240 ms before the annotated phrase end and one second after. A confusable trial fails if it triggers the corresponding target anywhere. The three views of an utterance share a voice and text. The supplementary intervals resample complete voice clusters. Desktop Chromium/WASM and Python/ONNX replay the same 16 kHz reference fixture; timing includes the frontend and both decisions.

## Reproduction on the training workstation

The parent directory is the first-round training workspace. Its pretrained assets and corpus manifests are prerequisites. See [the original training notes](../TRAINING.md). The default scratch directory is `~/.cache/robby-wake-v2`; set `WAKE_V2_WORK` before synthesis to put new takes and checkpoints elsewhere. Manifests carry absolute paths to the generated files. Regenerate them when moving the corpus.

From `robby/wakewords`, first install the research dependencies recorded in [environment.json](environment.json), plus `aiohttp`, `piper-tts==1.3.0`, system eSpeak NG and a Chromium browser. The historical corpus recipe includes Humaneness and Parakeet services. For inference only, use the smaller [runtime requirements](../requirements-runtime.txt).

The [release](https://github.com/christophschuhmann/cartoon-face-generator/releases/tag/robby-wakewords-de-v2) includes all twelve Torch state dictionaries, the row manifests, ASR audits, and per-hop score traces. Extract the checkpoint archive into `WAKE_V2_WORK` to resume at a recorded stage. The manifest archive contains its own index and path conventions. Background recordings and reference voices are obtained from the credited source collections.

Run these in an experiment checkout. Training and evaluation write results into the working directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python prepare_assets.py whisper
python prepare_assets.py browser
python v2/generate.py
python v2/background_holdout.py
python v2/fit.py 2 --gpu 0
python v2/fit.py 4 --gpu 1
python v2/old_reference.py val > v2/old-val.log
python v2/old_reference.py new > v2/old-new.log
# Optional independent ASR audit, using the existing Parakeet Redux environment
~/.cache/robby-photon/venv/bin/python v2/audit.py
WAKE_PYTHON="$(command -v python)" bash v2/after_fit.sh
```

The two fit calls can run concurrently on separate GPUs. The previous full release is needed only for the paired benchmark. All deployed inference is local. Source audio, third-party reference voices and the training corpus are not in the model download.

## Source revisions

- [OpenAI Whisper tiny, multilingual pretrained layers](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af)
- [German Piper voices used for training](https://huggingface.co/rhasspy/piper-voices/tree/a6a610ca99eea18a5730d7db5b46ad129b80d5ac)
- [Dii held-out Piper checkpoint](https://huggingface.co/Phoonnx/pipertts_de-DE_dii/tree/5d740e4e28dce1309080709edf00b7cd84fe522c)
- [Silero German v3](https://models.silero.ai/models/tts/de/v3_de.pt), SHA256 `2e22f38619e1d1da96d963bda5fab6d53843e8837438cb5a45dc376882b0354b`
- [FLEURS, German speech recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
- [ESC-50, environmental sounds](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6)
- [Parakeet Redux, independent audit](https://huggingface.co/moondream/parakeet-redux/tree/2bf128600aac4b16946f7ed8372e56117fe5e23b)

## Overlapping-speech follow-up

The first pair of larger detectors reduced confusable triggers. On its first new panel, the four-block model detected 101 of 372 masked *Hey Robby* trials, compared with 148 for the previous full release. That observation motivated a second training stage. The first panel is therefore a development/regression panel for the final model. Its original measurements are preserved in `first-pass/`.

For the follow-up we continued training each size for 3,900 steps. On 58% of sampled presentations, we mixed recorded German speech at −4 to +12 dB relative to the active foreground; 80% of these mixtures also included an independent environmental source at +1 to +16 dB. Signals were combined before the simulated microphone processing. Candidate sizes, thresholds and confirmation counts were picked on a validation split containing clean, mixed and doubly masked versions. The validation objective assigned 40% of its weight directly to doubly masked recall. Confusable false-trigger rate was capped at 4% or the previous model’s validation count, whichever was stricter. Other negatives and continuous background alarms had their own limits.

A separate confirmation panel contains 1,300 takes from 20 further Silero settings and one new [German Jarvis Piper checkpoint](https://huggingface.co/ufozone/piper-de_DE-jarvis-medium/tree/73dc3f53340f644e9db765e237bc061930779553). No threshold or training choice uses the scores of this panel. Synthetic voices provide controlled comparisons. A real person calling across an actual room is a separate application test.

To reproduce the follow-up from the initial-stage checkpoints:

```bash
python v2/confirm_data.py
python v2/fit.py 2 --gpu 0 --steps 3900 --resume-step 4400 --crowd
python v2/fit.py 4 --gpu 1 --steps 3900 --resume-step 4400 --crowd
python v2/old_reference.py crowdval > v2/old-crowdval.log
python v2/old_reference.py confirm > v2/old-confirm.log
~/.cache/robby-photon/venv/bin/python v2/audit.py --confirmation
WAKE_PYTHON="$(command -v python)" bash v2/after_crowd.sh
```

The benchmark computes dense floating-point score traces on GPU with the released model weights. Every hop within 0.001 of either fixed threshold and 200 random controls per panel are rerun through the exported CPU ONNX graph. These CPU scores are retained for the final event counts. See `score-parity.json` for the measured numerical differences and `runtime.json` for exact browser/native event parity on the replay fixture.
