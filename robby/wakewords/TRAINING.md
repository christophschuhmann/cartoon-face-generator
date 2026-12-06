# Training the two German wake phrases

The models classify “Hey Robby” and “los bitte” separately. A device can use the former to open a microphone turn and the latter to send it. A binary classifier detects acoustic phrases. The calling application owns the conversation state.

## Data

The training pool contains 3,779 original “Hey Robby” takes, 3,524 “los bitte” takes, 3,094 near misses for the first command, 3,021 for the second and 1,757 other utterances. Each audio take belongs to one split. Noise, gain, speed and reverberation create additional training windows. Some candidate models use subsets of this pool. The selected components are recorded in `models/frozen.json`.

- German Piper voices in training are Thorsten, Kerstin and Karlsson. The validation voice is Pavoque. The test voices are Ramona and Eva-K. The 236-speaker MLS checkpoint produced incorrect words for many short prompts in an initial audit, so all of its output was excluded. An additional VCTK experiment separates the speaker IDs by split. Its independent transcript check admitted primarily English-accented “Hey Robby” and confusable words.
- Humaneness Small 1.1 Alpha RL generated 2,712 takes with ten fixed reference profiles, six for training and two each for validation and test. An independent Parakeet Redux transcript check accepted 1,562 takes. Training also includes Piper carrier sentences and a supplementary German Silero v3 set. Bernd Ungerer and 24 seeded synthetic Silero voice profiles appear in training, Friedrich in validation and Hokuspokus in test.
- The Humaneness, VCTK and Silero branches require a matching normalized ASR transcript for admission. This favors intelligible, ASR-friendly examples and can reject valid pronunciations. Native Piper and its carrier sentences use their synthesis text as the label. The separate native ASR audit estimates disagreement with that label. Recognition of two isolated words is itself fallible.
- Examples of confusables include “Hey Body”, “Hey Modi”, “Hey Dodi”, “Hey Bobby”, “Robby hey”, “los danke”, “los jetzt”, “bitte los” and “bloß bitte”. The other wake phrase also appears as a negative. The carrier split uses held-out sentence wordings and disjoint voice IDs.
- The background pool contains 1,000 clips from all 50 ESC-50 sound categories and 990 German FLEURS recordings. ESC folds 1–3 are for training, 4 for validation, 5 for test. FLEURS uses its official train, dev and test splits. Training uses 2–26 dB speech-to-interference mixtures, room echoes, gain and pace variation. Mixed evaluation scenes use 5–15 dB. The clean and mixed versions of one recording are paired observations.

## Models and selection

The frontend uses the LiveKit mel-spectrogram and Google speech-embedding ONNX files. One classifier input contains sixteen successive 96-dimensional embeddings. The upstream convolution-and-attention classifier was trained from scratch at widths 16 and 32. The two commands have independent sigmoid outputs. Each trained head can run in ONNX Runtime on a CPU.

An early experiment extracted whole-recording features. The mel model takes a recording-wide maximum to set its 80 dB floor. For the final validation and test we replicated the browser's two-second trailing buffer at 160 ms hops. The first buffer emits 16 embeddings, and each later buffer contributes two new ones. The offline implementation obtains the dB floor for each causal window and caches overlapping embeddings, which prevents a later sound or a louder item in a batch from affecting an earlier prediction.

We compared direct bag-of-windows training, training with balanced TTS sources, explicitly incomplete positive phrases as negatives and a separate small causal log-mel network. We also compared normalized PCM with the 16-bit scale used by openWakeWord. The standalone listener applies each released head's selected scale automatically. Every candidate in the final selection uses the same held-out validation scenes. The code checks individual heads, pairs sharing one frontend and two to four consecutive above-threshold hops. A small complexity penalty favors single heads. The selection objective favors timely detections subject to at most 1% of the similar-phrase and other negative trials triggering, and at most one background false alarm per hour on validation. The separate test measures the achieved rates.

A positive test requires a first trigger between 240 ms before and 1 s after the estimated end of the phrase. An earlier trigger counts as a miss, even if the score stays high. The reference end comes from a relative energy threshold around the synthesized utterance. A negative trial fails if the detector fires at any time. For background alarms the listener starts fresh per recording, listens through the entire file and enforces a two-second cooldown. Reported latencies are relative to the estimated phrase end. A short set of recorded voices from the actual deployment environment would be needed to measure household performance.

## Running the experiment on this host

Python 3.12.13, Torch 2.6.0+cu124, ONNX Runtime GPU 1.22.0, ONNX 1.22.0, NumPy 1.26.4, SciPy 1.17.1 and SoundFile 0.14.0 were used. The existing Humaneness service on port 8792 supplied audio. The independent Parakeet Redux worker on port 8822 supplied quality-control transcripts. These services are only needed for data generation. Fitting heads and extracting features used RTX 3090 GPU 1. The released listener runs offline on CPU.

Start in this directory. The original training workstation contained the FLACs and caches. A fresh checkout contains models, source and published results. Obtain the upstream audio assets or regenerate takes before running a new fit. The following commands show how to rebuild the data. Use a fresh directory for a new experiment to keep the released artifacts available.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install piper-tts==1.3.0
PY="$(command -v python)"
mkdir -p corpus reports assets
git clone https://github.com/livekit/livekit-wakeword assets/livekit
git -C assets/livekit checkout 69324baa933e45a4606501c3d0e4832567032398
"$PY" prepare.py
"$PY" generate_clean.py
"$PY" generate_context.py
"$PY" generate_accents.py
"$PY" generate_hv.py
"$PY" generate_hv.py --extra
"$PY" generate_silero.py
"$PY" backgrounds.py
for src in hv hvextra accent silero; do "$PY" qc_hv.py --source "$src"; done
for src in native hv accent context silero background; do "$PY" features.py "$src"; done
"$PY" features.py hvextra --split train
for src in native hv accent context silero background; do
  WAKE_PCM_SCALE=32768 WAKE_FEATURES_DIR=features-pcm "$PY" features.py "$src"
done
"$PY" train.py --sources native,hv,accent,context,silero,hvextra --epochs 14 --balanced --out models-balanced
WAKE_PCM_SCALE=32768 WAKE_FEATURES_DIR=features-pcm "$PY" train.py --sources native,hv,accent,context --epochs 14 --balanced --out models-pcm
"$PY" stream_train.py --extract native hv accent context hvextra silero
"$PY" stream_train.py --sources native,hv,accent,context,hvextra --epochs 10 --out models-stream-early
"$PY" stream_train.py --epochs 14 --out models-stream
"$PY" counts.py
```

On a fresh run, select only newly fitted candidates. On this host the final comparison also included the two preserved early checkpoints, `models-pilot` and `models-full`. Their original development metrics used an earlier frontend evaluation path. The frozen selection re-evaluates those weights through the final causal validation path. GPU synthesis and some sampling kernels may vary across environments.

```bash
"$PY" release.py freeze --normal models-balanced,models-stream-early,models-stream --pcm models-pcm
"$PY" release.py export
"$PY" release.py test
"$PY" check_runtime.py
"$PY" check_browser.py
```

To verify the published export from the saved training workspace, run the last four commands against the existing `models/frozen.json` without freezing again. The microphone and audio-file reader in the ZIP do not use the training environment. Browser replay uses the existing Robby static ONNX Runtime Web 1.20.1 distribution, headless Chrome and a temporary loopback HTTP server. The runtime test compares two different input block sizes. The model export checks dynamic-batch ONNX parity with Torch.

## Sources and revisions

- [LAION Bud-E reference models and training overview](https://huggingface.co/laion/bud-e_wakeword-models_livekit-wakeword/tree/86020dab86d481b1cba9f4d0fd73a911ab87fc3a) and [LiveKit source and bundled acoustic frontend](https://github.com/livekit/livekit-wakeword/tree/69324baa933e45a4606501c3d0e4832567032398).
- [Piper voice checkpoints and individual voice model cards](https://huggingface.co/rhasspy/piper-voices/tree/a6a610ca99eea18a5730d7db5b46ad129b80d5ac), [Humaneness Small 1.1 Alpha RL](https://huggingface.co/laion/Humaneness-Voice-Small-1.1-Alpha-RL-r128-v1) and [Silero German v3](https://github.com/snakers4/silero-models). The German Silero file SHA-256 is `2e22f38619e1d1da96d963bda5fab6d53843e8837438cb5a45dc376882b0354b`.
- [Parakeet Redux checkpoint used for the audits](https://huggingface.co/moondream/parakeet-redux/tree/2bf128600aac4b16946f7ed8372e56117fe5e23b), [German FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/de_de) and [ESC-50 version and source/recording licenses](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6). Raw background recordings and reference voices stay in their respective source collections. Review their terms for reuse.

## Pronunciation experiment and compact acoustic cross-check

The host's German eSpeak NG phonemizer renders written “Hey Robby” as /haɪ rɔbiː/, while “Hej Robbi” yields /heːj rɔbiː/. This changes the training audio even when a human would say the same wake phrase. The final training pool adds 1,700 positives and 1,700 similarly pronounced near misses in training, plus 850 other negatives. German eSpeak spellings “Hej”, “He” and “Heh” appear in synthesis prompts to elicit these additional pronunciations. Both model families learn from independently rendered examples. Across the two experiments the training pool has **5,479** positive “Hey Robby” and **3,524** positive “los bitte” takes before augmentation. The additional pronunciation data affect the Hey classifier. The Los classifier retains its earlier weights.

The default profile combines the small LiveKit classifier score with a compact auxiliary acoustic network. The latter uses two frozen encoder blocks from multilingual Whisper Tiny, a fixed projection and a trained binary output for each phrase. It consumes two seconds of normalized 16 kHz PCM and emits two scores. There is no text decoder in the graph. The two words share that model. When the best mathematically possible combined score is already below threshold for both phrases, the listener skips the acoustic network entirely. Its combined score is then recorded as null. The `tiny` profile omits the auxiliary network.

The auxiliary classifier trains on partial words and utterances followed directly by another sentence. During the second calibration, errors on the specifically requested near misses, ordinary background recordings and verified positive examples all affect the operating point. Thresholds, number of consecutive decisions and classifier mixture are selected on validation audio. The settings and model hashes are in `models/config.json`. Scores are classifier outputs. They have no empirical probability calibration.

The exact pipeline was exercised with CPU ONNX Runtime independently on each hop. A browser replay used the bundled JavaScript adapter in desktop Chromium/WASM. Repeated renderings from one synthetic voice are correlated. Some native Piper training and test prompts sound quite different from their source text to a multilingual recognizer. Keeping every intended positive in the primary denominator makes this visible. The auxiliary ASR-confirmed subset is easier and has a selection bias.

The original test panel and three additional synthesis checkpoints informed development diagnostics. The eight seeded Silero voices in the final blind panel were reserved before choosing the pronunciation-aware thresholds. No speaker profile in this panel was used in fitting or threshold selection. All panels use synthetic positives. FLEURS and ESC-50 supply real negative audio. Clean and mixed trials for a particular take share its underlying voice sample.

For the additional experiment, the multilingual [Whisper Tiny checkpoint](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) supplies `model.safetensors` and `preprocessor_config.json` in `assets/whisper`. Source energy, spectral features and network outputs are computed from the actual audio. See `acoustic_data.py`, `acoustic_fit.py`, `calibrate.py`, `export_acoustic.py` and `refine_hey.py`. The held-out voice checkpoints and revisions are recorded in `extra_test.py` and `fresh_voices.py`. `fresh_background.py` excludes every recording ID already used by the first experiment.

With the corpora present, the additional fitting sequence is:

```bash
for split in train val; do
  for source in native hv accent silero context background; do "$PY" acoustic_data.py "$split" "$source"; done
done
"$PY" acoustic_data.py train hvextra
"$PY" acoustic_fit.py
"$PY" calibrate.py
"$PY" export_acoustic.py
"$PY" fresh_voices.py
"$PY" phonetics.py
"$PY" features.py phonetic
"$PY" acoustic_data.py val phonetic
"$PY" train.py --sources native,context,hv,accent,silero,phonetic,hvextra --epochs 11 --out models-phonetic --balanced
"$PY" refine_hey.py
"$PY" extra_test.py
"$PY" fresh_background.py
"$PY" blind_check.py
for panel in fresh original pronunciation blind; do
  WAKE_THREADS=1 "$PY" field_test.py "$panel" --workers 10 --suffix=-final
done
"$PY" check_runtime.py
"$PY" check_browser.py
"$PY" reference_replay.py
"$PY" check_browser.py --reference
```

The first calibration used the 1% near-miss criterion described above. The later user-facing profiles weight the named negative examples and accept a wider operating range on all other confusables. The final validation search requires at most 1.5% false triggers on its core confusable set, 4.5% on all confusables and 1% on other negative trials. It requires zero background alarms for Hey on the validation recording set and permits one for Los. The measured rates on independent audio can exceed those targets. For reproducible end-to-end testing, `field_test.py` feeds the actual released files one hop at a time and `package_models.py` replays an audio fixture from each extracted ZIP.

Use `espeak-ng -q --ipa -v de 'Hey Robby'` and `espeak-ng -q --ipa -v de 'Hej Robbi'` to inspect the two pronunciations. The final Hey head includes the specialist trained with explicit /heːj/ spellings. The strict profile in the full ZIP preserves the earlier head and threshold. The exported auxiliary graph dynamically quantizes supported matrix multiplications to INT8. Desktop CPU and WASM inference can differ slightly around the decision boundary. The actual command sequence and timing differences are logged for each browser fixture.
