# Remembering a speaker on this device

Robby can compare the current microphone voice with profiles that people have chosen to save on this device. In Adopt Me mode a spoken self-introduction and a usable voice sample create the reference automatically. The device displays a receipt. Manual enrollment allows the speaker to listen and confirm. On a later turn the app can pass a tentative speaker name to the conversation. A person may correct it. An unknown voice or two equally plausible names leave the speaker unnamed.

## What runs locally

The same JavaScript worker runs in a browser and the Android app on one WebAssembly CPU thread. Silero VAD detects speech in 32 ms blocks of 16 kHz mono microphone audio. At least **2.4 s of detected speech** must be present in a window of up to six seconds. Silence, severely clipped recordings and strongly different voices in the two halves yield no embedding. Use about five seconds of ordinary speech with one person close to the microphone. Keep the assistant's playback out of the reference.

WeSpeaker's ResNet34-LM produces a 256-dimensional voice embedding. This download contains the ONNX Community unsigned 8-bit conversion of the 6.63M-parameter model trained on VoxCeleb2. The acoustic frontend implements the upstream 25 ms Hamming windows, 10 ms hop, 80 Kaldi Mel bins and utterance mean normalization. The worker embeds the two halves of the detected speech, checks their cosine similarity, then averages and normalizes them. An estimate with a half-to-half cosine below 0.28 is rejected. [Original model and benchmark](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) · [Quantized checkpoint](https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/tree/6a61a1833ff2583aabeba044f5c8221f00b67ceb) · [WeSpeaker acoustic frontend](https://github.com/wenet-e2e/wespeaker/blob/master/wespeaker/bin/infer_onnx.py) · [Silero VAD](https://github.com/snakers4/silero-vad)

After scoring each profile by cosine similarity, the app compares the top two **different names**. A score of at least 0.63 with a margin of at least 0.12 qualifies as known. When multiple people are enrolled and the margin is at least 0.22, a score of at least 0.58 also qualifies. With just one profile the 0.63 threshold applies. Scores below 0.40 yield unknown. Other results yield uncertain. These are engineering thresholds. They do not measure identity probabilities.

## APK and web setup

Run `python3 mobile/prepare-speaker-models.py` from the voice-assistant directory to provision the web deployment. The APK build runs this step automatically. The installer verifies SHA-256 digests and pins both upstream revisions. WeSpeaker takes 6,685,134 bytes and Silero takes 1,289,603 bytes. The browser reuses the site's ONNX Runtime Web 1.20.1. The APK bundles the models, worker, runtime and license notices and can run the identification step offline.

`static/local-speaker.js` exports `LocalSpeaker`, `speakerModel` and `matchSpeaker`. The caller supplies mono Float32 PCM at 16 kHz and handles permissions, capture, enrollment, storage and deletion. The embedding worker itself opens no microphone and persists no audio. `embed()` accepts one request at a time; stop or disable calls `close()` to release the worker. Compare only profiles created with this model version. Reference photos, video and provider-side audio are separate settings managed by the conversation client.

## Measured on 6 December 2026

Five seconds from each LibriSpeech test-clean excerpt were fed to the real worker. Readers A and B were each enrolled on one excerpt and tested on a different excerpt. C was held out. The Android emulator was API 35 x86-64, two virtual cores, WebView 124. Chrome 131 ran on the Linux host. The APK test used a build with DevTools enabled, airplane mode and a reserved invalid backend hostname. The recordings were passed through DevTools. This exercises the deployed feature extraction, workers and models; phone microphones, Android ARM processors and iOS hardware still need field tests.

| CPU runtime | First call including initialization | Warm median | Warm range |
| --- | ---: | ---: | ---: |
| Android APK with all assets offline | 1,922 ms | 815 ms | 752–855 ms |
| Android WebView, assets from local test server | 2,394 ms | 814 ms | 789–945 ms |
| Desktop Chrome, assets from local test server | 976 ms | 557 ms | 500–573 ms |

Warm statistics cover five successful calls per runtime. The times begin once the clip is available and include the worker round trip and both models. A five-second window requires five seconds of microphone capture. Processing runs in the background.

| Case | Outcome | Cosine to nearest enrolled voice |
| --- | --- | ---: |
| A, new words | A | 0.760 |
| B before enrollment | Unknown | 0.026 |
| B after enrollment, new words | B | 0.593 |
| C, never enrolled | Unknown | 0.194 |
| A with simultaneous quieter B | A | 0.961 |
| A switches to B halfway through | Voice change, no label | — |
| Silence | No speech, no label | — |
| Two profiles with identical embeddings under different names | Uncertain | 1.000, margin 0 |

The interference test mixed the five-second excerpts as `0.85 × A + 0.12 × B`. A separate synthetic German voice test returned uncertain for one known voice with altered delivery. Three audiobook readers and these controlled mixtures are too few to estimate real-world accuracy. An uninterrupted TV voice may pass VAD. Closely matched voices or two people talking throughout the window can defeat the split-half check. This feature supports conversational personalization. Keep identity confirmation available.

## Reproducing the checks

1. Install Python, FFmpeg and `websocket-client`. Provision the models with the command above. Download the five checksum-verified public excerpts with `python3 mobile/tests/fetch-speaker-fixtures.py /tmp/robby-readers`. Only the five files are retained. The source recordings are read English from LibriVox. [LibriSpeech test-clean, CC BY 4.0](https://www.openslr.org/12/)
2. Start a dedicated Chrome test profile on the loopback interface with remote debugging enabled and the mobile page open. For example, run `google-chrome --user-data-dir=/tmp/robby-test-chrome --remote-debugging-port=9240 http://127.0.0.1:8793/static/mobile/index.html`. Run `python3 mobile/tests/speaker_cpu.py --port 9240 --fixtures /tmp/robby-readers`. The driver reloads the test tab and prints each decision and its timings.
3. For Android WebView Shell, reverse the local test port with `adb reverse tcp:8793 tcp:8793`, open the same URL on the emulator, and get the application's WebView debug socket from `adb shell cat /proc/net/unix`. Forward a host test port to it using `adb forward tcp:9237 localabstract:webview_devtools_remote_<pid>`. Run the same driver with `--port 9237`.
4. To check offline APK packaging, use a temporary debuggable build with `ROBBY_ORIGIN=https://speaker-cpu-test.invalid`, enable airplane mode and forward the Robby process's WebView debug socket. Pass `--origin https://speaker-cpu-test.invalid`. The signed release keeps remote debugging disabled. Restore the network and reinstall the release when the test ends.
5. The frontend parity check uses Node, NumPy, PyTorch and torchaudio. Run `python3 mobile/tests/speaker_fbank.py`. With torchaudio 2.6.0 on deterministic audio, the maximum absolute difference across 498 × 80 features was 0.000128 (mean 0.0000031).

The raw timed decisions in `tests/speaker-results.json` contain no recordings, profile vectors or credentials.
