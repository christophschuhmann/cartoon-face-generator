# Wakewords for Robby

## Six German and English controls

The bilingual v3 model recognizes **Hey Robby**, **Los bitte**, **Go please**, **Stop Robby**, **Stop bitte** and **Stop please** in one local inference pass. [Training, per-command scores and inference instructions](v3/README.md) · [Download the ONNX and streaming listeners](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-six-wakewords-v3/robby-six-wakewords.zip)

## Earlier two-command model

One local ONNX model detects both **Hey Robby** and **Los bitte**. The four-layer model is the accuracy-oriented release. A smaller two-layer export trades accuracy for lower compute. The [Robby web room](../voice-assistant/GEMINI_LIVE.md#german-wakewords-in-the-web-room) offers this model in the v2 selector option. It also offers the earlier English Buddy commands and an open microphone. These packages can be used independently.

- [Four-layer model and inference code](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-de-v2.zip) · [Two-layer alternative](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-de-v2-alternate.zip)
- [Measured accuracy, false triggers and browser speed](v2/RESULTS.md) · [Training recipe, augmentations and evaluation splits](v2/README.md) · [Original training logs](training-logs/)
- [Python streaming listener](v2/detect_v2.py) · [Browser streaming listener](v2/wakewords.js) · [All training checkpoints](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-v2-training-checkpoints.tar.gz) · [Source clip and test manifests](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-training-manifests-v2.tar.gz)

Try this from `robby/wakewords` in a checkout with Python 3.12:

```bash
python -m pip install -r requirements-runtime.txt
python v2/detect_v2.py examples/reference-voices.wav
python v2/detect_v2.py --models v2/alternate examples/reference-voices.wav
```

The Python listener accepts arbitrary PCM chunk sizes. In a browser, feed 2,560 normalized mono samples at 16 kHz per call. Both listeners return sample-relative event times and use the thresholds shipped alongside the selected graph. The confirmation benchmark used synthetic target phrases, real German speech and environmental distractors. Mobile microphone performance needs a separate field test.

## First-generation profiles

Two local ONNX classifiers detect **Hey Robby** and **los bitte** from microphone audio. The standalone ZIPs contain both commands, their shared frontend, operating thresholds, a Python CLI and a JavaScript adapter. The live Robby application still uses its existing wakeword settings.

- [Tiny download](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-de-tiny.zip) · 1.99 MiB compressed. The two command heads occupy 206.1 and 147.2 KiB. They share a 2.30 MiB mel and speech-embedding frontend.
- [Full download](https://github.com/christophschuhmann/cartoon-face-generator/releases/download/robby-wakewords-de-v2/robby-wakewords-de-full.zip) · 7.15 MiB compressed. Its default profile can also consult a shared 6.62 MiB multilingual acoustic model. The same package accepts `--profile tiny` and `--profile strict`.
- [Training procedure and source revisions](TRAINING.md), [training counts](reports/corpus.json), [model hashes, thresholds and hop counts](models/config.json) and [ZIP hashes](reports/bundles.json).

## Listen or use a microphone

After extracting a ZIP, run the following in its directory. The microphone command requires an input device with 16 kHz support.

```bash
python -m pip install -r requirements.txt
python detect.py recording.wav
python -m pip install sounddevice
python detect.py --mic
```

A browser can import the included `wakewords.js` module, load ONNX Runtime Web 1.20.1 locally and feed 2,560 normalized mono samples at 16 kHz to `step` every 160 ms. Both listeners return `hey_robby` or `los_bitte`. An assistant should open a turn on the first event and listen for the send command during that turn. Each detector has a two-second cooldown. The complete JS example is in each ZIP.

## What was measured

Each original synthetic take was evaluated twice, once clean and once mixed with held-out speech or environmental sounds at 5–15 dB SNR. Both versions use the same underlying utterance. A correct detection must start from 240 ms before to 1 s after the estimated end of the phrase. The negative column counts trials in which a similar-sounding phrase fired the detector at any point. All final numbers below use the released ONNX files, normalized PCM and the streaming application logic running on CPU.

| Panel | Mode | Hey Robby detected | Hey confusables triggered | Los bitte detected | Los confusables triggered |
|---|---|---:|---:|---:|---:|
| Original held-out speakers | tiny | 755/1204 (62.7%) | 64/1526 (4.2%) | 504/1176 (42.9%) | 42/1528 (2.7%) |
| Original held-out speakers | default | 792/1204 (65.8%) | 66/1526 (4.3%) | 710/1176 (60.4%) | 73/1528 (4.8%) |
| Three additional checkpoints | tiny | 191/384 (49.7%) | 19/384 (4.9%) | 283/384 (73.7%) | 13/384 (3.4%) |
| Three additional checkpoints | default | 183/384 (47.7%) | 18/384 (4.7%) | 326/384 (84.9%) | 14/384 (3.6%) |
| German Hey pronunciation stress test | tiny | 306/800 (38.2%) | 11/800 (1.4%) | — | 5/200 (2.5%) |
| German Hey pronunciation stress test | default | 279/800 (34.9%) | 9/800 (1.1%) | — | 10/200 (5.0%) |
| Eight reserved Silero voices | tiny | 120/192 (62.5%) | 3/192 (1.6%) | 141/192 (73.4%) | 12/192 (6.2%) |
| Eight reserved Silero voices | default | 133/192 (69.3%) | 2/192 (1.0%) | 169/192 (88.0%) | 22/192 (11.5%) |

The original panel includes two held-out German Piper voices, held-out Humaneness references, VCTK voices, Silero and longer carrier phrases. During development some original and extra-panel failure cases were inspected. The eight-voice blind panel uses new seeded Silero voice identities reserved before final calibration. The pronunciation stress panel specifically elicits /heːj/ and /heː/. Its negative Los examples only provide distractors. Its positive side tests Hey exclusively.

## Background listening and response time

Two background sets contain disjoint real recording IDs. The sum covers German FLEURS read speech and ESC-50 environmental audio. A fresh listener starts for each recording. The same recordings were replayed for each profile.

| Profile | Background duration | Hey false alarms | Los false alarms | Median CPU time per 160 ms | Desktop browser median / p95 |
|---|---:|---:|---:|---:|---:|
| Tiny | 3.446 h | 2 | 7 | 4.1 ms | 12.4 / 13.6 ms |
| Full | 3.446 h | 0 | 4 | 4.4 ms | 12.5 / 39.3 ms |

On the reserved voices, the median detection time after the estimated phrase end for a successful full-profile trigger was 488 ms for Hey and 448 ms for Los. The model requires several consecutive above-threshold decisions. Desktop Chrome used single-thread WASM on an AMD Ryzen Threadripper 3960X. The CLI and WASM replay were compared on the same recorded audio. A phone and a physical room microphone were not benchmarked.

## Requested negative examples

These are trials from the eight-voice blind panel. Each entry counts false triggers across clean and mixed renderings.

| Intended negative | Tiny | Full |
|---|---:|---:|
| Hey Body | 0/32 (0.0%) | 0/32 (0.0%) |
| Hey Modi | 2/32 (6.2%) | 0/32 (0.0%) |
| Hey Dodi | 0/32 (0.0%) | 0/32 (0.0%) |
| Hey Buddy | 0/16 (0.0%) | 0/16 (0.0%) |
| Hey Bobby | 1/16 (6.2%) | 2/16 (12.5%) |
| Los danke | 0/32 (0.0%) | 0/32 (0.0%) |
| Bitte los | 1/32 (3.1%) | 1/32 (3.1%) |
| Los jetzt | 0/32 (0.0%) | 3/32 (9.4%) |
| Bloß bitte | 8/16 (50.0%) | 14/16 (87.5%) |

## Listening checks and limitations

- [Mixed commands and close negatives](examples/commands-and-confusables.wav) and [annotations](examples/annotations.json). In this 38-second fixture the two withheld Piper speakers continue talking immediately after the command. See the [actual browser events](reports/browser.json).
- [Reference-voice replay](examples/reference-voices.wav) and [intended phrases](examples/reference-labels.json). The script selects ASR-checked held-out Humaneness and Silero takes with a fixed seed. See the [actual WASM events](reports/reference-browser.json).

Parakeet independently transcribed all native Piper takes. On the two original test voices, it returned the expected normalized phrase on only 13 of 440 positive Hey takes and 20 of 440 positive Los takes. Common disagreements included “I hope” for an intended Hey and “Hospital” for an intended Los. The main totals retain all labeled attempts. ASR agreement is an imperfect second opinion on short words. The public evaluation data do not contain a physical recording of someone addressing this robot.

In the full profile, “bloß bitte” remains particularly liable to trigger the send command. Restricting that command to an already open turn bounds the effect of background mistakes. The results describe synthetic voices and the supplied test conditions. Individual voices, microphone acoustics, sustained television and overlapping conversations may behave differently.

The detailed reports include per-engine results, clean/noisy splits, ASR-confirmed subsets, median and p90 trigger delay, counts for other negatives, and actual false alarms. [Original held-out speakers](reports/results-original-final.json) · [Three additional checkpoints](reports/results-fresh-final.json) · [German Hey pronunciation stress test](reports/results-pronunciation-final.json) · [Eight reserved Silero voices](reports/results-blind-final.json).

[SHA-256 hashes for all six release files](release-sha256.txt). After downloading the four deployment ZIPs and two research archives, run `sha256sum -c release-sha256.txt` in their directory.
