# How well does Robby hear six commands?

The released checkpoint is **d4-avg2**. One 15.58 MiB ONNX model produces all six scores every 160 ms on the device. Its four Whisper-tiny encoder blocks share the same audio features.

## Detection on held-out voices

Each source take is replayed clean, with a background mixture, and with competing speech plus environmental sound. A hit means the first event for that class occurred from 240 ms before to 1,000 ms after the estimated end of the phrase. The rightmost column measures this delay on successful detections. All target phrases in this panel are synthesized. The three views reuse each take.

| Phrase | Clean | Mixed | Crowded | Median trigger after phrase end |
|---|---:|---:|---:|---:|
| Hey Robby | 91.9% (102/111) | 86.5% (96/111) | 51.4% (57/111) | 417 ms |
| Los bitte | 90.0% (99/110) | 81.8% (90/110) | 33.6% (37/110) | 225 ms |
| Stop Robby | 90.8% (99/109) | 90.8% (99/109) | 70.6% (77/109) | 345 ms |
| Stop bitte | 94.3% (99/105) | 87.6% (92/105) | 63.8% (67/105) | 537 ms |
| Stop please | 96.4% (108/112) | 92.0% (103/112) | 50.0% (56/112) | 231 ms |
| Go please | 100.0% (112/112) | 98.2% (110/112) | 84.8% (95/112) | 285 ms |

## Accidental triggers

Each detector heard the same 3.24 hours of continuous held-out German and English speech and environmental recordings. Each full background clip was streamed in recorded order. The listener reset between clips. The count is per detector. The other columns count trials with at least one unexpected trigger. The genuine one-word recordings contain “go”, “stop”, “yes” or “no”.

| Phrase | Its own sound-alikes | Other valid commands | Human one-word clips, replayed in three conditions | Continuous background alarms |
|---|---:|---:|---:|---:|
| Hey Robby | 2.2% (9/402) | 0.0% (0/1644) | 0.0% (0/2187) | 0 |
| Los bitte | 1.8% (7/399) | 0.1% (1/1647) | 0.0% (0/2187) | 0 |
| Stop Robby | 7.7% (31/402) | 0.0% (0/1650) | 0.0% (0/2187) | 0 |
| Stop bitte | 3.8% (15/399) | 0.0% (0/1662) | 0.0% (0/2187) | 1 |
| Stop please | 5.7% (23/402) | 0.0% (0/1641) | 0.0% (0/2187) | 0 |
| Go please | 5.5% (22/402) | 0.0% (0/1641) | 0.1% (2/2187) | 0 |

## Paired comparison with the previous release

Both releases use their published thresholds on exactly the same waveforms in each column. The six-command test includes new pronunciations. The second panel replays the prior 21 voice settings and older confusables. Rates pool the three acoustic conditions. A missed send requires a retry; an accidental send can submit a request, so both measures matter.

| Panel | Phrase | v2 recall | v3 recall | v2 sound-alike triggers | v3 sound-alike triggers |
|---|---|---:|---:|---:|---:|
| New | Hey Robby | 75.1% (250/333) | 76.6% (255/333) | 4.0% (16/402) | 2.2% (9/402) |
| New | Los bitte | 68.8% (227/330) | 68.5% (226/330) | 10.0% (40/399) | 1.8% (7/399) |
| Previous confirmation | Hey Robby | 80.0% (624/780) | 75.8% (591/780) | 4.9% (38/780) | 2.2% (17/780) |
| Previous confirmation | Los bitte | 85.9% (670/780) | 79.9% (623/780) | 4.7% (37/780) | 2.3% (18/780) |

## Fresh pronunciation check

After the first browser trial we added a comparison of averaged checkpoints and short rolling mean scores. Two additional English Piper voices (Amy and Alba) and 16 new German Silero voice seeds were reserved for this final check. Neither the checkpoint nor the thresholds were chosen using these clips. German Silero settings share a synthesizer. Genuine voice recordings remain important.

| Phrase | Clean | Mixed | Crowded | Sound-alike triggers |
|---|---:|---:|---:|---:|
| Hey Robby | 87.0% (60/69) | 92.8% (64/69) | 63.8% (44/69) | 2.8% (6/216) |
| Los bitte | 96.4% (54/56) | 92.9% (52/56) | 48.2% (27/56) | 1.5% (3/204) |
| Stop Robby | 100.0% (71/71) | 98.6% (70/71) | 78.9% (56/71) | 8.1% (17/210) |
| Stop bitte | 98.4% (61/62) | 90.3% (56/62) | 59.7% (37/62) | 8.2% (17/207) |
| Stop please | 94.4% (68/72) | 90.3% (65/72) | 73.6% (53/72) | 3.2% (7/216) |
| Go please | 100.0% (72/72) | 97.2% (70/72) | 79.2% (57/72) | 5.1% (11/216) |

## First pass and refinement

The initial six-checkpoint experiment used consecutive score crossings. Two of six phrases in the fixed continuous smoke clip were missed. The refinement considers temporally averaged evidence, two averaged-weight candidate models and a higher validation sound-alike allowance for stop actions. The original held-out panel was already examined at that point. The fresh panel above was evaluated after the new thresholds and checkpoint were frozen.

| Phrase | Initial recall on original test | Released recall on same test |
|---|---:|---:|
| Hey Robby | 74.5% (248/333) | 76.6% (255/333) |
| Los bitte | 67.9% (224/330) | 68.5% (226/330) |
| Stop Robby | 78.9% (258/327) | 84.1% (275/327) |
| Stop bitte | 68.3% (215/315) | 81.9% (258/315) |
| Stop please | 69.3% (233/336) | 79.5% (267/336) |
| Go please | 91.7% (308/336) | 94.3% (317/336) |

## Selection and runtime checks

We admitted 69,080 unique training takes. The eight candidates include two averaged checkpoints, two encoder depths and a further four-block fine-tune that oversampled 1,950 difficult training takes. The final checkpoint and thresholds were selected by validation utility. The browser uses one encoder pass per hop. [Data counts](inventory.json) · [Validation selection](validation.json) · [Training recipe](README.md)

On a fixed six-command waveform, Chromium/WASM and Python ONNX Runtime agreed on 6 emitted events. The largest absolute ONNX versus PyTorch score difference over 60 additional non-silent checks was 3.8743e-06. The browser replay timing applies to the test host. [Replay data and timing](runtime.json)

The intended positive phrases still need independent recordings from humans using phone microphones. Synthetic recall, and even a short run with zero background alarms, leave uncertainty about day-long use with nearby conversation, television or music. [Full test counts and ASR-confirmed subset](results-test.json) · [Prior confirmation panel](results-regression.json)

## Hosted web checks

In Chromium with an injected microphone, each of the three stop phrases discarded a recording before any audio upload. Both send phrases produced reply audio through Inkling. “Stop Robby” interrupted a playing reply. A trial at the first audio packet missed the stop; a separate repeat succeeded and the playback queue stayed empty 900 ms later. The older German arithmetic fixture received the answer four. [Hosted test record](hosted-browser.json)

We also shifted the fixed smoke recording across eight possible 20 ms microphone-block offsets within the 160 ms inference hop. Timely correct events by phrase were Hey Robby 8/8, Los bitte 8/8, Stop Robby 8/8, Stop bitte 8/8, Stop please 8/8, Go please 8/8. [Offset replay](phase-check.json)
