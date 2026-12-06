# Results for the retrained German wakewords

The new release uses depth4-step4400 with 7,744,997 trainable parameters (15.58 MiB in the exported ONNX). It handles both commands in one pass.

We generated 17,680 extra training takes, plus 500 validation and 1,240 test takes. After fingerprint checks, 37,039 unique training files qualified, including 17,673 additions. Each architecture saw 398,400 augmented presentations through the final stress training stage, sampled with replacement. An additional 1,300 takes were reserved for the confirmation test.

## Validation selection

| Checkpoint | Hey Robby recall | Los bitte recall |
|---|---:|---:|
| depth2-step4400 | 68.7% | 82.5% |
| depth2-step6350 | 70.8% | 79.2% |
| depth2-step8300 | 71.8% | 84.2% |
| depth4-step4400 | 85.3% | 86.1% |
| depth4-step6350 | 82.5% | 81.3% |
| depth4-step8300 | 86.7% | 79.3% |

## Final confirmation on 21 untouched voice settings

| Command | Measure | Previous full | Retrained |
|---|---|---:|---:|
| hey_robby | All target trials | 59.2% (462/780) | 80.1% (625/780) |
| hey_robby | ASR-confirmed subset | 75.5% (111/147) | 87.8% (129/147) |
| hey_robby | Confusable phrases firing | 10.1% (79/780) | 4.9% (38/780) |
| hey_robby | Other negative trials firing | 0.1% (2/2,340) | 0.0% (1/2,340) |
| hey_robby | clean recall | 73.8% (192/260) | 93.5% (243/260) |
| hey_robby | crowded recall | 43.1% (112/260) | 58.5% (152/260) |
| hey_robby | mixed recall | 60.8% (158/260) | 88.5% (230/260) |
| hey_robby | Median time from phrase end to first correct trigger | 468.0 ms | 380.6 ms |
| los_bitte | All target trials | 68.1% (531/780) | 85.9% (670/780) |
| los_bitte | ASR-confirmed subset | 76.5% (296/387) | 91.7% (355/387) |
| los_bitte | Confusable phrases firing | 17.6% (137/780) | 4.7% (37/780) |
| los_bitte | Other negative trials firing | 0.9% (20/2,340) | 0.0% (0/2,340) |
| los_bitte | clean recall | 82.3% (214/260) | 93.5% (243/260) |
| los_bitte | crowded recall | 49.6% (129/260) | 71.5% (186/260) |
| los_bitte | mixed recall | 72.3% (188/260) | 92.7% (241/260) |
| los_bitte | Median time from phrase end to first correct trigger | 447.4 ms | 327.1 ms |

## First stress panel, revisited after diagnosing masking

| Command | Measure | Previous full | Retrained |
|---|---|---:|---:|
| hey_robby | All target trials | 57.5% (642/1,116) | 77.2% (862/1,116) |
| hey_robby | ASR-confirmed subset | 75.6% (136/180) | 83.9% (151/180) |
| hey_robby | Confusable phrases firing | 9.7% (72/744) | 2.8% (21/744) |
| hey_robby | Other negative trials firing | 0.2% (4/1,860) | 0.1% (2/1,860) |
| hey_robby | clean recall | 68.8% (256/372) | 91.7% (341/372) |
| hey_robby | crowded recall | 39.8% (148/372) | 53.8% (200/372) |
| hey_robby | mixed recall | 64.0% (238/372) | 86.3% (321/372) |
| hey_robby | Background alarms in 0.977 hours | 0 | 0 |
| hey_robby | Median time from phrase end to first correct trigger | 492.8 ms | 413.7 ms |
| los_bitte | All target trials | 78.0% (580/744) | 88.0% (655/744) |
| los_bitte | ASR-confirmed subset | 81.6% (301/369) | 92.1% (340/369) |
| los_bitte | Confusable phrases firing | 18.8% (140/744) | 2.8% (21/744) |
| los_bitte | Other negative trials firing | 0.4% (9/2,232) | 0.0% (0/2,232) |
| los_bitte | clean recall | 96.0% (238/248) | 98.8% (245/248) |
| los_bitte | crowded recall | 48.0% (119/248) | 69.4% (172/248) |
| los_bitte | mixed recall | 89.9% (223/248) | 96.0% (238/248) |
| los_bitte | Background alarms in 0.977 hours | 0 | 0 |
| los_bitte | Median time from phrase end to first correct trigger | 461.9 ms | 345.2 ms |

## Previously published regression panels

| Command | Measure | Previous full | Retrained |
|---|---|---:|---:|
| hey_robby | All target trials | 53.8% (1,387/2,580) | 60.2% (1,553/2,580) |
| hey_robby | ASR-confirmed subset | 90.1% (200/222) | 92.3% (205/222) |
| hey_robby | Confusable phrases firing | 3.3% (95/2,902) | 1.7% (49/2,902) |
| hey_robby | Other negative trials firing | 0.0% (0/5,506) | 0.0% (0/5,506) |
| hey_robby | clean recall | 55.8% (720/1,290) | 65.4% (844/1,290) |
| hey_robby | mixed recall | 51.7% (667/1,290) | 55.0% (709/1,290) |
| hey_robby | Background alarms in 3.446 hours | 0 | 0 |
| hey_robby | Median time from phrase end to first correct trigger | 456.6 ms | 378.3 ms |
| los_bitte | All target trials | 68.8% (1,205/1,752) | 75.9% (1,329/1,752) |
| los_bitte | ASR-confirmed subset | 90.5% (313/346) | 95.1% (329/346) |
| los_bitte | Confusable phrases firing | 5.2% (119/2,304) | 3.0% (68/2,304) |
| los_bitte | Other negative trials firing | 0.1% (4/6,932) | 0.0% (0/6,932) |
| los_bitte | clean recall | 72.9% (639/876) | 78.2% (685/876) |
| los_bitte | mixed recall | 64.6% (566/876) | 73.5% (644/876) |
| los_bitte | Background alarms in 3.446 hours | 4 | 0 |
| los_bitte | Median time from phrase end to first correct trigger | 468.3 ms | 332.2 ms |

## On-device cost

| Desktop, 160 ms audio hops | Median compute | 95th percentile |
|---|---:|---:|
| Previous full, single-thread Chromium/WASM | 11.9 ms | 38.0 ms |
| Retrained, single-thread Chromium/WASM | 61.1 ms | 62.6 ms |
| Retrained, native ONNX CPU, two threads | 11.3 ms | 11.4 ms |

The browser replay and Python runner emitted the same events at the same sample positions. Device times come from the desktop training workstation. Mobile latency and live microphone recall still require a device trial.

Positive speech is synthesized. The real negative recordings contain spoken German and environmental sounds. Clip-level percentages count multiple acoustic views of the same take; see the JSON results for per-engine counts and voice-cluster uncertainty estimates.

## Accuracy and inference cost of both sizes

| Profile | Confirmation recall, Hey Robby | Confirmation recall, Los bitte | Browser median | ONNX payload |
|---|---:|---:|---:|---:|
| Previous full | 59.2% (462/780) | 68.1% (531/780) | 11.9 ms | Multiple files |
| depth4-step4400 | 80.1% (625/780) | 85.9% (670/780) | 61.1 ms | 15.58 MiB |
| depth2-step8300 | 72.4% (565/780) | 83.2% (649/780) | 34.9 ms | 8.79 MiB |

## Selected confusables in the published regression panel

| Utterance | Previous triggers / trials | Retrained triggers / trials |
|---|---:|---:|
| hey body | 0 / 84 | 0 / 84 |
| hey modi | 0 / 94 | 0 / 94 |
| hey dodi | 0 / 92 | 1 / 92 |
| hey buddy | 2 / 72 | 0 / 72 |
| los danke | 0 / 100 | 0 / 100 |
| bitte los | 1 / 84 | 0 / 84 |
| bloß bitte | 61 / 72 | 21 / 72 |

The confirmation panel is the independent endpoint. The original published panels and first masking panel are regression tests. All reported score thresholds were frozen on validation before the confirmation scores were examined.
