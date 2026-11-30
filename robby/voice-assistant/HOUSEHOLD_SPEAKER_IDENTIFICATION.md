# Recognizing returning speakers while a television is playing

Reviewed and tested on 30 November 2026. The question is whether Robby can decide who is addressing him, including when the correct answer is “someone unknown”. Two people can be speaking at once. A familiar voice can also come from a television.

## What Robby already has

The sentence path in [sentence_session.py](sentence_session.py) uses [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) to compare an utterance with acoustic prototypes for each person. It uses cosine similarity, a default threshold of 0.32 and additional rules for continuity, explicit introductions and corrections. A session can hold 32 people and up to eight normalized 192-dimensional vectors per person. The ordinary above-threshold nearest match in OpenVoiceMemory does not require a runner-up margin in every case. A spoken name or a preferred speaker can override an acoustic ranking. The reference helper selects the most energetic contiguous span up to 3.04 seconds. A louder television can dominate that span.

**Remembering someone on the same browser.** Introduce yourself. In **People Robby knows · voice profiles**, enable **Remember these voice profiles on this browser, with everyone’s permission** once the intended named people are listed. This separately exports approved profiles and restores them on connection. New people remain session-only until approved. “Forget all face + voice profiles” clears the saved profiles. This uses localStorage scoped to the website origin, with up to eight exported named profiles. A new temporary tunnel hostname, another browser or another device has a separate store. The text wiki remembers facts independently. A shared server-side voice database would be a separate feature. See [browser controls](static/social-profiles.js) and [import/export](social_profiles.py).

The [diarization service](diarization_service.py) can run Nemotron-3-Diarization with an eight-slot per-session cache. The [extended speaker session](speaker_session.py) consumes its activity scores. The sentence path and the Go Buddy path have their own admission rules. Explicit Go Buddy bypasses the isolation admission gate and counts as an intentional send. Presence of a diarization service in the project does not mean every conversation mode uses it. Acoustic filter references remain in session RAM.

## What other assistants and research systems do

* Apple's published Siri design uses a voice trigger, an enrollment match, and a separate module that checks whether the whole utterance was addressed to the device. It can use both the wake phrase and the following speech as evidence. [Apple Machine Learning Research](https://machinelearning.apple.com/research/voice-trigger)
* Amazon describes combining a wake-phrase-dependent speaker model with a text-independent one. Amazon researchers also studied adapting embeddings to the small set of speakers sharing a device. This is evidence for scoring household competitors explicitly. The internal scoring in today's retail devices is not public. [Amazon Science on Alexa](https://www.amazon.science/blog/alexas-new-speech-recognition-abilities-showcased-at-interspeech) · [Household study](https://cdn.amazon.science/c3/d3/bf8a5bd04316b67cd3256855fd66/improving-speaker-identification-for-shared-devices-by-adapting-embeddings-to-speaker-subsets.pdf)
* Google documents per-user Voice Match profiles for up to six people in a home. When a request has no match the device handles it as a guest request. [Google Voice Match](https://support.google.com/assistant/answer/9071681?hl=en)
* NVIDIA reports **14.53% diarization error rate** for Nemotron-3-Diarization on the full, single-channel NOTSOFAR-1 evaluation at 320 ms input-buffer latency, compared with 32.95% for the preceding four-speaker streaming Sortformer in that table. The metric measures speaker-time assignment within a recording. A stream slot still needs to be linked to an enrolled person. The latency excludes compute and network time. [NVIDIA checkpoint and evaluation](https://huggingface.co/nvidia/Nemotron-3-Diarization)
* In distant meetings, the CHiME-8 baseline combines continuous speech separation, recognition and diarization. A single-channel participant used overlap detection to select a separation path and speaker embeddings to improve diarization. Target-speaker VAD is another approach that conditions frame-wise activity estimates on a speaker profile. These studies motivate an overlap-specific path for Robby. Their reported metrics cannot establish Robby's false name or false barge-in rate. [NOTSOFAR-1 baseline](https://www.chimechallenge.org/challenges/chime8/task2/baseline) · [Single-channel system](https://www.chimechallenge.org/workshops/chime2024/papers/Abstract_UWB_NOTSOFAR.pdf) · [TS-VAD paper](https://arxiv.org/abs/2005.07272)

## Reproducible local pilot

Both tests used real frozen model weights on CPU and synthetic German speech. No resident voice assistant, physical microphone, private recording or profile was required. The three enrolled voices are Christoph, Selma and Robert. Each reference was a separate introduction. A held-out sentence from each voice was compared with all three references. A fourth synthetic voice represents TV speech. For the lookup test, mix levels were set by waveform RMS over the chosen crop. “TV” here denotes an interfering voice, without room acoustics, device playback coloration or music.

| Input to ECAPA | Correct enrolled name at threshold 0.32 |
| --- | ---: |
| Clean target | 3 / 3 |
| Target 6 dB louder than TV | 3 / 3 |
| Equal target and TV | 3 / 3 |
| TV 6 dB louder than target | 1 / 3 |

At the hardest level the correct name still ranked first in all three cases, but two scores fell below threshold. On two unknown TV clips the bare lookup rejected one and called the other Christoph (cosine 0.352, lead 0.028). A separate Robby playback clip was called Selma (0.390, lead 0.210). A runner-up margin of 0.08 catches the first false name but misses the playback error. This baseline intentionally measures the lookup itself. The full assistant also has echo, address and turn gates. Older tests of VoxLock and Scicom left intelligible TV in the output, and identity scoring on extracted audio could produce a false match. [Existing isolation measurements](ISOLATION_AUTO_ENROLLMENT.md)

We then added a second, different utterance per person (“christoph-apples”, “selma-claims-christoph” and “robert-stop”) with the same acoustic voice as confirmed by fixture provenance. Test and enrollment sentences were kept distinct. The name spoken inside a fixture was never used to determine its identity. In this ablation we held the 0.32 gate fixed to isolate the effect of the scoring rule.

| Scoring per person | Correct at equal levels | Correct with TV 6 dB louder | Unknown clips correctly rejected |
| --- | ---: | ---: | ---: |
| One introduction | 3 / 3 | 1 / 3 | 1 / 3 |
| Better of two reference cosines | 3 / 3 | 2 / 3 | 0 / 3 |
| Arithmetic mean of both cosines | 2 / 3 | 2 / 3 | 2 / 3 |

All three rules got 3/3 in the clean condition. Keeping more references can help recover a familiar voice while also increasing impostor acceptance if the largest cosine always wins. The three negative clips come from only two acoustic identities. Larger, identity-disjoint calibration and test sets are essential before choosing a default.

A second experiment used the actual streaming Nemotron model followed by ECAPA. The TV started one second before each target and continued after it. We tested a 1.5-second TV gap at target onset and a fully overlapped version. Outside of the gap the TV was 6 dB louder than the target. We accepted segments with per-slot activity at least 0.70, every rival at most 0.25, contiguous spans at least 280 ms, and at least one second accumulated per slot. ECAPA used up to three seconds, a 0.32 absolute threshold and a 0.08 runner-up margin. With the TV gap, one of three scenes yielded the correct named slot. Under continuous overlap, zero of three did. The strict gates often emitted only an unidentified TV-dominated slot. The experiments have different timelines and gates, so these counts do not rank the two models. The result rules out treating diarization alone as a sufficient fix for this fixture.

Run from the voice-assistant directory in its normal Python environment. Point ECAPA at the installed SpeechBrain snapshot. For the second test, use the isolated Transformers installation used by Robby's diarizer. Both scripts print JSON with individual trial scores. [Results from this run](household_speaker_results.json) include all trials and uncertain matches. Set ROBO_DIARIZATION_MODEL to the checkpoint directory when using another machine.

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export ROBO_ECAPA_ROOT=/path/to/spkrec-ecapa-voxceleb/snapshot
python benchmark_household_identity.py /path/to/speaker-live-fixtures
ROBO_DIARIZATION_DEVICE=cpu PYTHONPATH=/path/to/diarization-deps \
  python benchmark_household_tracks.py /path/to/speaker-live-fixtures
```

## Proposed design for a shared household

1. Create a household-scoped person UUID following an intentional introduction. Keep confirmed reference vectors from several utterances, optionally on different days or microphones. Store encoder revision, recording condition and confidence alongside each vector. Retain the first confirmed anchor. Persistent storage should be opt-in, scoped to the household, and support forgetting individual people. A display name can be shared by two people.
2. In parallel with ASR, track anonymous speaker slots, overlap and Robby's own playback reference. Bind a slot to a named person only once there have been enough consistent voiced frames. Compare the nearest **distinct people**, use both an absolute threshold and a margin, and allow “unknown”. Calibrate thresholds on held-out households and microphones. A fraction of a second can sustain a conversation with a previously identified speaker. Initial recognition or changing the speaker deserves stronger evidence.
3. For simultaneous speech, compare a target-conditioned activity detector using the known reference against the raw-channel baseline. A conditional extractor can supply ASR audio on the difficult intervals. Confirm name evidence against original audio during clearer regions. A recent visual speaking face could corroborate timing when available. Never add an uncertain mixture to a persistent profile.
4. Track “who is audible” separately from “who addressed Robby”. A played recording of Christoph can sound exactly like Christoph. Use the wake phrase, current conversation, echo reference and optionally synchronized lip motion. If two known people share a name, the nearest two matches tie, or an overlap persists, continue the topic without a name or ask once. A target name match alone should never interrupt playback.
5. Evaluate on entirely held-out speakers and rooms, including unfamiliar callers, the same person's voice played on TV, competing known residents, new microphones, reverb, music, and a speaker continuing after a pause. Report known-person identification, false named matches on unknown speech, abstentions, false replies or interruptions per TV-only hour and delay from first speech to a stable correct name. Compare at a fixed false-accept rate and report per-condition sample sizes. Measure cross-session profile contamination after intentionally ambiguous introductions.

The live speaker configuration was not changed by these research runs.
