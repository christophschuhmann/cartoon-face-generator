# Robby web conversations

Open `/desk-robot/`. A fresh browser selects **Inkling 2 Mini**. Use the selector above the avatar for **Gemini 4 Live**. The browser remembers an explicit choice. Direct links with `?engine=inkling` or `?engine=gemini` select that engine for the visit. Switching during a call opens a fresh session and reconnects the microphone. The classic interface remains at `?engine=classic`.

For the external Qwen4 speech pipeline, select [Roboteur Voice Lab](#roboteur-voice-lab) in the same room.

### German wakewords in the web room

Choose **Hey Robby · Senden & Stoppen (DE/EN)**, open the conversation and allow microphone access. Say **Hey Robby** and wait for the red recording indicator. **Los bitte** or **Go please** sends your request. **Stop Robby**, **Stop bitte** or **Stop please** discards the local recording or interrupts an audible reply. While waiting for the wake phrase, microphone samples stay on the device. Inkling additionally checks the send phrase against the transcript and removes the controls before submitting the request. Gemini receives a bounded audio turn. The earlier two-command v2 model and English Buddy mode remain available in the selector. [Training, measurements and model download](../wakewords/v3/README.md)

One browser worker scores all six phrases at 160 ms intervals. It uses the confirmation counts and thresholds from the release. A bounded audio ring absorbs brief scheduling delays. If processing falls more than a second behind, the worker resets its history and resumes from recent audio. Inkling keeps recording when the send phrase cannot be confirmed. Unchecking the wakeword switch enables the selected engine’s open microphone.

From `robby/voice-assistant`, run the Chromium checks with a synthetic microphone. The first uses the bundled six-command fixture. For the other two, supply a clean German recording that asks “Wie viel ist zwei plus zwei?”. The checks exercise local buffering, cancellation, reactivation and the first returned audio packets.

```sh
python browser_six_wake_check.py https://YOUR-HOST/desk-robot/
python browser_german_wake_check.py https://YOUR-HOST/desk-robot/ --question question.wav --expect-answer 'vier|4'
python browser_german_wake_check.py https://YOUR-HOST/desk-robot/ --engine gemini --question question.wav --expect-answer 'vier|4'
```

## Inkling with the original Mira voice

The same-origin WebSocket at `/desk-robot/inkling/ws` uses Robby's existing speech and tools pipeline. TYGER follows the microphone and the final recognizer is Parakeet Redux. The server sends text and enabled memory through OpenRouter to `thinkingmachines/inkling-2-mini`. OpenRouter sorts eligible endpoints by latency with provider fallback enabled. Its server credential stays on the server. Gemini's alternative sends audio directly through the Google Live relay.

Inkling streams sentences into the original Humaneness Small 1.1 Alpha RL voice with the fixed Mira reference `emolia_c1699` and the established GENERAL and inline acting directions. Each batch explores four continuations from a common prefix. Every ten codec frames (800 ms of candidate audio), the search chooses a winner using word order, ASR accuracy, vocal style and reference-speaker similarity. It copies the winning state for the next step. The browser receives eligible PCM continuously. A generation failure keeps the text visible and offers an audio retry. Both web models use the mobile character's listening, naming and emotional guidance. A character can describe visible movements from the current page session.

The current two-3090 deployment places the synthesizer on GPU 0 and TYGER, the candidate scorer and ECAPA on GPU 1. Parakeet Redux runs on the existing CPU worker. Haru is offline. The older Haru sections below record previous experiments. For the live site use the selector described above.

The two user services are `robby-inkling-tts` (port 8792) and `robby-inkling-ecapa` (8823). Check them with `systemctl --user status robby-inkling-{tts,ecapa}`. Check the synthesizer's checkpoint using `curl -fsS localhost:8792/api/state` and the recognizer with `curl -fsS localhost:8822/models`. On this machine, once these workers are ready, launch the web process with `ROBO_TTS_MODEL=small_rl ROBO_PYTHON="$HOME/moss15v2/.venv/bin/python" ./start_shared_voice.sh`. The app uses the existing tunnel on port 8793. The web and TTS workers load their own CUDA settings.

The Playwright check uses a synthetic German microphone recording, the real model providers and actual PCM playback. Run `ROBO_PYTHON=/path/to/voice/python python browser_inkling_voice_check.py https://YOUR-HOST/desk-robot/` from the directory containing the script with Chrome, FFmpeg and Playwright installed. Pass `--speech recording.wav` to supply a German somersault request. Add `--buddy` to exercise browser-local wakeword submission. The test checks the first-load default, captured speech, visible 360° flip, the backend's measured branch count, model identity, audio playback and switching an active session to Gemini.

In an open-microphone browser test, “Mach bitte einen Salto” produced a visible 360° flip and eight audio chunks. Prime Intellect delivered Inkling's first token at 594 ms and the first sentence at 937 ms. Humaneness delivered its first PCM 517 ms later, or 1.46 s from submitting the recognized request. A separate input reached first PCM at 5.39 s, of which 4.41 s elapsed before the first sentence. These timings exclude the utterance, endpoint detection, network playback and audio-device lead.

A second open-microphone take reached first PCM in 1.85 s. In the wakeword test the browser sent zero microphone samples through standby and capture, submitted the spoken request after “Go Buddy”, rendered a 360° flip and received six audio chunks. Time from submission to first PCM was 2.04 s. Switching the active microphone to Gemini returned native Gemini audio in both modes.

**Hey Buddy** switches to the existing browser ONNX worker. Wait for the local
ready indicator, say “Hey Buddy”, wait for the recording indicator, speak, then
say “Go Buddy”. The browser sends the buffered request with explicit activity
start/end markers. “Stop Buddy” during recording discards the buffer locally.
Switching microphone modes starts a new model session and resets its dialogue
context. Ending the conversation releases the microphone. If a browser asks
for microphone permission, it must be granted on the HTTPS origin.

## Tools and ambient audio

Robby can turn, flip, sequence expressive poses, fetch source-linked news,
search the web, look up Wikipedia or get the weather. Gemini receives
the tool schemas, including `show_emotion` with all 40 authored poses.
Try “Guck mal böse”, “Schau traurig” or “Schau mal überrascht”. The
expression stays visible for about four seconds. The relay also recognizes
explicit pose requests in Gemini's input transcript if a requested
expression was missed. A
browser acknowledgement tells Google whether an avatar action was scheduled.
The 3D renderer honors the device's reduced-motion preference.

Open microphone sends all frames continuously in 80 ms packets, with native
Google turn detection. A lightweight server-side level/tonality measurement
can additionally draw attention to a conspicuous sound when Gemini did not
already respond. It waits for a pause or sustained sound, suppresses cues
around transcribed speech and playback, and rate-limits them to one every
30 seconds. This is a prompt about audio already received. The cue does not
classify the source. Room acoustics, echo cancellation and model judgment
affect the answer. Buddy standby sends zero microphone samples. Ambient cues
are disabled in Buddy mode.

## Deployment and a real-browser check

The existing aiohttp service (`server.py`, loopback port 8793) serves the
page and `/desk-robot/gemini/ws` through the same Cloudflare tunnel. Place
the authorized Gemini key in `~/.config/robby-credentials/gemini-live-gissa`
with file permissions 0600. It is read only by the backend. Audio is relayed in memory. The optional text memory stores completed
exchanges and a private wiki. The browser displays the latest 80 transcript entries. Up to three sessions may be open at once.
A session lasts up to 12 minutes and the user can then start a new one.

Run the following separately in the Robby directory with Playwright, Chrome,
FFmpeg and espeak-ng installed. The Buddy test uses the project's local
`../buddy-test/{hey,go,stop}.wav` fixtures. Tests send synthetic audio to the
real Gemini service and use its quota.

```sh
python browser_gemini_live_check.py https://YOUR-ROBBY-HOST/desk-robot/ open
python browser_gemini_live_check.py https://YOUR-ROBBY-HOST/desk-robot/ buddy
python browser_gemini_live_check.py https://YOUR-ROBBY-HOST/desk-robot/ ambient
```

The open test checks silence forwarding, a spoken spin request, observed body
rotation, native audio playback and real news sources. The Buddy test checks
standby, discard, explicit submission and a spoken somersault. The ambient
test injects a two-tone chime into a previously quiet microphone and checks
for a spoken turn. A response alone does not establish correct classification.

[Model and Live API documentation](https://aistudio.google.com/docs/models/gemini-4-live)

## Archived native Haru conversation

Choose **Haru 122B · direktes Audio (Duplex)** and press **Gespräch starten**.
The open microphone, including audio captured while Robby speaks, feeds one
resident Haru-122B-A10B-Preview GGUF. The browser receives audio and partial
subtitles as soon as the model produces them. The subtitles are Haru's own
token stream and may differ from its speech. This experimental mode uses
Robby's original German Mira sample and a short German character card.
It starts with fresh acoustic context and uses the microphone only. Wakewords,
typed messages, stored memories and tools belong to the separate verified
assistant option. No speech synthesizer or speech recognizer is invoked on the
native conversation path.

At 24 kHz, each 3,200-sample microphone block drives the upstream
`DuplexSession.step`. The output is 133 ms of audio plus a possible text
fragment. A vocabulary mask excludes the checkpoint's chat and reasoning
delimiters while preserving the acoustic PAD and EOP tokens. The native
sampler retains its repetition penalty. `speak_first` is false and EOP bias
is zero. Haru hears real, echo-corrected microphone audio throughout.
Silero detects speech before the first reply. In idle periods the input is
still committed with silence on Robby's own channel. Two incoming speech
frames after a pause during playback can cancel the old playback ID. The
model continues to hear the interruption. A reply expires after 0.8 s of
joint quiet once speaking or 4 s without an answer. One speaking window can
run at most 12 s after the most recent detected human speech. Longer
uninterrupted monologues can therefore be cut off. These safeguards are part
of Robby's integration. The raw checkpoint can behave differently.

The verified assistant previously used its separate text planner on every
human turn, forced the proposed words onto the text channel and independently
checked the resulting waveform. Its 650-ms microphone endpoint, text
generation and complete acoustic check are all on that path's latency
budget. Forcing a text token does not force the audio latent sampled in that
frame. The model's two output heads use the same preceding hidden state.
The verified mode can therefore invoke a second voice model. It is an
explicit option for experiments which need those semantics.

### Public browser diagnostic, December 5, 2026

Two sessions used the same three German synthetic microphone fixtures and a
fresh Haru context each time. The second session additionally masked unused
output-vocabulary rows. Both used the same IQ2_S/IQ4_XS checkpoint. The tests
captured PCM from the public WebSocket. A separate local Parakeet Redux pass
transcribed those saved waveforms after playback. It is not in the live path.

| Check | First session | Second session |
| --- | --- | --- |
| Greeting | Caption `Hallo.`, readback `Hallow` | `Mir geht es gut, danke. Und dir?` |
| Count from one to five | Introduced itself as Robby | Repeated the range without counting |
| Capital of France | Named Paris in a sentence | Said Paris |
| Inject a new question during a reply | Old playback cancelled after 631 ms | Cancelled after 576 ms. No old PCM arrived after cancellation. Subsequent readback was Paris |
| Silent microphone | No outgoing audio or caption for the initial 5 s or the final 12 s | Same |

Cancellation is measured from the beginning of the injected fixture to the
browser receiving the cancellation message. Warm processing took 39.9 ms per
133-ms model frame in the second worker start. Neither figure measures the
delay from the last word to sound at a physical speaker. No text reasoning
markers appeared in either run. These are small tests with synthetic speech,
not an accuracy benchmark. There is no matched higher-precision comparison
on this host, so the contribution of quantization is unknown.

A third browser session used a short personal exchange. The user said they
had passed their driving test. Haru replied “Das ist gut.” When asked what the
user had passed, it guessed “Farbenbestellung”. On the follow-up about a first
solo drive it advised starting with red, continuing the mistaken colour theme.
The saved audio and the caption both contained the error. A separate Parakeet
pass understood all three synthetic user inputs, including “Fahrprüfung”.
This isolates a contextual failure in the native setup. It cannot determine
whether Haru misperceived the original word, lost the fact, or associated it
incorrectly during generation. The third session also passed both silence
checks. A future controlled comparison could use the same clips with a
higher-precision checkpoint or add a background transcript as evidence only.
Neither intervention was used for these results.

Reproduce with one conversation at a time. Set `ROBO_PYTHON` to the Python
that can synthesize the German microphone fixtures via `cpu_voice`. The
Playwright runner requires Chrome and ffmpeg. Only the diagnostic checks of
saved audio require the Parakeet service on loopback port 8822.

```sh
url='http://127.0.0.1:8793/desk-robot/?engine=haru-native'
export ROBO_PYTHON="$HOME/moss15v2/.venv/bin/python"
uv run --isolated --with playwright python browser_haru_duplex_check.py "$url" --save /tmp/haru-duplex
uv run --isolated --with playwright python browser_haru_duplex_check.py "$url" --conversation --save /tmp/haru-conversation
```

The model authors document variable conversational stability. GIGAZINE
published its own demo conversation with quick reactions and natural
backchannels. An earlier user report on the **4B** checkpoint described a
coherent French text lane and degraded audible word endings even in
unquantized BF16. These observations refer to different models, languages and
recording conditions. [122B model card](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview)
· [Native implementation](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/session.py)
· [GIGAZINE demo](https://gigazine.net/news/20261204-haru-122b-a10b-preview/)
· [French 4B reproduction](https://github.com/higurashi-ai/Haru/issues/15)

## Local Haru with verified readout

The browser sends microphone audio to the local worker on port 8837 through
`/desk-robot/haru/ws`. In open-microphone mode Silero checks 32 ms blocks for
speech. An onset during playback immediately cancels queued audio. The worker
keeps 300 ms of pre-roll and ends a phrase after 650 ms of speech inactivity.
If speech resumes within a second of that tentative endpoint, it can join both
parts and replace the provisional transcript while the answer is still pending.
An executed tool or audible reply closes that merge window. A standalone stop
leaves Robby quiet until the next request.

Parakeet Redux transcribes the user's words locally. For microphone phrases
between 0.55 and 26 seconds, a small multilingual Whisper model checks the
transcript on the CPU. If the words disagree substantially, or a digit or
negation differs, Whisper Large v3 Turbo re-reads the audio. If the larger
recognizer is uncertain and still disagrees, Robby asks the speaker to repeat
the last part. A recognized standalone stop bypasses this extra check. These
are empirical heuristics. The three recognizers can still agree on a wrong
word, especially a proper name. An audible interruption independently stops
playback at speech onset, before any transcript is available.

The same resident Haru
checkpoint then writes one response using the current request, up to three
completed exchanges, enabled memory and any tool result. The text sequence is
cleared at every request, including after an interruption. Only a current human
turn can open the audio output. During silence the native audio clock advances
the listening lane without giving Robby permission to improvise.

Haru's native audio head can produce words that differ from its own text
tokens, even with no microphone echo. For a reply of up to 20 words and 160
characters the worker auditions the native performance using Robby's original
Mira voice reference (`emolia_c1699.wav`, SHA-256 checked). Parakeet Redux
transcribes the actual candidate audio. The normalized words must match the
entire reply in order, including negations and numbers. An audition is bounded
to eight seconds of generated audio. On a mismatch, or for a longer reply,
Humaneness Voice Small 1.1 Alpha RL reads the planned text with the very same
Mira audio reference. It renders one sentence at a time and can try up to
three seeds. Before transmission the audio must pass a word check. On the
last readout attempt, a confident, full-word match from the local Whisper
Turbo recognizer can resolve a disagreement with Parakeet. If no take passes,
the remaining text appears in the chat as **nur Text**. This can happen with
proper names or noisy synthesis. The browser labels audible turns **Mira
(Haru)** or **Mira (Humaneness Small 1.1)**. The two synthesizers can differ
in delivery. A direct question about the local voice uses the actual engine
of the most recently transmitted audio in that session. An audition and any
retries increase time to first audio.

Browser echo cancellation remains enabled. When the browser timestamps
microphone packets against a playing reply, the Haru worker checks the audio
against a short in-memory reference to that reply. A strong match allows it
to subtract the estimated leakage before both speech detection and native
listening. Other voices and strongly reverberant rooms can still trigger the
detector.

In Buddy mode audio stays on the device until Go Buddy. Stop Buddy or the stop
button can cancel playout locally. During capture and playout the browser checks each 80 ms embedding hop.
A clear Stop can also veto a provisional Go during its 800 ms tail.
During normal live conversation you can
interrupt without a keyword. The local transcript also drives the action
adapter and identifies lookup requests. For lookups, Haru uses a separate
text sequence to produce the tool arguments in short batches. The browser displays each sentence as the server releases its audio.
Source results and animation acknowledgements inform the reply. A misheard
microphone command can still change its meaning. Under sustained overload, the open microphone adapter
skips the oldest buffered audio and shows how much it skipped.

The deployed mixed IQ2_S/IQ4_XS checkpoint uses two RTX 3090s and system
RAM, with five expert layers on GPU 0 and two on GPU 1. The freed VRAM on GPU 1 hosts the reference-conditioned readout worker. The Triton
codec and acoustic head use GPU 0. Warm worker steps measured about
35–42 ms for 133 ms of audio across worker starts. This measures codec and model processing.
Microphone capture, turn-taking, transport and browser playout add latency.
One Haru conversation can run at a time for up to seven minutes.

The host uses Haru revision `69442f20726c72d72c43e8ed09328dfe2aec1772`
and checkpoint revision `97aac210069b78574ab89e7be5c2f31525f4274b`.
Both engines check the same reference file and digest from `haru_reference.py`. The host's
`../haru-dialogues/REPRODUCE.md` documents the llama.cpp build and the
two-sequence bridge. The worker also needs a complete sequence-one reset in
that bridge, which clears llama.cpp attention and recurrent memory for the
planner while preserving the acoustic sequence. On this host the lab's
`patch_bridge.py` includes the function below inside the C ABI. Rebuild and
install the paired library with the existing configured build directory.

```cpp
bool haru_llama_clear_planner(void * handle) {
    return llama_memory_seq_rm(llama_get_memory(static_cast<Engine *>(handle)->ctx), 1, -1, -1);
}
```

```sh
demo_dir="$PWD"
cd ../haru-dialogues
python patch_bridge.py
if ! grep -q haru_llama_clear_planner upstream/haru_llama/haru_llama/csrc/bridge.cpp; then
    git -C upstream apply "$demo_dir/haru_planner_reset.patch"
fi
cmake --build runtime/build --target haru_llama -j2
cp runtime/build/libharu_llama.so runtime/libharu_planner.so
```

For the optional microphone recheck, install `faster-whisper` in the worker
environment or point `ROBO_ASR_DEPS` to the existing isolated installation.
The deployed worker uses `.runtime/haru-asr-deps`. Place these pinned CT2
snapshots under the shared ASR cache. Without the snapshots, Parakeet Redux
continues to handle microphone input.

```sh
hf download Systran/faster-whisper-base --revision ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66 --cache-dir ~/.cache/robby-asr/hub --include config.json model.bin tokenizer.json vocabulary.txt
hf download deepdml/faster-whisper-large-v3-turbo-ct2 --revision 4df90f75321148c3a29a9e2351b7ddf8f5b115a8 --cache-dir ~/.cache/robby-asr/hub
```

The launcher loads the paired library. On the first verified readout the service starts a private
Unix-socket worker with `start_haru_mira.sh`. It loads
`laion/Humaneness-Voice-Small-1.1-Alpha-RL-r128-v1` (revision
`182bc700cac29b2d69295a33398b13e1ca7fba69`) via the original
`../humaneness-small/acting_engine.py`. Both engines use
`fixed-references/audio/emolia_c1699.wav` from that checkout. Its SHA-256 is
`386efe3db9e1acb657732802ed385bf8e9f1aaa0a2ec71f861a210c58e5290ab`.
Set `ROBBY_HUMANENESS_SMALL` to change the runtime directory,
`ROBBY_MIRA_HF_HOME` to point to a populated local model cache or
`ROBBY_MIRA_GPU` to select the readout GPU. The health endpoint reports
`mira_readout_ready` separately. There is no stock-voice fallback. After a hardware restart, run the lab's `fetch.py` to restore
the first weight shard in tmpfs. To restart the deployed worker, use
`systemctl --user restart robby-haru-live`. If its transient unit no
longer exists, from the Robby directory run:

```sh
systemd-run --user --unit robby-haru-live --collect --property=Restart=on-failure --property=RestartSec=15 --property="WorkingDirectory=$PWD" "$PWD/start_haru_live.sh"
curl --fail http://127.0.0.1:8837/health
```

The original web server and tunnel serve both selections. The local
transcription service on port 8822 handles both human speech and native voice verification.
The GPU worker does not need a Google API key. Real news, weather, web
and Wikipedia queries use the respective external services.

To exercise the live models through Chrome, use the same test runner with
`emotions`, `question`, `open` or `buddy` and `--backend haru` or
`--backend gemini`. Set `ROBBY_TEST_SPEECH_DIR` to use naturalistic German
test clips in place of espeak-ng. The emotion test observes the displayed
rig pose and checks for returned audio and text. The Haru question test
also switches back to Gemini with the microphone active.

[Haru checkpoint](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)

## Labs and classic models

Scroll below the live avatar to open Visual Grounding, the audio/video recorder,
AudioSet event analysis, the expression manual, or classic settings. The model
and provider selectors use the active server catalogue. The button opens the
classic ASR → selected language model → TTS conversation inside the Live page.
The settings dropdown shows the original controls for the selected category. Opening
it does not start a second microphone or camera.
Reloading the main live URL starts with Gemini selected. The visual grounding
camera has its own capture control. No camera frames are sent to Gemini by
the live conversation in this build.

This deployment runs the two primary AV specialists on CPU with
`ROBBY_LAB_CPU=1` and AudioSet with `AUDIO_DECISION_DEVICE=cpu`, so their
inference can coexist with Haru and the resident ASR models. GPU-only optional
analyses still depend on available device memory. The AV recording worker
loads the selected audio and video specialists on demand.

To reproduce the Haru overlap test, run
`python browser_haru_barge_check.py URL anger.wav stop.wav` in the Playwright
environment. The first WAV contains “Robby, guck mal richtig böse”, the second
“Stopp, Robby”. Chrome injects the actual recordings into the capture worklet
during audible native output, verifies the old PCM ID disappears, and checks
the new expression, resumed audio, standalone stop and subsequent turn.
`python -m unittest test_haru_turns` checks superseded ASR and delayed tool work.

Use `python browser_live_labs_check.py URL --provider-reply` to test narrow and
wide screens, validate lab links and the real model catalogue, and send one
billable test question through Inkling. On this host the restored tools were
also tested with a single camera image, a speech recording in the AudioSet
lab, and a two-second clip with a red frame and spoken German in the AV lab.
CPU model times for the latter were 116 s (MOSS) and 65 s (LFM3-VL), running
in parallel. Individual recordings and enabled models affect these timings.

The deployment uses the same public origin as the live page. To restore the
CPU lab services on this machine, run the following from the Robby directory
with the existing model caches and Python environment installed:

```sh
AUDIO_DECISION_DEVICE=cpu ~/moss15v2/.venv/bin/python audio_decision/manage.py start
systemd-run --user --unit=robby-av-playground --collect --property=Restart=on-failure \
  --working-directory="$PWD" --setenv=ROBBY_LAB_CPU=1 --setenv=OMP_NUM_THREADS=4 \
  --setenv=MKL_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=1 \
  "$HOME/moss15v2/.venv/bin/python" -u lfm3_service.py
```

## Conversation and memory on the Live page

Open **Gedächtnis** in the header or expand **Gespräch und Gedächtnis** below the conversation. These controls use the same private browser capability, wiki and preferences as the classic interface. A browser can inspect, search and delete its own entries while the microphone is off. The panel shows saved entry and message counts. Haru also reports the actual number of occupied positions in its current duplex sequence. One position can contain audio as well as a text token.

| Control | Effect |
| --- | --- |
| **Gespräch neu beginnen** | Stops playback and capture, discards pending turns and clears saved recent messages. An active call reconnects to a fresh model session in its previous microphone and wakeword mode. Wiki entries survive. An idle page stays idle. |
| **Wissen für diesen Browser merken** | Turning this off starts a session without persisted context and stops updates. Previously saved data stays available for inspection or later reactivation. |
| **Gesamtes Gedächtnis löschen** | After confirmation, deletes this browser’s wiki, entry versions and recent messages and starts with an empty conversation. |
| **Umfang der Erinnerung einstellen** | Sets ceilings for wiki retrieval and recent conversation, and how far to follow links. New sessions pick up these settings. |

Completed exchanges can save text. A local Gemma background request extracts evidence-backed wiki entries using the classic memory updater. Playback can continue during extraction. The recent-message count can change before a new wiki entry appears. The latest stored exchange and a stored fact serve different purposes. Startup history is limited to 1,000 UTF-8 bytes including framing. A wiki lookup uses the existing lexical index and link traversal under a 1,400-byte ceiling, with smaller user budgets taking precedence. Gemini can request a search during a conversation. Haru looks up the current typed or transcribed words before generating its grounded reply. Gemini receives the retrieved text as part of the call to Google. Haru and the wiki updater run locally. Neither service stores raw microphone audio in the wiki.

Resets increment the workspace generation on disk. A late writer from an old call cannot restore a deleted entry or conversation. A fresh Haru connection starts a new native audio sequence with the existing model weights and Mira reference. The panel shows the titles used by a lookup so you can distinguish retrieval from what the model eventually says. Retrieval does not guarantee that the model will verbalize a fact accurately.

Reproduce the storage and live checks with a disposable browser profile. These commands exercise the real services and the Gemini check uses API quota.

```sh
python -m unittest test_live_memory test_knowledge_memory test_haru_turns
python browser_live_memory_check.py http://127.0.0.1:8793/desk-robot/ gemini
python browser_live_memory_check.py http://127.0.0.1:8793/desk-robot/ haru
python browser_live_labs_check.py http://127.0.0.1:8793/desk-robot/
```

In a December 5, 2026 browser run, a disposable user introduced herself as Iris and said she liked the oboe. After clearing the recent conversation, the stored wiki entry survived and both engines answered the instrument question with “Oboe”. The fresh Haru sequence reported 530 occupied positions from its built-in setup and voice reference. Disabling memory prevented the next exchange from being stored. Full deletion returned zero entries and zero messages. The test covered resets with the microphone off and during an open microphone connection. This is a functional recall check, not a population-wide accuracy estimate.


### Checking for an unprompted second reply

Before the turn-handling fix, an open-microphone WebSocket reproducer sent
only digital zeros and one typed German greeting. The worker marked the reply
complete at 8.0 seconds, then finished an unsolicited second spoken reply at
35.8 seconds. No microphone speech was sent. The old clock kept sampling the
robot lane after a completed reply.

From the Robby directory, run the following separately in the Playwright
environment, with the local Haru service running. The check opens a real Chrome
microphone worklet, waits in silence, submits one greeting, observes the first
completed answer, waits another 30 seconds and asks a new question. Its
loopback variant mixes actual Robby playout into the test microphone at 28%
amplitude with 55 ms of added delay. Both tests turn off persistent memory for
their disposable browser profiles.

```sh
python browser_haru_silence_check.py http://127.0.0.1:8793/desk-robot/
python browser_haru_silence_check.py http://127.0.0.1:8793/desk-robot/ --loopback
python -m unittest test_haru_turns test_haru_echo
```

On December 5, 2026 Chrome received one Haru greeting followed by 30 seconds
without another reply, both with a silent input and with simulated loudspeaker
leakage. The subsequent question produced audio in each case. In the public
open-microphone interruption check, the spoken stop cut playout 296 ms after
the start of the test clip and zero old reply packets arrived after the cut.
The spoken request for an angry face cut the previous reply in 375 ms and
started the new action and voice response. These times describe those
individual runs. The loopback check does not model every physical room.

## Verifying the Haru voice in the public demo

Use the public browser check with the same two questions as the reported
Thorsten regression and a longer quotation that exercises the sentence reader:

```sh
export ROBO_PYTHON="$HOME/moss15v2/.venv/bin/python"
uv run --isolated --with playwright python browser_haru_content_check.py "$url" --voice-regression --typed --save-playback /tmp/mira-check
```

Set `url` to the demo's `/desk-robot/?engine=haru` URL. Use `--neural-mic`
instead of `--typed` to test microphone recognition too. In that test the
synthetic user speaks with Piper. The saved files contain only Robby's replies.

On December 5, 2026 Chrome received all three answers in **Mira (Humaneness
Small 1.1)** through the public tunnel. The first two inputs were the user's
exact wording entered in the text box. Parakeet transcribed the returned PCM
as the displayed answer on all three turns, allowing capitalization,
punctuation and the homophones *Thorsten* and *Torsten*. Twelve seconds of
microphone silence produced no further reply. On CPU, the local SpeechBrain
ECAPA encoder gave cosine similarities of 0.620, 0.697 and 0.703 to the
original Mira reference. Against a separately synthesized German Thorsten
control, the same clips scored 0.057, 0.093 and 0.115. These are sample
comparisons. Live microphone accuracy is a separate issue. In a synthetic
microphone run both Parakeet and Whisper Turbo heard *Grabensatz* in place of
*geraden Satz*. The browser accurately displayed the error. A warm Haru frame
took 39.2 ms at the last service start. This is a model-step time; auditions,
transcription, text planning and transport add to the total reply latency.

## Checking the meaning of a Haru reply

An audio packet or a moving avatar proves that playback started. To test the
answer itself, the browser regression sends microphone speech through the
worklet, requires the handshake to identify Haru, captures all returned PCM,
and transcribes that waveform. It checks the presented reply, the speaker
label and the spoken words. The four test prompts cover a greeting, counting
from one to five, a factual question about France, and a two-clause follow-up
about the Seine. The test continues listening for twelve seconds after the
last answer. An alternative fixture uses the espeak-ng voice with intentionally
difficult pronunciation. Use `--recordings DIR` with `1.wav` through `4.wav`
to compare other recordings of the same four phrases.

Run one browser test at a time because the worker serves one conversation.
Set `ROBO_PYTHON` to the Python interpreter with Piper and SciPy installed.
The public URL can replace the loopback URL below.

```sh
url='http://127.0.0.1:8793/desk-robot/?engine=haru'
uv run --isolated --with playwright python browser_haru_content_check.py "$url" --neural-mic --save-playback /tmp/haru-test-playback
uv run --isolated --with playwright python browser_haru_content_check.py "$url"
uv run --isolated --with playwright python browser_haru_silence_check.py "$url" --loopback
python -m unittest test_haru_turns test_haru_echo test_live_memory test_knowledge_memory
```

The baseline exposed two distinct failures on this host. A microphone request
to count to five produced a JSON-like native caption and a waveform that the
local ASR heard as “I”. In a separate forced-text audition, Haru's caption
listed five numbers, while its waveform transcribed as “It's why”. Both were
synthetic test recordings. Checking silence after a reply would miss both
failures. The speech-presence check, transcript agreement and closed output
lane address different parts of the problem.

The local microphone recheck used faster-whisper 1.2.1 and CTranslate2 4.8.4.
On short German fixtures the smaller CPU check took about 0.4 seconds in a
fixed-language benchmark. The larger confirmation took about 3.4 seconds for
an uncertain phrase in the same benchmark. The browser also incurs endpoint,
transport, text generation, voice audition and playout time.

On December 5, 2026, the public Chrome test with espeak-ng passed the greeting,
counting and capital questions. The native Mira recording of “Mir geht es gut,
danke. Und dir?” passed the word check. An independent Whisper Large v3 Turbo
transcription of the saved PCM also recovered the entire greeting and all five
numbers in the counting answer. The fourth espeak-ng recording failed the
intended-answer test. The recognizers heard the river *Leine* in place of
*Seine*, and Haru answered *Hannover*. A separate Turbo run supplied with the
previous France/Paris exchange also heard *Leine*. The fixture remains in the
test suite. A one-word answer can also be ambiguous when graded by ASR alone:
two separate readouts of *Paris* were both recognized by Redux, while Turbo
transcribed one as “Tachis”. Replaying the saved waveform helps adjudicate such
disagreements.

Before the Mira readout change, all four intended answers passed through the public browser with clearer Piper microphone fixtures. A separate Whisper Large
v3 Turbo pass on the four saved server waveforms recovered “Mir geht es gut,
danke. Und dir?”, all five numbers in order, “Paris” and “Die Seine fließt
durch Paris.” The Paris answer used the verified native Mira voice. The other
three used Piper. These eight microphone trials cover two synthetic input
voices and four prompts. They do not measure conversational accuracy for a
population of human speakers.

In the final interruption run, the angry-face request cut the story 396 ms
after the test clip began, the stop command cut it in 392 ms, and the new
arithmetic question cut it in 424 ms. No old reply packets arrived after any
cut. The action was scheduled, the stop stayed silent, and the waveform after
the arithmetic question transcribed with the answer four. A later request
started another audible turn. In the simulated loudspeaker loopback run, one
greeting was followed by 30 seconds without another response.

### Roboteur Voice Lab

Select **Roboteur Voice Lab · Qwen4 + Humaneness Voice** in the live room, or open `/desk-robot/?engine=roboteur`. Start the conversation and grant microphone access. In open mode you can speak naturally or interrupt a reply. In wakeword mode the browser keeps a recording locally until the send phrase, then submits it as a push-to-talk turn. A take can contain up to 18 seconds, including the control phrases. You can also type a message. The voice selector lists the endpoint’s available voices and applies to the next answer.

The browser connects to the same-origin `/desk-robot/roboteur/ws` route. The Robby server checks the configured Voice Lab’s health and opens one upstream WebSocket per conversation. In open mode it passes 16 kHz microphone PCM plus a synchronized playback reference in packets of 512 samples per channel. In wakeword mode it sends mono PCM between the upstream push-to-talk controls. The endpoint performs ASR, turn detection, language generation and speech synthesis. The browser plays the returned audio at the advertised sample rate, shows streaming text and ignores cancelled turns. The existing avatar command interpreter handles explicit movement requests from the recognized or typed text. On this endpoint Robby starts a fresh session and requests its closure on disconnect. The relay sends no saved Robby memory, camera images, API keys or speaker profiles.

The default upstream is the provided Voice Lab tunnel. Set `ROBBY_ROBOTEUR_BASE_URL` to the new HTTPS origin and restart the Robby web process if that tunnel moves. The other engines keep their own routes. [Upstream implementation and wire protocol](https://github.com/roboteur-research/robby-voice-assistant/tree/b3d34c906e5da600abb3d73c42b174e7841c7c0a)

To exercise the full route, run `python browser_roboteur_check.py https://YOUR-ROBBY-HOST/desk-robot/` from this directory. The test needs Chromium, Playwright, eSpeak NG, FFmpeg and the released v3 wakeword fixtures. It injects a German arithmetic question, requires a correct text answer and non-silent 48 kHz reply audio in both modes, checks the local wakeword upload gate, changes voices and tests a typed somersault command and interruption. It opens real remote sessions.

Public replay on 7 December 2026 used an injected Chromium microphone. The open-mode test received nine audible PCM packets from Small, and the wakeword test received eight from Large. Both answered the spoken German arithmetic question correctly. The wakeword test observed no microphone upload before the send phrase. The open-mode run also executed the requested somersault and stopped its spoken reply.
