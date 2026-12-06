# Live spoken stop phrases

When Robby is speaking in sentence-stream mode, a fresh ASR partial containing
an explicit stop control cancels playback directly, without waiting for the
speaker-embedding check or the semantic Laya decision. It does not produce a
spoken acknowledgement or use the phrase to enroll a speaker. The microphone
remains active. Existing TYGER and semantic interruption paths remain in use.

Examples: `Stopp`, `Stopp Stopp`, `Stopp Robby`, `Robby halt`, `leise Robby`,
`Robbie quiet`, `Stop Robbie`, `Robby wait`, and `Hör bitte auf`. Matching is
case insensitive and recognizes explicit ASR spellings including Robby, Robbie,
Robbi, Robi, Robie, Roby, Rabi, Rabbi, Robo, Robot, Hobby, Hoppy, Wobby and Wobbly. The last
four are possible ASR confusions, not fuzzy matches. The full list and exclusions are in
`stop_commands.py`; it also recognizes Cyrillic `стоп`, which was observed in
a German stop test. Common negated and definitional phrases are excluded.
Partials may be revised, however, and no word-list matcher can perfectly infer
intent. Old recognition results are rejected using reply and age checks.

The direct path deliberately does **not** verify that the stop came from the
conversation owner. A background speaker or a playback echo may therefore
stop Robby. The text echo check and browser acoustic echo cancellation still
operate but do not guarantee separation. This is a tradeoff for responsiveness.
Likewise, the match only fires once actual ASR text arrives; microphone capture,
speech segmentation, GPU contention, recognition and network transport still
contribute latency. The separate `Stop reply` button is an immediate manual
fallback. Interruption is not speaker authentication.

With Parakeet Ultra, or with Parakeet Redux in the open Inkling conversation, a short live stop probe can
use up to three seconds of already-received microphone audio during playback,
without waiting for the lagging TYGER hop clock. If another ASR model is selected,
the original recognition path remains. The probe is single-flight and falls
back to the existing path if the required microphone frames are unavailable.

## Interrupting Inkling in the web demo

With the microphone open, say **Stopp**, **Warte bitte** or **Danke, das reicht** to end the reply. You can also ask a new question while Robby speaks. For example, “Stopp, wie viel ist sieben plus zwei?” cancels playback and submits the complete question once your voice pauses. The stop button can cancel a reply while Inkling is still preparing its first audio.

On Inkling, the browser compares microphone samples with Robby's actual audio output and subtracts a measured loudspeaker echo. In an open session the server also filters residual leakage using the reported playback position. During speech, the active recognizer can check the latest microphone window every 280 ms, with one check in flight. A completed check only affects the reply it observed. An explicit stop takes effect on recognition. When the deployed multilingual recognizer returns one ambiguous word or an empty result during fresh speech, a short independent CPU Whisper check can confirm “Stop” from the audio. A revised short utterance can also be checked after cancellation to keep a garbled control out of the conversation. The secondary recognizer uses no suggested transcript. This deployment uses the German decode of the pinned multilingual Tiny checkpoint. Install it with the command below, or point `ROBO_STOP_WHISPER_DIR` at that snapshot. The existing English Buddy command decoder can confirm “Stop” when the multilingual weights are unavailable. A new question needs fresh speech and sufficient words distinct from the current reply. The ordinary pause detector still determines when the new utterance is complete. Cancellation discards remaining audio for the old reply ID, including chunks already in transit.

In **Buddy mode**, say **Stop Buddy** to stop silently or **Hey Buddy** to interrupt and start recording. Wait for the red light, speak, then say **Go Buddy** to send. The browser uses its own playback reference to suppress speaker leakage before wakeword detection. When the main transcript misses a locally detected Go, the server checks the recorded tail. A quiet boundary permits a shorter command-only window while preserving the original timestamp of the last word of the question. If the check remains uncertain, the recording stays available and the UI asks for Go again. Microphone audio stays on the device until Go. Accents, competing voices and reverberation can still affect recognition.

To exercise the public route, run the following in the voice-assistant directory on a host with Chrome, Playwright, FFmpeg and the demo's Piper environment. Set `ROBO_PYTHON` to the Piper Python executable and `BUDDY_FIXTURES` to the directory containing the synthetic `hey.wav`, `go.wav` and `stop.wav` command recordings. Each case opens a fresh browser session and uses real Inkling and Humaneness audio. The test mixes an attenuated copy of that live output into the microphone with a 70 ms delay.

```sh
rev=d90ca5fe260221311c53c58e660288d3deb8d356
hf download Systran/faster-whisper-tiny --revision "$rev" --local-dir "$HOME/.cache/robby-command-whisper/$rev"
python browser_inkling_interrupt_check.py https://YOUR-DEMO-HOST/desk-robot/
node test_wake_echo.mjs
```

The timing starts at the beginning of each simulated utterance and ends when Chrome receives the server cancellation. The test also checks that the old playback stops, a pure stop stays silent and an interrupting arithmetic question receives a new spoken reply. A physical phone or room may produce different results.

On December 5, 2026, Chrome on the public deployment stopped a German Piper “Stopp” after 746 ms and a second synthetic voice after 1,273 ms. The latter used the independent acoustic check. “Stopp Robby, stopp!” stopped playback after 683 ms. A new arithmetic question interrupted the old answer after 1,125 ms and received a spoken response. Two subsequent Buddy runs took 776 and 827 ms from the start of “Hey Buddy” to cancellation, then submitted the new arithmetic question via Go. Echo-only runs produced no interruption in either mode. These individual measurements include simulated microphone playback and network transport. They do not measure performance across rooms or accents.

## Tests

```sh
/home/c4r33u19/moss15v2/.venv/bin/python -m unittest \
  test_stop_commands test_sentence_reliability test_stop_feedback \
  test_speaker_session test_shared_turn
/home/c4r33u19/.local/bin/uv run --no-project --with playwright \
  --python /home/c4r33u19/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3 \
  browser_instant_stop_check.py --fixture christoph-stop
espeak-ng -v de -s 145 -w /tmp/robby-stop-pair.wav 'Stopp Robby'
# Repeat the browser command above with --fixture /tmp/robby-stop-pair.wav.
```

The browser test uses a synthetic prerecorded utterance mixed with delayed TTS
echo, the public HTTPS UI, actual ASR, LLM and TTS. It is not a physical-room
or multi-person test. Test output in `logs/` is local and excluded from exports.
On 2026-11-20 a short prerecorded synthetic `Stopp` stopped real TTS via the
direct path in 2,055 ms from the start of the 1.104-second fixture. The browser
received the stop-bearing ASR preview at 2,051 ms and cancellation at 2,055 ms.
Earlier single runs before the microphone-clock and Cyrillic-alias changes took
4,785 ms for this fixture and 5,260 ms for `Bitte hör auf zu sprechen`. These
isolated trials are not controlled latency distributions or a guarantee; actual
recognition may be slower, wrong or absent.
A separate browser run using an eSpeak synthetic “Stopp Robby” did not stop
within the 12-second deadline. A subsequent isolated Parakeet transcription
of that fixture returned “Stop hobby”; this led to the explicit `hobby` alias.
After adding it, another run stopped at 3,958 ms; its ASR had earlier produced
“Stop wobby” and “Stop wobbly”, so these observed spellings were also added.
In the final rerun the same synthetic two-word audio stopped playback after
1,993 ms, 3 ms after a `Stop.` preview. ASR did not emit the name in this run,
so it verifies the live short-stop path, not independent acoustic recognition
of the name variants. The spelling variants were separately unit-tested.
