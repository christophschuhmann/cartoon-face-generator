# Robby on a phone

Robby opens on a single screen with the existing animated desk robot, one large voice control and a settings button. The signed Android application bundles the screen, renderer, expression catalogue and audio client. A native Android Activity supplies microphone permission handling, lifecycle controls and Android Keystore storage. The same interface runs in Safari on iPhone. The conversation needs network access to the Robby server.

## Talk

- **Hold to talk** is selected on first use. Grant microphone permission, press and hold, speak, then release. Audio stays in the capture buffer until release. Releasing stops the microphone track before uploading. A recording lasts up to 60 seconds with Gemini or 18 seconds with Roboteur. A very short tap is discarded. Space or Enter also work on a keyboard.
- **Free conversation** supports Gemini 4 Live and Roboteur Voice Lab. Tap once to open the microphone and the Live connection. Wait for the listening indicator, then speak naturally or interrupt. Tap again to end both. Opening settings or sending the app into the background also ends the session. Returning to the app requires another explicit start.
- **Performances.** Try “Mach einen Salto”, “Dreh dich im Kreis” or “Schau überrascht”. Gemini Live has the existing avatar and live lookup tools. The Hydrogen pipeline can schedule gestures and expressions while speaking.
- **On iPhone**, open the mobile URL in Safari. Use Share → Add to Home Screen for standalone display. Android devices need Android 8 or later and an up-to-date System WebView. A working microphone and a secure HTTPS origin are required.

## Models and keys

Gemini 4 Live is the default in both interaction modes. Hold to talk also offers Gemini 4 Hydrogen directly through Google or through OpenRouter. In these two routes the server transcribes the recording with Parakeet Redux, streams Hydrogen text and sends complete sentences to Gemini 3.8 Flash Lite TTS. Short leading sentences accumulate until there are six words. A short final answer is still spoken. Delivery instructions and emotion metadata remain separate from spoken text. Up to two TTS requests overlap with language generation. Each has a bounded PCM queue. Audio is played in sentence order as the first chunks arrive.

### Roboteur Voice Lab in Android 1.5

Open **Einstellungen → Sprachmodell → Roboteur Voice Lab** and select **Gedrückt halten** (push to talk) or **Frei sprechen** (hands-free). Tap **Fertig**. The app remembers the selection. Under **Stimme bei Roboteur**, keep the endpoint default or select Humaneness Large 1.7 or Small 1.1 Alpha RL. Choose a different voice if the endpoint reports that your selection is unavailable.

The app connects to the same Robby relay as the desktop demo at `/desk-robot/roboteur/ws`. The relay contacts the configured Roboteur speech endpoint for ASR, reply generation and speech synthesis. Operators can set `ROBBY_ROBOTEUR_BASE_URL` on the relay when the upstream hostname changes, without shipping another APK. The provider needs no personal key. The conversation transcript belongs to the current connection. Roboteur manages its own speaker profiles and notes across connections. The APK keeps the local Gemini profiles, personal API keys, camera and the separate Robby wiki out of Voice Lab requests.

In push-to-talk mode the phone holds the 16 kHz microphone samples until release, or automatically submits at the 18-second limit. In free conversation, wait for **Ich höre zu**, then speak. The app sends synchronized 32 ms microphone and playback-reference packets for echo handling and plays the response at the rate advertised by the endpoint. Ending the conversation, opening settings or leaving the app closes the session and releases the microphone.

#### Learning a voice and interrupting Robby

Choose **Frei sprechen** to try interruptions. Introduce yourself naturally, for example “Hallo Robby, ich heiße Anna. Erzähl mir eine Geschichte über den Mond.” Speak alone for a few seconds. Voice Lab groups unfamiliar voices into temporary guests. An indirect mention gives a tentative name. A clear self-introduction with usable speech can create a provisional profile. Repeated matches can strengthen it. The badge shows the latest speaker estimate. A new profile can appear in settings before the next utterance updates the badge. A name match is an estimate and gives no access rights.

- While Robby speaks, the person who asked the current question can change the subject mid-answer. Keep speaking through the pause. The server retains the start of the interruption for transcription. A full profile is optional for this comparison.
- A different voice talking in the background should leave playback running. Anyone can say **Stopp Robby**. Short acknowledgements and playback echo can be ignored.
- When Robby is silent, a different person can start a turn. In push-to-talk mode the microphone closes when you release the button. Pressing again deliberately takes the floor.

Open **Einstellungen → Roboteur Voice Lab → Stimmen und Notizen verwalten** to view guests, learned voices and notes. Deleting a profile also removes its linked notes. **Alle Roboteur-Daten löschen** clears profiles, guests, enrollment history and notes for that installation. Do this before uninstalling if you want the server data cleared. Guests expire after up to 24 hours of inactivity. Persistent profiles can hold up to eight voice embeddings each. Anyone using the same installation shares this workspace.

**Protocol.** The APK creates a random 256-bit capability in its Android Keystore-backed vault. The mobile browser stores its own capability locally. The first message on the Robby WebSocket with `profiles=1` supplies this capability to the relay over TLS. The relay uses the upstream `X-Robby-Memory-Key` header and checks the returned namespace before accepting audio. Without this isolation every phone behind the same relay could share an IP-based workspace. The same-origin POST route `/desk-robot/roboteur/profiles` uses that capability to list or remove entries. Treat it as private. Older clients without the handshake use fresh per-connection namespaces.

The speaker matching, voice activity detection, echo filtering and stop-word checks run on the Roboteur server. The APK sends synchronized mic and playback samples, stops queued audio on the server’s interrupt event, and keeps the mic open. The active-speaker feature flags come from the upstream health response. The older optional speaker-verification flag has a different purpose. Tested against Roboteur revision `b4cfa35`.

**Two-voice test on Android 15.** Install 1.5 over 1.4 and run the test below on an isolated test device. In our emulator run, the second voice was rejected during a story, Anna interrupted with an ordinary question, and her whole question reached the recognizer. After reconnecting she was recognized again. The second voice then stopped playback and asked a question during silence. The server flagged uncertainty about its identity and kept it separate. The profile list, deletion, reset and separation from another workspace were checked separately. These are synthetic inputs through a real Android worklet and remote inference. They do not measure false accepts or rejects in a noisy room.

**Android verification.** The signed 1.4 APK installed over 1.3 on an Android 15 emulator. A German speech fixture passed through the app’s actual capture worklet, both public tunnel hops and the remote models. In both modes Roboteur transcribed “Wie viel ist zwei plus zwei?” and returned a spoken answer of four. Large 1.7 ran in push-to-talk and Small 1.1 Alpha RL in free conversation. Both responses played at 48 kHz. The test also checks that push-to-talk sends no samples before release and that ending capture stops the Android microphone track. This exercises the emulator audio path. Handset acoustics and loudspeaker echo need physical-device testing.

To repeat this on a test emulator with WebView debugging enabled, start the installed app, grant microphone access, then run the following from the voice-assistant directory. Supply a WAV recording of the same question. The test uses Python 3.11+ with aiohttp and FFmpeg.

```bash
adb shell am start -n org.laion.robby/.Room
pid=$(adb shell pidof org.laion.robby | tr -d '\r')
port=$(adb forward tcp:0 "localabstract:webview_devtools_remote_${pid}")
python mobile/smoke_roboteur_android.py "$port" /path/to/arithmetic-question.wav
# For the additional two-voice test, prepare the German Piper voices kerstin
# and karlsson in separate subdirectories of /path/to/voices with their ONNX
# and .onnx.json files. Install piper-tts==1.3.0 in the test environment.
python mobile/speaker_fixtures.py /path/to/voices /tmp/robby-speaker-fixtures
python mobile/smoke_active_speaker.py "$port" /tmp/robby-speaker-fixtures
adb forward --remove "tcp:$port"
```

The speaker and language model use the configured server credentials by default. Enter a personal Gemini key to use it for Google calls, or an OpenRouter key for the OpenRouter text route. OpenRouter text still uses Google for speech. Android encrypts personal keys with an app-specific AES-GCM key managed by Android Keystore. Safari keeps them in the current page. The trusted Robby relay receives them over TLS, forwards them only to the selected provider and does not store them. Clearing a key field and saving restores the server credential. The signed APK contains no provider or signing keys.

## Memory

Memory is enabled on first launch. A random capability private to this installation or browser selects its workspace on the Robby server. It is not an account or a cross-device sync mechanism. Uninstalling or clearing app data removes that device's access. Use **Gesamtes Gedächtnis löschen** first if you want to delete server data too.

The local wiki updater extracts user-supported facts into entries, including names, preferences and routines. Each entry has trigger words, links, sourced facts and revision history. The explorer shows the current facts, keywords and related concepts. Set lookup depth to zero, one or two links. Notes are data and cannot execute commands. In Gemini Live the model can look up relevant facts on demand. Hydrogen retrieves matches to the transcribed question before generating its answer.

At the selected threshold (5,000, 7,500 or 10,000 estimated text tokens), a background Hydrogen request summarizes an older prefix of the saved text history through the selected provider. This budget uses UTF-8 bytes divided by three, plus per-message overhead. It is independent of the provider's audio context window. The commit checks the workspace generation and exact prefix under a lock, preserving concurrent new turns and respecting resets. A failed compaction can be retried on a subsequent turn. The recent raw history has a separate storage cap. The wiki is independent of that cap. Disabling memory leaves existing saved entries accessible to the explorer. Clearing the conversation drops the summary and history; the full reset also removes the wiki.

The wiki design follows the trigger words, related concepts and background updates in [LAION Bud-E Flutter](https://github.com/LAION-AI/bud-e-flutter-openrouter). See also [Gemini Live](https://aistudio.google.com/docs/live-api), [Gemini speech synthesis](https://aistudio.google.com/docs/speech-generation) and [OpenRouter streaming](https://openrouter.ai/docs/api_reference/streaming).

## Build and serve

From this repository's voice-assistant directory, install JDK 17, Android SDK Platform 35, Build Tools 35.0.0, zip and OpenSSL. Run:

```sh
export ANDROID_HOME=/absolute/path/to/Android/Sdk
export JAVA_HOME=/absolute/path/to/jdk-17
export ROBBY_ORIGIN=https://your-robby-domain.example
./mobile/build-android.sh
adb install -r mobile/build/Robby.apk
```

The script generates a private signing store under ~/.config/robby-mobile-signing on first build. Retain the store and password privately to issue compatible upgrades. Override ROBBY_SIGNING_DIR to select an existing signing directory. The APK embeds one allowlisted HTTPS origin. A new hostname requires a rebuild of the app. A stable custom hostname is preferable for long-lived installations.

The existing Python 3.12 Robby aiohttp service serves GET /desk-robot/mobile/, WS /desk-robot/mobile/ws and POST /desk-robot/api/memory. It uses the existing Cloudflare tunnel. Copy the signed APK to static/downloads/Robby.apk to serve the in-demo download. Source files live in static/mobile/, mobile/android/, mobile_memory.py and mobile_voice.py. The release build includes exact copies of the shared avatar dependencies. The website and APK can be updated independently, but changes to bundled assets require a fresh APK.

## Verification

Run the following from the voice-assistant directory. The speech and memory smoke tests use real providers and incur API usage. The browser test needs Playwright, Chrome, and a 48 kHz mono WAV with a spoken request; the socket test uses ffmpeg to resample the supplied recording. The test scripts use no personal stored content. The memory test creates a temporary separate workspace.

```sh
python -m unittest discover -s mobile -p 'test_mobile.py'
espeak-ng -v de -s 150 -w /tmp/robby-command.wav 'Hallo Robby, mach einen Salto und sag mir kurz, wie es dir geht.'
ffmpeg -v error -y -i /tmp/robby-command.wav -ar 48000 -ac 1 /tmp/robby-browser.wav
python mobile/smoke_voice.py /tmp/robby-command.wav
python mobile/smoke_browser.py /tmp/robby-browser.wav
python mobile/smoke_memory.py
```

On Android, revoke microphone permission or start with a clean emulator. Open the app in portrait, grant permission, switch to free conversation, then stop or press Home. Run `adb shell cmd appops get org.laion.robby RECORD_AUDIO` while recording and after each stop. Repeat in hold-to-talk mode and rotate the device. Inspect an idle portrait screen, the settings sheet and the landscape screen. A desktop WAV-backed run separately verifies that the page sends zero microphone packets before release and receives actual reply PCM afterwards.

### Tested on 5 December 2026

The public APK download matched the signed local artifact byte-for-byte and installed on an Android 15 (API 35) x86_64 emulator with Android System WebView 124. Portrait, landscape, the settings sheet, first-use microphone permission, hold/release, ending a live conversation and leaving the app were exercised. Android AppOps reported a running microphone during capture and a finished operation after release or backgrounding. In a separate Chrome test using recorded speech, the app sent zero audio packets during the hold, then received audible PCM and a somersault command after release.

One public HTTPS/WebSocket run per route used the same spoken German request for a somersault. Times run from submission of an already recorded utterance to receipt of the first PCM packet. Device playback buffering and recording time are excluded.

| Route | First PCM | Audio packets | Action received |
| --- | ---: | ---: | --- |
| Gemini 4 Live | 2.48 s | 32 | Somersault |
| Hydrogen on Google + Flash Lite TTS | 4.26 s | 119 | Somersault |
| Hydrogen on OpenRouter + Flash Lite TTS | 6.01 s | 125 | Somersault |

A separate speech test transcribed the generated PCM back to the exact seven-word German target sentence. Style instructions remained inaudible. A real memory test recalled the name Maren from the wiki, compacted a synthetic 7,951-token history to a summary plus 1,980 estimated tokens of recent messages, reopened it and reset it. Three mobile regression tests and fifteen existing memory tests passed. No physical iPhone test or signed iOS build was performed.

## Android 1.1 • conversation and play

Gemini Live and both Hydrogen routes share the mobile character directions in
[mobile_character.py](../mobile_character.py). Robby enjoys personal stories,
follows the narrator's lead and may ask about one detail. He keeps a person in
the story distinct from the visitor. The wiki uses the user's own words as
search terms, so a remembered German story can be found even if the updater
summarized the episode in English. Names come from speech recognition and can
need a correction. Memory can be switched off and reset in Settings.

The app can play during a quiet moment. After 18 seconds of audio from a single
reply have reached the device's playback position, it can also do one body spin
if the avatar is free. These spontaneous speaking spins have a 90-second
cooldown and respect reduced motion. Starting to capture a story suppresses
idle play. Six recently displayed movements and their reasons are available
for up to a day with memory enabled. The app records a movement after drawing
it on screen. Opening a session shares these observations with the relay.
Gemini Live can query updated movements during the conversation, and Hydrogen
receives them with each new turn. Turning memory off keeps subsequent movements
in app memory for the current visit. Resetting the conversation or memory
clears the device's action history.

Run the animation tests with Node 24 or newer:

```sh
node --test mobile/test_play.mjs
```

The memory smoke test introduces Maren, her sister Nora and their neighbour
Tom in a canoe story. It checks all three names and the original German query
after opening the same workspace again.

Run `python mobile/smoke_story.py` to check two real Gemini Live sessions. It introduces Tom and Nora in the first, asks about the sister and the canoe in the second, checks for spoken audio and clears its isolated test workspace.

## Adopt Me, speaker references and camera in Android 1.3 and the web room

Open **Settings → Adopt Me · Kamera und Personen** on Android, or the matching section below the web conversation. **Adopt Me · Baby-Robby** starts off. Turn it on to meet a playful little robot from Münster. He looks up to you, wants to learn about your life and likes making up games together. The personality directions reach Gemini Live, mobile Flash TTS and the web Humaneness voice. You can accept, decline or postpone his invitation to adopt him. The settings let you correct the caregiver's name or reset the story.

**Automatic voice references.** With Adopt Me enabled, start a voice conversation and introduce yourself in your own words, for example “Mein Name ist Jonas. Ich bin gerne mit meinem Fahrrad unterwegs.” Speak alone for about five seconds. A clear self-introduction and a usable sample trigger an automatic save. A small notice identifies whose voice was saved. The local profile contains a name, a short audio clip and a speaker embedding. Duplicate names keep their original reference. Up to eight people can be stored. Open the same settings to review the list or delete an entry. Outside Adopt Me you can turn speaker profiles on separately and review your recording before saving. Choose **Eigene Stimme aufnehmen** if you also want to approve a reference photo.

Profiles live in this app or browser on this device. When voice profiles are active, starting a Gemini Live session sends the saved clips through the relay to Google as labelled conversation history. Approved photos are included when Gemini camera sharing is on. The relay holds these media in memory. Inkling receives a tentative name. Silero and WeSpeaker check the microphone audio locally. Short, ambiguous or mixed samples may require another introduction. [CPU models, thresholds, fixtures and measured Android times](LOCAL_SPEAKER.md)

**Local face following.** Enable **Robbys Blick folgt meinem Gesicht** and allow the front camera during a voice conversation. Robby turns toward the position of your eyes in the picture. The APK bundles MediaPipe Face Landmarker, which measures facial landmarks on the CPU in a separate worker at up to five frames per second. It tracks one visible face and returns to a neutral pose after losing it. **Gemini Live darf die Frontkamera sehen** separately controls sharing pictures with Gemini. You can turn sharing off and keep local face following on. Continuous Gemini conversation can send a low-resolution JPEG about once a second. Buddy shares only during active capture. Push-to-talk can include a still with the submitted utterance.

**Memory** searches the existing personal wiki with keyword matching and up to two relationship hops. The live room's new default knowledge allowance is 25,000, adjustable up to 30,000. Existing saved settings take precedence. The budget is a conservative UTF-8 token upper bound. Only matching material is used. Both Gemini rooms load a recent summary and relevant notes at session start. Audio transcription can trigger a background lookup, and the model can request additional entries while conversing. Completed exchanges feed an evidence-checked background wiki update. At the configured history threshold a background model summarizes the older portion. A different person mentioned in a story remains a separate entity. Text memory can be disabled. On a shared device stored stories are shared conversation context. The app is designed for conversation and does not provide biometric access control.

### Verification

Run the following from the voice-assistant directory with the deployed server available. Use a disposable browser profile and a five-second or longer WAV from one consenting speaker. The media smoke test uses synthetic coloured cards. It exercises transmission of distinct historical and live images. Repeat real-room testing before relying on identity in overlapping speech.

```sh
python -m pytest -q mobile/test_companion.py mobile/test_mobile.py test_live_memory.py
python mobile/smoke_auto_enrol.py http://127.0.0.1:8793/desk-robot/mobile/ jonas-introduction.wav Jonas
python mobile/smoke_gaze.py http://127.0.0.1:8793/desk-robot/mobile/ frontal-portrait.jpg
python mobile/smoke_companion.py http://127.0.0.1:8793/desk-robot/mobile/ sample.wav
python mobile/smoke_companion.py http://127.0.0.1:8793/desk-robot/ sample.wav
PYTHONPATH=. python mobile/smoke_companion_live.py 'wss://YOUR_HOST/desk-robot/gemini/ws?mode=open&memory=1'
python mobile/smoke_story.py --base 'https://YOUR_HOST'
bash mobile/build-android.sh
```

Android 1.3 was installed over the previous release on an Android emulator. A moving test portrait drove the normal release render loop from about +16° to −12° of head pan. With Gemini camera sharing disabled, the test observed zero outgoing camera frames and the local tracker released the camera on stop. Live microphone and push-to-talk tests using a synthetic spoken introduction each saved the name and a 256-dimensional embedding, without a review dialog, and recovered the profile after a page reload. In another trial Gemini dropped the words introducing the name. The app left the profile unsaved. Introduce yourself again if the saved-name notice does not appear. These tests used controlled inputs; physical phone cameras and microphones still need field testing.

The public tests exercised profile recording, consent, playback, persistence after reload and deletion, an Inkling reply with Humaneness audio, a head stroke followed by Gemini speech, and recall across two Gemini sessions. One isolated camera still sent directly before a question was mistaken for a historical image. A continuous camera and microphone test correctly distinguished the two. The Android emulator exercised the camera permission prompt, simultaneous microphone and camera operation, and release of both on backgrounding.

[Android memory schema, example workspace and reset semantics](MEMORY.md)
