# How Robby remembers a conversation on Android

The APK has three kinds of stored information. The text wiki and recent conversation live in the Robby server's private data directory. Voice references and optional reference photos live in the app on the device. Provider credentials use the Android Keystore-backed settings bridge. The app's advanced settings let the user inspect and manage their data. [Mobile setup and controls](README.md) · [Local speaker recognition](LOCAL_SPEAKER.md)

## Following a turn from the microphone to a saved note

1. On first launch the client generates a random 32-byte workspace capability and keeps its hexadecimal representation under `robby.mobile.cap` in WebView local storage. Possession allows access to that workspace. This is separate from the user's name and provider key. The mobile defaults enable memory, allow up to 25,000 units of retrieved knowledge, follow one relationship hop and schedule conversation compression at an estimated 5,000 tokens. Existing settings override the defaults. [Mobile client](../static/mobile/room.js)
2. A completed exchange appends a user and assistant turn. A background extractor proposes entities and facts. For a fact to be saved, it needs evidence matching text in the user's speech transcript. Transcription and interpretation can both be wrong. The explorer shows the evidence so the user can check it. A relationship points to the entry for the related title. A person mentioned in a story can have an entry even when they have never spoken to Robby. [Mobile turn processing](../mobile_memory.py) · [Extraction and validation](../memory_session.py)
3. On recall, title and trigger matches and a BM25 search produce starting entries. The search follows inbound and outbound links up to the configured hop limit. It includes matching source quotations in mobile retrieval and packs results within the knowledge allowance, dropping detail if necessary. The allowance uses a conservative UTF-8 byte upper bound. Search and compression use different accounting methods. [Retrieval](../knowledge_memory.py) · [Live recall](../live_memory.py)
4. Compression can start at 5,000, 7,500 or 10,000 estimated history tokens. A background request summarizes an older prefix and keeps the recent turns. It checks both the exact prefix and the workspace epoch before committing. A reset increments the epoch so an earlier extraction or compression job cannot restore data after deletion. [Compressor](../mobile_memory.py)

## What is on disk

The default server root is `~/.local/share/robby-memory`. Operators can set `ROBO_MEMORY_DIR`. The workspace directory name is the SHA-256 digest of the capability. The Android package and Git repository contain the implementation and examples. The workspace files are created at runtime.

| Workspace file | Contents |
|---|---|
| `state.json` | `epoch`, ordered `history`, and an optional `mobile_summary` after compression |
| `<24 hex characters>.json` | One wiki entry. The filename is derived from the normalized title. It contains kind, title, summary, detail, keyed facts, search triggers, related entry IDs, update time and up to five earlier versions. |
| `.lock` | Serializes changes across processes. Writes use temporary files and atomic replacement. |

The [fictional example](memory-example.json) was produced using the same store as the app. “Nela” and “Vega” introduce two linked entries. Follow the link on Nela's entry to see which fact created it. The store caps a workspace at 256 entries and 12,000,000 bytes. “Clear conversation” removes the current history and summary. “Reset memory” also removes wiki entries. Turning the memory switch off pauses use of the text store. [Store implementation](../knowledge_memory.py)

The device's IndexedDB database `robby.speaker.references` has a `people` store keyed by name. When voice profiles are enabled, a Gemini Live session can receive labelled reference clips. Sharing the corresponding photo also requires the camera-sharing setting. A matching voice supplies a tentative speaker name. Users can review and forget device profiles separately from server text memory. [Device profiles](../static/companion.js) · [Android settings bridge](android/src/org/laion/robby/Room.java)

## Verify a checkout

Run these offline tests from `robby/voice-assistant` in the Robby Python environment. They exercise linked recall, evidence checks, resets, stale updates and the mobile client contract.

```bash
python -m pytest -q test_knowledge_memory.py test_live_memory.py mobile/test_mobile.py mobile/test_companion.py
```

[APK download and build instructions](README.md) · [Memory smoke test that uses a real provider](smoke_memory.py)

From that same directory, `sha256sum -c mobile/source-sha256.txt` verifies the published mobile UI, Android source and shared memory components in this release. The signed 1.3 APK has SHA-256 `688a147a597cdb219939971138654dd26d8a01e273a1ee2b4897199fdfc4fabf`.
