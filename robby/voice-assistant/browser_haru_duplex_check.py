"""Public browser check for native Haru, using generated or recorded German microphone fixtures."""

import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import time
import wave

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC
from browser_haru_content_check import hear, speech

QUESTIONS = [
    "Moin, wie geht es dir?",
    "Bitte zähle auf Deutsch von eins bis fünf.",
    "Wie heißt die Hauptstadt von Frankreich?",
]


STORY = [
    "Ich habe heute meine Fahrprüfung bestanden. Ich bin richtig erleichtert!",
    "Weißt du noch, was ich heute bestanden habe?",
    "Morgen fahre ich zum ersten Mal alleine. Hast du einen Tipp für mich?",
]


async def run(url, recordings, save, conversation=False):
    questions = STORY if conversation else QUESTIONS
    with tempfile.TemporaryDirectory() as work:
        clips = [
            speech(q, Path(work), recordings / f"{i}.wav" if recordings else None, True)
            for i, q in enumerate(questions, 1)
        ]
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"],
            )
            try:
                page = await browser.new_page()
                await page.add_init_script(WIRE_MIC)
                events = []

                def frame(raw):
                    msg = (
                        json.loads(raw)
                        if isinstance(raw, str)
                        else {
                            "type": "pcm",
                            "bytes": raw[4:],
                            "reply": int.from_bytes(raw[:4], "little"),
                        }
                    )
                    events.append((time.monotonic(), msg))

                page.on("websocket", lambda ws: ws.on("framereceived", frame))

                async def wait(offset, kind, timeout):
                    async with asyncio.timeout(timeout):
                        while True:
                            for t, e in events[offset:]:
                                if e["type"] == "error":
                                    raise AssertionError(e["text"])
                                if e["type"] == kind:
                                    return t, e
                            await asyncio.sleep(0.035)

                assert (await page.goto(url)).ok
                await page.wait_for_selector("#live-model:enabled")
                if "engine=haru-native" in url:
                    assert await page.input_value("#live-model") == "haru-native"
                await page.select_option("#live-model", "haru-native")
                assert not await page.is_visible("#typing")
                assert not await page.is_visible("#buddy-mode")
                await page.click("#call")
                _, ready = await wait(0, "live_ready", 60)
                assert ready.get("path") == "native_duplex", ready
                start = len(events)
                await page.wait_for_timeout(5000)
                assert not any(
                    e["type"] in ("pcm", "transcript") for _, e in events[start:]
                )
                print("Quiet before first input: 5 s", flush=True)
                for i, sound in enumerate(clips):
                    start = len(events)
                    t0 = time.monotonic()
                    await page.evaluate("d=>inject(d)", sound)
                    await wait(start, "turn_done", 22)
                    returned = events[start:]
                    pcm = b"".join(
                        e["bytes"] for _, e in returned if e["type"] == "pcm"
                    )
                    caption = "".join(
                        e["text"] for _, e in returned if e["type"] == "transcript"
                    )
                    assert not any(
                        s in caption
                        for s in ["<think>", "</think>", "<|im_start|>", "<tool_call>"]
                    ), caption
                    if pcm and save:
                        save.mkdir(parents=True, exist_ok=True)
                        with wave.open(str(save / f"{i + 1}.wav"), "wb") as out:
                            out.setparams((1, 2, 24000, 0, "NONE", ""))
                            out.writeframes(pcm)
                    spoken = await asyncio.to_thread(hear, pcm) if pcm else ""
                    print(
                        json.dumps(
                            dict(
                                question=questions[i],
                                caption=caption,
                                readback=spoken,
                                pcm_blocks=len(pcm) // 6400,
                                first_pcm_from_clip_start_s=next(
                                    (
                                        round(t - t0, 2)
                                        for t, e in returned
                                        if e["type"] == "pcm"
                                    ),
                                    None,
                                ),
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                start = len(events)
                await page.wait_for_timeout(12000)
                assert not any(
                    e["type"] in ("pcm", "transcript") for _, e in events[start:]
                )
                print("Quiet after last reply: 12 s", flush=True)
                if conversation:
                    return
                # Interrupt as soon as the first controllable response starts.
                start = len(events)
                await page.evaluate("d=>inject(d)", clips[1])
                await wait(start, "pcm", 8)
                mark = len(events)
                ts = time.monotonic()
                await page.evaluate("d=>inject(d)", clips[2])
                await wait(mark, "turn_done", 22)
                cut = next(
                    (
                        i
                        for i in range(mark, len(events))
                        if events[i][1]["type"] == "barge"
                    ),
                    None,
                )
                if cut is None:
                    print("No interruption observed on this attempt.", flush=True)
                else:
                    before = {
                        e["reply"] for _, e in events[start:cut] if e["type"] == "pcm"
                    }
                    after = events[cut + 1 :]
                    assert not any(
                        e["type"] == "pcm" and e["reply"] in before for _, e in after
                    )
                    pcm = b"".join(e["bytes"] for _, e in after if e["type"] == "pcm")
                    spoken = await asyncio.to_thread(hear, pcm) if pcm else ""
                    print(
                        "Interruption",
                        json.dumps(
                            dict(
                                cut_from_clip_start_ms=round(
                                    (events[cut][0] - ts) * 1000
                                ),
                                old_pcm_after_cut=0,
                                readback=spoken,
                                caption="".join(
                                    e["text"]
                                    for _, e in after
                                    if e["type"] == "transcript"
                                ),
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            finally:
                await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("--recordings", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--conversation",
        action="store_true",
        help="Exercise a personal story, follow-up recall, and a request for advice",
    )
    opt = p.parse_args()
    asyncio.run(run(opt.url, opt.recordings, opt.save, opt.conversation))
