"""Inject real speech through Chrome's capture worklet during native Haru playback."""

import argparse
import asyncio
import base64
import json
import re
from pathlib import Path
import struct
import subprocess
import time

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC
from browser_haru_content_check import hear


async def run(url, speech, stop, question=None):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"],
        )
        page = await browser.new_page()
        await page.add_init_script(WIRE_MIC)
        frames = []

        def receive(payload):
            event = (
                json.loads(payload)
                if isinstance(payload, str)
                else {
                    "type": "pcm",
                    "id": struct.unpack_from("<i", payload)[0],
                    "samples": payload[4:],
                }
            )
            frames.append((time.monotonic(), event))

        page.on("websocket", lambda socket: socket.on("framereceived", receive))

        async def event(mark, matches, timeout=30):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for t, e in frames[mark:]:
                    if e["type"] == "error":
                        raise RuntimeError(e)
                    if matches(e):
                        return t, e
                await asyncio.sleep(0.035)
            raise AssertionError(
                [e for _, e in frames[mark:] if e["type"] != "pcm"][-15:]
            )

        def pcm(wav):
            return base64.b64encode(
                subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(wav),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-f",
                        "f32le",
                        "pipe:1",
                    ]
                )
            ).decode()

        async def talk(text):
            await page.fill("#message", text)
            await page.locator("#typing button").click()

        try:
            assert (await page.goto(url)).ok
            await page.wait_for_function(
                "window.robo && !document.querySelector('#call').disabled"
            )
            await page.select_option("#live-model", "haru")
            await page.locator("#buddy-mode").uncheck()
            await page.click("#call")
            _, ready = await event(0, lambda e: e["type"] == "live_ready", 60)
            assert ready.get("model") == "haru", ready
            cases = [(speech, "action"), (stop, "stop")]
            if question:
                cases.append((question, "math"))
            for wav, case in cases:
                await talk(
                    "Erzähl mir eine ausführliche Geschichte über einen großen roten Drachen."
                )
                await page.wait_for_function(
                    "robo.sources.length && robo.level() > .018", timeout=30000
                )
                old_id = await page.evaluate("robo.sources.at(-1).roboId")
                mark = len(frames)
                data = pcm(wav)
                start = time.monotonic()
                await page.evaluate("data=>{window.injection=inject(data)}", data)
                cut, _ = await event(mark, lambda e: e["type"] == "barge", 5)
                await page.evaluate("window.injection")
                _, transcript = await event(mark, lambda e: e["type"] == "user_turn")
                assert not any(
                    e.get("id") == old_id and e["type"] == "pcm"
                    for t, e in frames[mark:]
                    if t > cut
                )
                if case == "stop":
                    await page.wait_for_timeout(2400)
                    assert not any(
                        e["type"] == "pcm" for t, e in frames[mark:] if t > cut
                    )
                    assert not await page.evaluate("robo.sources.length")
                elif case == "action":
                    _, action = await event(mark, lambda e: e["type"] == "action")
                    assert action["steps"][0]["emotion"] == "anger", action
                    await event(
                        mark, lambda e: e["type"] == "pcm" and e["id"] != old_id
                    )
                else:
                    await event(
                        mark, lambda e: e["type"] == "pcm" and e["id"] != old_id
                    )
                    await event(
                        mark,
                        lambda e: e["type"] == "transcript"
                        and e.get("role") == "robby"
                        and ("4" in e["text"] or "vier" in e["text"].lower()),
                    )
                    await event(mark, lambda e: e["type"] == "turn_done")
                    returned = b"".join(
                        e["samples"]
                        for _, e in frames[mark:]
                        if e["type"] == "pcm" and e["id"] != old_id
                    )
                    heard = await asyncio.to_thread(hear, returned)
                    assert re.search(r"\b(vier|4)\b", heard, re.I), heard
                print(
                    json.dumps(
                        {
                            "input": wav.name,
                            "transcript": transcript["text"],
                            "clip_start_to_cut_ms": round(1000 * (cut - start)),
                            "old_pcm_after_cut": 0,
                            "result": {
                                "stop": "silent",
                                "action": "anger action and new audio",
                                "math": "four in new reply and waveform readback",
                            }[case],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            after = len(frames)
            await talk("Sag bitte hallo.")
            await event(after, lambda e: e["type"] == "pcm")
            print("Next turn produced audio after Stop.", flush=True)
        finally:
            await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("speech", type=Path, help="German request for an angry face")
    p.add_argument("stop", type=Path, help="German spoken stop request")
    p.add_argument("--question", type=Path, help="German question asking two plus two")
    a = p.parse_args()
    asyncio.run(run(a.url, a.speech, a.stop, a.question))
