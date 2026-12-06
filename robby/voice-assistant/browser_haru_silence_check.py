"""One real Haru greeting, followed by digital silence or artificial loudspeaker leakage."""

import argparse
import asyncio
import json
import struct
import time

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC


async def run(url, loopback, engine="haru"):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"],
        )
        page = await browser.new_page()
        await page.add_init_script(WIRE_MIC)
        await page.add_init_script(
            "localStorage.setItem('robby.memorySettings', JSON.stringify({enabled:false}))"
        )
        frames = []

        def receive(payload):
            event = (
                json.loads(payload)
                if isinstance(payload, str)
                else {"type": "pcm", "id": struct.unpack_from("<i", payload)[0]}
            )
            frames.append((time.monotonic(), event))

        page.on("websocket", lambda ws: ws.on("framereceived", receive))

        async def event(start, kind, timeout=30):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for i, (_, e) in enumerate(frames[start:], start):
                    if e["type"] == "error":
                        raise AssertionError(e["text"])
                    if e["type"] == kind:
                        return i
                await asyncio.sleep(0.075)
            raise AssertionError(
                (kind, [(e["type"], e.get("text")) for _, e in frames[-12:]])
            )

        async def talk(text):
            await page.fill("#message", text)
            await page.locator("#typing button").click()

        try:
            assert (await page.goto(url)).ok
            await page.select_option("#live-model", engine)
            await page.uncheck("#buddy-mode")
            await page.click("#call")
            ready = await event(0, "live_ready", 60)
            if engine == "haru":
                assert frames[ready][1].get("model") == "haru"
            if loopback:
                await page.evaluate("""() => {
                    const gain=robo.ctx.createGain(),delay=robo.ctx.createDelay();
                    gain.gain.value=.28;delay.delayTime.value=.055;
                    robo.output.connect(gain);gain.connect(delay);delay.connect(testMic);
                }""")
            await page.wait_for_timeout(4300)
            assert not any(
                e["type"] in ("pcm", "transcript", "turn_done") for _, e in frames
            )
            start = len(frames)
            await talk("Moin, wie geht's dir?")
            await event(start, "pcm")
            end = await event(start, "turn_done", 60)
            words = "".join(
                e["text"] for _, e in frames[start:end] if e["type"] == "transcript"
            )
            print("Haru reply", repr(words), flush=True)
            assert len(words.strip()) >= 4
            await page.wait_for_timeout(30000)
            extra = [
                e["type"]
                for _, e in frames[end + 1 :]
                if e["type"] in ("pcm", "transcript", "user_turn", "turn_done", "barge")
            ]
            assert not extra, extra[:12]
            assert not any(e["type"] == "user_turn" for _, e in frames[start:])
            assert await page.evaluate("robo.sentMicSamples>30*16000")
            await talk("Wieviel ist zwei plus zwei?")
            await event(end + 1, "pcm")
            print(
                "loopback" if loopback else "silence",
                "one answer, 30 s quiet, follow-up answered",
                flush=True,
            )
        finally:
            await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("--loopback", action="store_true")
    p.add_argument("--engine", choices=["haru", "gemini"], default="haru")
    args = p.parse_args()
    asyncio.run(run(args.url, args.loopback, args.engine))
