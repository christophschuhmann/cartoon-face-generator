"""Run two synthetic voices through a dedicated Android test installation and the live relay."""

import argparse
import asyncio
import base64
import json
import subprocess
from pathlib import Path

from aiohttp import ClientSession
from smoke_roboteur_android import Page, PROBE


def clip(path):
    return base64.b64encode(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        )
    ).decode()


async def exercise(page, folder):
    async def speak(name):
        print("Playing", name, flush=True)
        await page.js(
            "speakFixture(" + json.dumps(clip(folder / (name + ".wav"))) + ")"
        )

    async def start():
        await page.command("Page.reload")
        await asyncio.sleep(1.3)
        await page.wait("!!document.querySelector('#speak:enabled')")
        await page.js(PROBE)
        await page.js("""settings.click();document.querySelector('input[value=live]').click();
         route.value='roboteur';route.dispatchEvent(new Event('change'));
         labVoice.value='large17';save.click()""")
        await page.wait("!sheet.open")
        await page.js("speak.click()")
        await page.wait(
            "labTest.input && labTest.events.some(m=>m.type==='live_ready' && m.active_speaker_barge_in && m.speaker_memory)"
        )

    async def mark():
        await page.js("labTest.events=[];labTest.played=0;labTest.acks=0")

    async def report():
        print(
            await page.js(
                """labTest.events.filter(m=>['speaker_identity','speech_check','user_turn','speaker_profiles','barge','error'].includes(m.type))"""
            ),
            flush=True,
        )

    async def playing():
        await page.wait("labTest.played>0 && statusText.textContent==='Robby spricht'")

    async def finished():
        await page.wait(
            "labTest.acks>0 && labTest.events.some(m=>m.type==='turn_done') && statusText.textContent==='Ich höre zu'",
            90,
        )

    try:
        await start()
        await speak("intro")
        await playing()
        await report()
        await mark()
        await speak("bg")
        await page.wait(
            "labTest.events.some(m=>m.reason==='other_speaker_during_reply')", 15
        )
        assert await page.js(
            "!labTest.events.some(m=>m.type==='barge') && statusText.textContent==='Robby spricht'"
        )
        await report()
        await mark()
        await speak("question")
        await page.wait(
            "labTest.events.some(m=>m.type==='barge') && labTest.events.some(m=>m.type==='user_turn' && /zwei|2/i.test(m.text))"
        )
        await report()
        await finished()
        await page.js("settings.click();speakerPanel.open=true")
        await page.wait("document.querySelectorAll('.profileRow').length>0", 15)
        print(await page.js("speakerList.innerText.slice(0,320)"), flush=True)
        assert await page.js("/Anna/i.test(speakerList.innerText)")
        await start()
        await speak("long")
        await playing()
        await report()
        assert await page.js(
            "labTest.events.some(m=>m.type==='speaker_identity' && m.status==='ACCEPTED' && /Anna/i.test(m.display_name))"
        )
        await mark()
        await speak("stop")
        await page.wait(
            "labTest.events.some(m=>m.command==='stop') && labTest.events.some(m=>m.type==='barge') && statusText.textContent==='Ich höre zu'",
            12,
        )
        await report()
        await asyncio.sleep(1)
        await mark()
        await speak("other")
        await playing()
        await report()
        assert await page.js(
            "labTest.events.some(m=>m.type==='user_turn' && /drei|3/i.test(m.text))"
        )
        await finished()
    finally:
        await report()
        await page.js("window.robbySuspend()")


async def main(port, folder):
    async with ClientSession() as http:
        async with http.get(f"http://127.0.0.1:{port}/json/list") as response:
            targets = await response.json(content_type=None)
        url = next(
            t["webSocketDebuggerUrl"]
            for t in targets
            if t["url"].endswith("/desk-robot/mobile/")
        )
        async with http.ws_connect(url) as ws:
            await exercise(Page(ws), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.port, args.folder))
