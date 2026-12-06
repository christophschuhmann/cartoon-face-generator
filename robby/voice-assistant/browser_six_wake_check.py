"""Inject authored 16-kHz audio into the actual web room. Verify local discard and send."""

import argparse
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import subprocess
from urllib.parse import urlsplit, parse_qsl, urlencode, urlunsplit

import soundfile as sf
from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC
from browser_german_wake_check import clip


async def check(url, samples, engine, interrupt_delay_ms):
    p = urlsplit(url)
    url = urlunsplit(
        p._replace(query=urlencode({**dict(parse_qsl(p.query)), "engine": engine}))
    )
    data, sr = sf.read(samples / "six-commands.wav", dtype="float32")
    assert sr == 16000
    chunks = {
        r["command"]: base64.b64encode(
            data[r["start_sample"] : r["end_sample"]].astype("<f4").tobytes()
        ).decode()
        for r in json.loads((samples / "six-commands.json").read_text())
    }
    with tempfile.TemporaryDirectory() as tmp:
        question = Path(tmp) / "question.wav"
        subprocess.run(
            [
                "espeak-ng",
                "-v",
                "de",
                "-s",
                "148",
                "-w",
                str(question),
                "Erzähle mir bitte eine lange Geschichte über eine Katze.",
            ],
            check=True,
        )
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"],
            )
            page = await browser.new_page()
            try:
                await page.add_init_script(
                    WIRE_MIC
                    + "localStorage.setItem('robby.live.wakeLanguage','de');localStorage.setItem('robby.memorySettings', JSON.stringify({enabled:false}));"
                )
                assert (await page.goto(url)).ok
                await page.wait_for_function(
                    "window.robo && !document.querySelector('#call').disabled"
                )
                await page.evaluate("""() => {
                    window.messages=[];window.replies=0;window.sentCommands=[];
                    const send=robo.send.bind(robo);robo.send=m=>{if(typeof m==='string')sentCommands.push(m);return send(m)};
                    const fn=robo.on.message;robo.on.message=m=>{if(['buddy_wake','asr_sentence','reply','error','turn_done'].includes(m.type))messages.push(m);fn(m)};
                    const play=robo.play.bind(robo);robo.play=x=>{replies++;return play(x)};
                }""")
                await page.click("#call")
                await page.wait_for_function(
                    "document.querySelector('#status').textContent==='Warte auf Hey Robby'",
                    timeout=90000,
                )

                async def say(cmd):
                    await page.evaluate("data=>inject(data)", chunks[cmd])

                async def state(name):
                    await page.wait_for_function(
                        "expected=>document.querySelector('#lamp').dataset.state===expected",
                        arg=name,
                        timeout=10000,
                    )

                for command in ("stop_robby", "stop_bitte", "stop_please"):
                    await say("hey_robby")
                    await state("recording")
                    await say(command)
                    await state("waiting")
                    assert await page.evaluate("robo.sentMicSamples===0"), command
                    await page.wait_for_timeout(1450)
                await say("hey_robby")
                await state("recording")
                await page.evaluate("data=>inject(data)", clip(question))
                assert await page.evaluate("robo.sentMicSamples===0")
                await say("go_please")
                await page.wait_for_function(
                    "messages.some(m=>m.type==='buddy_wake'&&m.reason?.startsWith('Request submitted'))",
                    timeout=35000,
                )
                await page.wait_for_function("replies>0 && robo.sources.length>0", timeout=120000)
                await page.wait_for_timeout(interrupt_delay_ms)
                await page.evaluate("window.beforeStop=buddyWakeDiagnostics().at(-1)?.end || 0")
                await say("stop_robby")
                await page.wait_for_function(
                    "sentCommands.some(m=>m==='interrupt' || m.startsWith('interrupt:'))",
                    timeout=10000,
                )
                await page.wait_for_timeout(900)
                assert await page.evaluate("robo.sources.length === 0"), "Reply restarted after stop"
                result = await page.evaluate("""() => ({uploaded:robo.sentMicSamples,replyPackets:replies,interrupted:true,
                    question:messages.find(x=>x.type==='asr_sentence')?.text,errors:messages.filter(x=>x.type==='error').map(x=>x.error)})""")
                assert not result["errors"] and (
                    engine != "inkling"
                    or "go please" not in result["question"].casefold()
                ), result
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception:
                print("Status:", await page.locator("#status").inner_text(), flush=True)
                print(
                    "Events:",
                    await page.evaluate(
                        "window.messages?.map(m=>[m.type,m.reason,m.error]).slice(-15)"
                    ),
                    flush=True,
                )
                print("Stop evidence:", await page.evaluate("""() => ({
                    recent:window.sentCommands?.filter(v=>v.startsWith('buddy:')||v.startsWith('interrupt')).slice(-10),
                    after:window.buddyWakeDiagnostics?.().filter(r=>r.end>window.beforeStop && r.scores.stop_robby>.1).map(r=>[r.state,r.end,r.scores.stop_robby]),sources:robo.sources.length
                })"""), flush=True)
                raise
            finally:
                await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "wakewords/v3",
    )
    parser.add_argument("--engine", choices=["gemini", "inkling"], default="inkling")
    parser.add_argument("--interrupt-delay-ms", type=int, default=900)
    a = parser.parse_args()
    asyncio.run(check(a.url, a.samples, a.engine, a.interrupt_delay_ms))
