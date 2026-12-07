"""Use the real remote speech pipeline with a synthetic Chromium microphone."""

import argparse
import asyncio
import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import soundfile as sf
from playwright.async_api import async_playwright

from browser_gemini_live_check import WIRE_MIC
from browser_german_wake_check import clip


async def run(browser, url, mode, samples, question):
    page = await browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    await page.add_init_script(
        WIRE_MIC
        + """
      localStorage.setItem('robby.live.wakeLanguage','de');
      localStorage.setItem('robby.live.wakeEnabled.v2',%s);
    """
        % json.dumps(str(mode == "wake").lower())
    )
    try:
        assert (await page.goto(url)).ok
        await page.wait_for_function(
            "window.robo && !document.querySelector('#call').disabled"
        )
        assert await page.locator("#live-model").input_value() == "roboteur"
        await page.evaluate("""() => {
          window.probe={events:[], packets:0,peak:0,rate:0};
          const fn=robo.on.message;
          robo.on.message=m=>{probe.events.push(m);fn(m)};
          const play=robo.play.bind(robo);robo.play=buf=>{
            const pcm=new Int16Array(buf,4);for(const n of pcm)probe.peak=Math.max(probe.peak,Math.abs(n));
            play(buf);if(robo.sources.length){probe.rate=robo.sources.at(-1).buffer.sampleRate;probe.packets++}
          };
        }""")
        await page.click("#call")
        await page.wait_for_function(
            "probe.events.some(m=>m.type==='live_ready')", timeout=30000
        )
        if mode == "wake":
            await page.wait_for_function(
                "document.querySelector('#status').textContent==='Warte auf Hey Robby'",
                timeout=90000,
            )
            wave, sr = sf.read(samples / "six-commands.wav", dtype="float32")
            assert sr == 16000
            phrases = {
                r["command"]: base64.b64encode(
                    wave[r["start_sample"] : r["end_sample"]].astype("<f4").tobytes()
                ).decode()
                for r in json.loads((samples / "six-commands.json").read_text())
            }
            await page.evaluate("s=>inject(s)", phrases["hey_robby"])
            await page.wait_for_function(
                "document.querySelector('#lamp').dataset.state==='recording'"
            )
        else:
            await page.select_option("#lab-voice", "small_rl")
            await page.wait_for_function(
                "probe.events.some(m=>m.type==='roboteur_voice' && m.voice==='small_rl')"
            )
        await page.evaluate("s=>inject(s)", clip(question))
        if mode == "wake":
            assert await page.evaluate("robo.sentMicSamples===0")
            await page.evaluate("s=>inject(s)", phrases["los_bitte"])
        await page.wait_for_function(
            "probe.events.some(m=>m.type==='user_turn') && probe.packets>0 && probe.peak>128",
            timeout=120000,
        )
        await page.wait_for_function(
            "probe.events.some(m=>m.type==='turn_done')", timeout=120000
        )
        result = await page.evaluate("""() => ({
          heard:probe.events.find(m=>m.type==='user_turn').text,
          answer:probe.events.filter(m=>m.type==='transcript').map(m=>m.text).join(''),
          voice:document.querySelector('#lab-voice').value,
          output_hz:probe.rate,pcm_packets:probe.packets,peak:probe.peak,
          sent:robo.sentMicSamples,errors:probe.events.filter(m=>m.type==='error')})""")
        assert result["output_hz"] == 48000 and re.search(
            r"vier|\b4\b", result["answer"], re.I
        ), result
        assert not errors and not result["errors"] and result["sent"] > 0, (
            errors,
            result,
        )
        if mode == "open":
            # Exercise text, explicit avatar movement, and cancellation on the same connection.
            await page.fill(
                "#message",
                "Mach einen Salto und erzähle eine Geschichte über den Mond.",
            )
            await page.locator("#typing button").click()
            await page.wait_for_function(
                "probe.events.some(m=>m.type==='action' && m.steps.some(x=>x.kind==='somersault'))"
            )
            await page.wait_for_function(
                "!document.querySelector('#interrupt').disabled && robo.sources.length>0"
            )
            await page.click("#interrupt")
            await page.wait_for_function("robo.sources.length===0")
            await page.wait_for_timeout(800)
            assert await page.evaluate("robo.sources.length===0")
            result["typed_somersault_and_stop"] = True
        print(json.dumps({mode: result}, ensure_ascii=False), flush=True)
        await page.click("#call")
        assert await page.evaluate("!robo.stream && !robo.ws")
    except Exception:
        print(
            "Browser state:",
            await page.evaluate("""()=>({state:document.querySelector('#status')?.textContent,
          guide:document.querySelector('#activity')?.textContent, events:window.probe?.events.slice(-8),errors:window.probe?.events.filter(x=>x.type==='error')})"""),
            errors,
            flush=True,
        )
        raise
    finally:
        await page.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--mode", choices=["open", "wake", "both"], default="both")
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "wakewords/v3",
    )
    parser.add_argument("--question", type=Path)
    args = parser.parse_args()
    base = urlsplit(args.url)
    url = urlunsplit(base._replace(query="engine=roboteur"))
    with tempfile.TemporaryDirectory() as tmp:
        path = args.question or Path(tmp) / "question.wav"
        if not args.question:
            subprocess.run(
                [
                    "espeak-ng",
                    "-v",
                    "de",
                    "-s",
                    "146",
                    "-w",
                    str(path),
                    "Wie viel ist zwei plus zwei?",
                ],
                check=True,
            )
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"],
            )
            try:
                for mode in ["open", "wake"] if args.mode == "both" else [args.mode]:
                    await run(browser, url, mode, args.samples, path)
            finally:
                await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
