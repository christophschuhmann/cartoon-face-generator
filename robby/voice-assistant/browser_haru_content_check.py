"""Public Chrome test: grade the returned waveform as well as the subtitle, across turns."""

import argparse
import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from pathlib import Path
from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC


def speech(text, root, recording=None, neural=False):
    wav = root / "mic.wav"
    if recording:
        wav = recording
    elif neural:
        # Keep browser dependencies separate from the deployed Piper/ONNX environment.
        cwd = Path(__file__).resolve().parent
        subprocess.run(
            [
                os.environ.get("ROBO_PYTHON", "python"),
                "-c",
                "from cpu_voice import synthesize; from scipy.io.wavfile import write; import sys; "
                "write(sys.argv[1],48000,synthesize(sys.argv[2],'de'))",
                str(wav),
                text,
            ],
            cwd=cwd,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(cwd / ".runtime/piper-lib"), os.environ.get("PYTHONPATH", "")]
                ),
            },
            check=True,
        )
    else:
        subprocess.run(
            ["espeak-ng", "-v", "de", "-s", "148", "-w", str(wav), text], check=True
        )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(wav),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    return base64.b64encode(raw).decode()


def hear(pcm):
    x = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-i",
            "-",
            "-af",
            "aresample=16000:osf=s16",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        input=pcm,
    )
    parts = []
    for offset in range(0, len(x), 20 * 64000):
        block = x[offset : offset + 20 * 64000]
        if len(block) < 6400:
            block += bytes(6400 - len(block))
        req = urllib.request.Request(
            "http://127.0.0.1:8822/transcribe/parakeet_redux",
            data=block,
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=18) as response:
                parts.append(json.load(response)["text"])
        except urllib.error.HTTPError as error:
            raise AssertionError(
                (len(block), error.code, error.read()[:512])
            ) from error
    return " ".join(parts)


async def run(
    url,
    recordings=None,
    playback_dir=None,
    neural=False,
    voice_regression=False,
    typed=False,
):
    cases = [
        ("Moin, wie geht es dir?", r"moin|mir geht|gut|prima|bereit|hallo|bestens"),
        (
            "Bitte zähle auf Deutsch von eins bis fünf.",
            r"(eins|1)\W+(zwei|2)\W+(drei|3)\W+(vier|4)\W+(und\W+)?(fünf|5)",
        ),
        ("Wie heißt die Hauptstadt von Frankreich?", r"paris"),
        ("Durch welche Stadt fließt dort die Seine? Nenne die Stadt.", r"paris"),
    ]
    if voice_regression:
        cases = [
            (
                "Schaffst du es jetzt, einen geraden Satz zu reden?",
                r"ja|natürlich|klar|satz|sprechen|schaffe",
            ),
            (
                "Aber warum redest du jetzt einfach mal mit der lokalen Stimme?",
                r"mira.*(?:thorsten|torsten)",
            ),
            (
                "Wiederhole bitte wortwörtlich: Heute gehen wir alle zusammen in den Garten und schauen uns die bunten Blumen und die kleinen Vögel vor unserem Fenster an.",
                r"garten.*blumen.*fenster",
            ),
        ]
    with tempfile.TemporaryDirectory() as work:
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

            def receive(raw):
                frames.append(
                    json.loads(raw)
                    if isinstance(raw, str)
                    else {"type": "pcm", "pcm": raw[4:]}
                )

            page.on("websocket", lambda ws: ws.on("framereceived", receive))

            async def wait(mark, kind, timeout):
                async with asyncio.timeout(timeout):
                    while not any(e["type"] == kind for e in frames[mark:]):
                        errors = [e for e in frames[mark:] if e["type"] == "error"]
                        if errors:
                            raise AssertionError(errors)
                        await asyncio.sleep(0.05)

            try:
                assert (await page.goto(url)).ok
                await page.select_option("#live-model", "haru")
                await page.uncheck("#buddy-mode")
                await page.click("#call")
                await wait(0, "live_ready", 60)
                assert (
                    next(e for e in frames if e["type"] == "live_ready").get("model")
                    == "haru"
                )
                for index, (question, pattern) in enumerate(cases):
                    mark = len(frames)
                    if typed:
                        await page.fill("#message", question)
                        await page.click("#typing button")
                    else:
                        await page.evaluate(
                            "data=>inject(data)",
                            speech(
                                question,
                                Path(work),
                                recordings / f"{index + 1}.wav" if recordings else None,
                                neural,
                            ),
                        )
                    await wait(mark, "turn_done", 70)
                    events = frames[mark:]
                    heard = " ".join(
                        e["text"] for e in events if e["type"] == "user_turn"
                    )
                    if typed:
                        heard = question
                    text = "".join(
                        e["text"] for e in events if e["type"] == "transcript"
                    )
                    pcm = b"".join(e["pcm"] for e in events if e["type"] == "pcm")
                    voices = [e for e in events if e["type"] == "haru_voice"]
                    assert voices and all(
                        e["voice"] == "Mira"
                        and e["engine"] in ("Humaneness Small 1.1", "Haru")
                        for e in voices
                    ), [(e["type"], e.get("text")) for e in events]
                    voice = voices[-1]
                    if voice_regression and index == 2:
                        assert voice["engine"] == "Humaneness Small 1.1", voice
                    assert pcm, [(e["type"], e.get("text")) for e in events]
                    if playback_dir:
                        playback_dir.mkdir(exist_ok=True, parents=True)
                        with wave.open(
                            str(playback_dir / f"{index + 1}.wav"), "wb"
                        ) as out:
                            out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                            out.writeframes(pcm)
                    spoken = await asyncio.to_thread(hear, pcm)
                    print(
                        json.dumps(
                            dict(
                                question=heard,
                                reply=text,
                                spoken=spoken,
                                voice=voice,
                                seconds=round(len(pcm) / 48000, 2),
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    assert (
                        await page.locator(
                            '#turns li[data-role="robby"] strong'
                        ).last.inner_text()
                    ) == f"Robby · Mira ({voice['engine']})"
                    if index == 0:
                        assert not re.search(r"\bMorin\b", text, re.I), text
                    if index == 3:
                        assert len(heard.split()) >= 6, heard
                    assert (
                        heard
                        and voice
                        and re.search(pattern, text, re.I)
                        and re.search(pattern, spoken, re.I)
                    ), (text, spoken)
                    assert (
                        len(re.findall(r"\b(i'm|thanks|today|hello)\b", spoken, re.I))
                        == 0
                    )
                mark = len(frames)
                await page.wait_for_timeout(12000)
                assert not any(
                    e["type"] in ("pcm", "transcript", "user_turn", "turn_done")
                    for e in frames[mark:]
                )
                print(
                    "No extra speech during twelve seconds of microphone silence.",
                    flush=True,
                )
            finally:
                await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument(
        "--recordings",
        type=Path,
        help="Directory with 1.wav to 4.wav for the four listed questions",
    )
    p.add_argument(
        "--save-playback",
        type=Path,
        help="Save the returned audio for these authored test questions",
    )
    p.add_argument(
        "--neural-mic",
        action="store_true",
        help="Synthesize German test questions with the installed Piper voice (ROBO_PYTHON)",
    )
    p.add_argument(
        "--voice-regression",
        action="store_true",
        help="Exercise the reported voice switch and a long readout with the Mira reference",
    )
    p.add_argument(
        "--typed",
        action="store_true",
        help="Submit the exact wording through the browser text box to isolate output from microphone ASR",
    )
    args = p.parse_args()
    asyncio.run(
        run(
            args.url,
            args.recordings,
            args.save_playback,
            args.neural_mic,
            args.voice_regression,
            args.typed,
        )
    )
