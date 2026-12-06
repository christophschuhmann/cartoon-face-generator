"""Public UI smoke test. --provider-reply also sends one real OpenRouter request."""

import argparse
import asyncio
from urllib.parse import urljoin

from playwright.async_api import async_playwright


async def run(url, provider_reply):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=[
                "--no-sandbox",
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
            ],
        )
        try:
            for width, chosen in ((390, "qwen"), (1280, "inkling")):
                page = await browser.new_page(viewport={"width": width, "height": 820})
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                try:
                    assert (await page.goto(url)).ok
                    await page.wait_for_function(
                        "window.robo && !document.querySelector('#call').disabled"
                    )
                    assert await page.input_value("#live-model") == "gemini"
                    await page.click("#lfm-open")
                    await page.wait_for_function(
                        "document.querySelector('dialog').open && /ready/i.test(document.querySelector('#lfm-status').textContent)"
                    )
                    assert not await page.evaluate("Boolean(robo.stream)")
                    await page.click("#lfm-close")
                    assert await page.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth"
                    )
                    for path in (
                        "/camera-captions/",
                        "/audio-decision/",
                        "/expressions/",
                        "/speaker-training/",
                    ):
                        assert (await page.request.get(urljoin(url, path))).ok, path
                    await page.click("#classic-options summary")
                    await page.select_option("#classic-model", chosen)
                    provider = "auto" if chosen == "inkling" else "nebius/fp4"
                    if chosen == "qwen":
                        await page.select_option("#classic-provider", provider)
                    await page.click("#open-classic")
                    assert page.url == url
                    await page.wait_for_selector("#classic-host iframe")
                    embedded = page.frame_locator("#classic-host iframe")
                    await embedded.locator("#llm-model").wait_for()
                    child = await (await page.locator("#classic-host iframe").element_handle()).content_frame()
                    await child.wait_for_function(
                        "v=>window.robotFace?.llmControls?.catalog && document.querySelector('#llm-model').value===v", arg=chosen
                    )
                    assert await embedded.locator("#llm-provider").input_value() == provider
                    if chosen == "inkling" and provider_reply:
                        await child.evaluate("window.robo.start(false)")
                        await child.wait_for_function("robotFace.llmControls.current?.model==='inkling'")
                        await embedded.locator("#message").fill("Wie viel ist drei plus vier? Antworte nur mit der Zahl.")
                        await embedded.locator("#message").press("Enter")
                        await child.wait_for_function("robo.metrics.reply_chunks>0 && /7|sieben/i.test(document.querySelector('#recent-robby').textContent)", timeout=60000)
                    assert not errors, errors
                    print(width, chosen, provider, "passed", flush=True)
                finally:
                    await page.close()
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--provider-reply", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.url, args.provider_reply))
