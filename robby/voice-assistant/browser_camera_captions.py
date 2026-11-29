"""Playwright smoke test with one operator-supplied, shareable fixture (sent to both OpenRouter models)."""
import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright


async def run(url, fixture, work):
    video = work / "fixture.y4m"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "5", "-i", str(fixture),
                    "-t", "1", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-f", "yuv4mpegpipe", str(video)], check=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=os.getenv("CHROME", "/usr/bin/google-chrome"),
            args=["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                  "--use-file-for-fake-video-capture=" + str(video)])
        try:
            context = await browser.new_context(**p.devices["Pixel 5"], accept_downloads=True)
            page = await context.new_page()
            errors, requests = [], []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("request", lambda req: requests.append(req.method) if "/camera-captions/analyze" in req.url else None)
            # Check the actual navigation from Robby without occupying the speech service.
            await page.add_init_script("""localStorage.setItem('robby.browserBuddyVersion','1');
                localStorage.setItem('robby.autoStartDefaultVersion','1');localStorage.setItem('robby.autoStart','false');
                localStorage.setItem('robby.cameraAutoVersion','3');localStorage.setItem('robby.cameraAuto','false');""")
            await page.goto(url.rstrip("/") + "/desk-robot/")
            entry = page.locator('a[href="/camera-captions/"]')
            assert await entry.is_visible()
            await entry.click()
            await page.wait_for_url("**/camera-captions/")
            assert await page.locator("#model").input_value() == "inkling"
            assert not requests
            await page.wait_for_function("document.querySelector('#preview').readyState >= 2")
            assert not requests
            await page.click("#flip")
            await page.wait_for_function("document.querySelector('#preview').readyState >= 2 && !document.querySelector('#primary').disabled")
            for i, (model, method) in enumerate([("qwen","camera"), ("inkling","photo")], 1):
                await page.select_option("#model", model)
                async with page.expect_response(lambda r: "/camera-captions/analyze" in r.url, timeout=90000) as event:
                    if method == "camera":
                        await page.click("#primary")
                    else:
                        await page.set_input_files("#upload", str(fixture))
                response = await event.value
                result = await response.json()
                assert response.ok, (response.status, result.get("error"))
                card = page.locator(".card").first
                await card.locator(".download").wait_for(state="visible", timeout=15000)
                assert await page.locator(".card").count() == i
                assert await card.locator(".scene").inner_text() == result["scene"]
                n = len(result["objects"])
                assert n and await card.locator(".box").count() == await card.locator(".object-row").count() == n
                await card.locator(".object-row").first.click()
                assert result["objects"][0]["caption"] in await card.locator(".callout").inner_text()
                for obj in result["objects"]:
                    assert "distance_m" in obj
                await card.locator("summary").click()
                assert result["objects"][0]["name"] in await card.locator("pre").inner_text()
                async with page.expect_download() as downloading:
                    await card.locator(".download").click()
                download = await downloading.value
                await download.save_as(work / (model + ".jpg"))
                with Image.open(work / (model + ".jpg")) as img:
                    width, height = await card.locator(".still").evaluate("i=>[i.naturalWidth,i.naturalHeight]")
                    assert img.format == "JPEG" and img.height > img.width * height / width
                print(json.dumps({"model":model, "provider":result["provider"], "ms":result["elapsed_ms"],
                                  "objects": [o["name"] for o in result["objects"]]},ensure_ascii=False),flush=True)
            assert len(requests) == 2
            await page.click("#off")
            assert await page.evaluate("document.querySelector('#preview').srcObject === null")
            await page.reload()
            await page.wait_for_function("document.querySelectorAll('.card').length===2")
            assert "Inkling" in await page.locator(".card .model-name").first.inner_text()
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            await page.locator(".card .remove").first.click()
            await page.reload()
            await page.wait_for_function("document.querySelectorAll('.card .download:not([hidden])').length===1")
            await page.set_viewport_size({"width":1400,"height":950})
            await page.screenshot(path=str(work / "desktop.png"))
            # Exercise recovery deterministically after the two real provider calls.
            # Keep the same fixture and model. Replay its actual response on retry.
            await page.route("**/camera-captions/analyze?*", lambda route: route.fulfill(
                status=502, content_type="application/json", body=json.dumps({"error":"Test provider unavailable"})))
            await page.set_input_files("#upload", str(fixture))
            failed = page.locator(".card").first
            await failed.locator(".retry").wait_for(state="visible")
            assert "Test provider unavailable" in await failed.locator(".progress").inner_text()
            await page.unroute("**/camera-captions/analyze?*")
            await page.route("**/camera-captions/analyze?*", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps(result)))
            await failed.locator(".retry").click()
            await failed.locator(".download").wait_for(state="visible")
            assert await page.locator(".card").count() == 2
            assert not errors, errors
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8793")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = args.output or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        asyncio.run(run(args.url, args.image, work))
