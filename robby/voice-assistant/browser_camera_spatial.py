"""Exercise real uploads, local overlays, the downloadable JPEG and persistence. Supply shareable photos."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright


async def run(url, images, output):
    output.mkdir(parents=True,exist_ok=True)
    async with async_playwright() as p:
        browser=await p.chromium.launch(executable_path=os.getenv("CHROME","/usr/bin/google-chrome"),args=["--no-sandbox"])
        try:
            ctx=await browser.new_context(**p.devices["Pixel 5"],accept_downloads=True)
            await ctx.add_init_script("sessionStorage.setItem('robby.cameraCaptionPreview','off')")
            page=await ctx.new_page();errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            await page.goto(url.rstrip("/")+"/camera-captions/")
            n_metric=0
            for file in images:
                async with page.expect_response(lambda r:"/camera-captions/analyze?" in r.url,timeout=100000) as response:
                    await page.set_input_files("#upload",str(file))
                resp=await response.value;res=await resp.json()
                assert resp.ok and res["spatial"]["status"]=="ready",(resp.status,res.get("error"),res.get("spatial"))
                card=page.locator("#gallery .card").first
                await card.locator(".download").wait_for(state="visible")
                assert await card.locator("canvas.spatial-overlay").count()==1
                assert await card.locator(".spatial-notes").is_visible()
                assert all(o["distance_source"] in ("caption","unknown","metric_depth") for o in res["objects"])
                n_metric+=sum(o["distance_source"]=="metric_depth" for o in res["objects"])
                async with page.expect_download() as event:
                    await card.locator(".download").click()
                await (await event.value).save_as(output/(file.stem+"-full.jpg"))
                (output/(file.stem+".json")).write_text(json.dumps(res,ensure_ascii=False))
                with Image.open(output/(file.stem+"-full.jpg")) as im:
                    height=round(im.width*res["spatial"]["height"]/res["spatial"]["width"])
                    im.crop((0,0,im.width,height)).save(output/(file.stem+"-overlay.jpg"),quality=88)
                print(file.stem, res["spatial"]["device"],round(res["spatial"]["local_ms"]),await card.locator(".spatial-notes").inner_text(),flush=True)
            assert n_metric>0
            await page.reload()
            await page.locator(".card .spatial-overlay").first.wait_for()
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors,errors
        finally:
            await browser.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos",nargs="+",type=Path);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--url",default="http://127.0.0.1:8793");a=parser.parse_args()
    asyncio.run(run(a.url,a.photos,a.output))
