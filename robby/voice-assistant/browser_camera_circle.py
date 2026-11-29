"""Test the camera scan through Chromium. --live sends 12 frames of your shareable Y4M fixture to Inkling."""
import argparse
import base64
import io
import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright


def panorama_frames(path):
    """Render twelve rectilinear views (65° horizontal FOV) of a supplied equirectangular image."""
    import numpy as np
    from PIL import Image
    im=Image.open(path).convert("RGB")
    im.thumbnail((4096,2048))
    pano=np.asarray(im)
    h,w=pano.shape[:2]
    assert abs(w/h-2)<0.02, "Expected a 2:1 equirectangular panorama"
    u,v=np.meshgrid((np.arange(640)+.5-320)/320, (.5*480-np.arange(480)-.5)/320)
    focal=np.tan(np.deg2rad(65/2))
    lon=np.arctan2(u*focal,1)
    lat=np.arctan2(v*focal,np.hypot(u*focal,1))
    rows=np.clip(((.5-lat/np.pi)*h).astype(int),0,h-1)
    encoded=[]
    for angle in range(0,360,30):
        cols=(((lon+np.deg2rad(angle))/(2*np.pi)+.5)*w).astype(int)%w
        out=io.BytesIO()
        Image.fromarray(pano[rows,cols]).save(out,format="JPEG",quality=88)
        encoded.append(base64.b64encode(out.getvalue()).decode("ascii"))
    return encoded


async def run(url, video, live, panorama):
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=os.getenv("CHROME", "/usr/bin/google-chrome"),
            args=["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                  *([] if panorama else ["--use-file-for-fake-video-capture="+str(video.resolve())])])
        try:
            ctx = await browser.new_context(**p.devices["Pixel 5"], accept_downloads=True)
            if panorama:
                images=json.dumps(panorama_frames(video))
                await ctx.add_init_script("""if(location.pathname==='/camera-captions/'){
                    const data="""+images+""";
                    const canvas=document.createElement('canvas');canvas.width=640;canvas.height=480;
                    const g=canvas.getContext('2d'), images=data.map(b=>{
                      const im=new Image();im.src='data:image/jpeg;base64,'+b;return im;
                    });
                    let current=0;
                    window.showRoomSector=async i=>{current=i;await images[i].decode();g.drawImage(images[i],0,0);};
                    navigator.mediaDevices.getUserMedia=async()=>{
                      await window.showRoomSector(0);
                      setInterval(()=>g.drawImage(images[current],0,0),60);
                      return canvas.captureStream(15);
                    };
                }""")
            page = await ctx.new_page()
            errors, posted = [], []
            page.on("pageerror", lambda err: errors.append(getattr(err,"stack",str(err))))
            page.on("request", lambda req: posted.append(req.url) if "/camera-captions/analyze?" in req.url else None)
            # Keep the chat client idle when checking the handoff.
            await page.add_init_script("""localStorage.setItem('robby.browserBuddyVersion','1');
                localStorage.setItem('robby.autoStartDefaultVersion','1');localStorage.setItem('robby.autoStart','false');
                localStorage.setItem('robby.cameraAutoVersion','3');localStorage.setItem('robby.cameraAuto','false');""")
            if not live:
                attempt = 0
                async def substitute(route):
                    nonlocal attempt
                    attempt += 1
                    if attempt == 2:
                        await route.fulfill(status=429,content_type="application/json",body='{"error":"Fixture rate limit"}')
                    else:
                        body = {"scene":"Testansicht","model":"test","objects":[{"name":"Testmarke","caption":"Test","box":[400,400,600,600],"distance_m":2}]}
                        await route.fulfill(content_type="application/json", body=json.dumps(body))
                await page.route("**/camera-captions/analyze?*", substitute)
            root=url.rstrip("/")
            await page.goto(root+"/camera-captions/#circle-scan")
            await page.wait_for_function("document.querySelector('#preview').readyState>=2")
            assert await page.locator("#circle-start").is_visible()
            await page.click("#circle-start")
            await page.wait_for_function("document.querySelector('#circle-status').textContent.includes('Hold still')")
            async def orient(deg,pitch=90):
                await page.evaluate("""([deg,pitch])=>window.dispatchEvent(new DeviceOrientationEvent('deviceorientationabsolute',
                    {absolute:true,alpha:(360-deg)%360,beta:pitch,gamma:0}))""",[deg,pitch])
            await orient(0,0)
            assert not await page.locator("#circle-sectors .taken").count()
            angles=[0,30,60,30,0,30,60,90,120,150,180,210,240,270,300,330]
            seen=set()
            for angle in angles:
                seen.add(angle)
                if panorama:
                    await page.evaluate("i=>showRoomSector(i)",angle//30)
                    await page.wait_for_timeout(180)
                for _ in range(30):
                    await orient(angle)
                    if await page.locator("#circle-sectors .taken").count()==len(seen):
                        break
                    await page.wait_for_timeout(80)
                assert await page.locator("#circle-sectors .taken").count()==len(seen), (angle,await page.inner_text("#circle-status"))
            assert not posted, posted
            await orient(0)
            await page.wait_for_function("document.querySelector('#circle-status').textContent.includes('Scan saved')",timeout=260000)
            assert len(posted)==12 and all("model=inkling" in path for path in posted)
            if not live:
                assert "11 / 12" in await page.inner_text("#circle-coverage")
                await page.reload()
                await page.locator("#circle-retry").click()
                await page.wait_for_function("document.querySelector('#circle-coverage').textContent==='12 / 12 views analyzed'")
                assert len(posted)==13
            if live and await page.locator("#circle-retry").is_visible():
                print("Retrying unfinished provider views:", await page.inner_text("#circle-coverage"),flush=True)
                await page.click("#circle-retry")
                await page.wait_for_function("!document.querySelector('#circle-start').disabled",timeout=160000)
            assert "12 / 12" in await page.inner_text("#circle-coverage"), await page.locator("#circle-views").text_content()
            assert await page.locator("#circle-views figure").count()==12
            assert await page.locator("#circle-views .survey-box").count()>0
            async with page.expect_download() as downloaded:
                await page.click("#circle-json")
            file=await (await downloaded.value).path()
            data=json.loads(Path(file).read_text())
            assert len(data["views"])==12 and data["cells"] and data["voxel_edge_m"]==0.25
            assert all(v["scene"] and v["pose_source"] for v in data["views"])
            if live:
                assert all(v.get("spatial",{}).get("status")=="ready" for v in data["views"])
                assert any(o.get("distance_source")=="metric_depth" for v in data["views"] for o in v["objects"])
            if panorama and live:
                different={v["scene"] for v in data["views"]}
                assert len(different)>6,"Expected distinct captions from the different panorama views"
                print(json.dumps([{"angle":round(v["bearing"]),"objects":[o["name"] for o in v["objects"][:3]]} for v in data["views"]],ensure_ascii=False),flush=True)
            assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            if not live:
                await page.locator("#circle-plan").evaluate("""el=>{
                    const r=el.getBoundingClientRect();
                    // Testmarks at 0° and two metres sit on the centre line ahead.
                    el.dispatchEvent(new MouseEvent('click',{clientX:r.left+r.width/2,clientY:r.top+r.height*(200-174/1.14)/400}));
                }""")
                assert "Testmarke" in await page.inner_text("#circle-point")
            print(json.dumps({"live_inkling":live,"views":len(data["views"]),"cells":len(data["cells"]),
                "without_depth":len(data["unlocated"]),"example_objects":[o["name"] for o in data["views"][0]["objects"]],
                "requests":len(posted)},ensure_ascii=False),flush=True)
            await page.reload()
            await page.locator("#circle-ask").click()
            await page.wait_for_url("**/desk-robot/#room-scan",wait_until="load")
            assert "360°" in await page.input_value("#message")
            # The desk view starts its expression catalogue asynchronously. Let it finish before navigating away.
            await page.evaluate("import('/static/emotions.js').then(()=>true)")
            await page.goto(root+"/camera-captions/#circle-scan")
            await page.click("#circle-manual")
            await page.click("#circle-next")
            await page.wait_for_function("document.querySelectorAll('#circle-sectors .taken').length===1")
            await page.click("#circle-cancel")
            assert "12 / 12" in await page.inner_text("#circle-coverage")
            if not live:
                await page.click("#circle-manual")
                for i in range(12):
                    await page.click("#circle-next")
                    await page.wait_for_function("n=>document.querySelectorAll('#circle-sectors .taken').length===n",arg=i+1)
                assert len(posted)==13
                await page.click("#circle-next")
                await page.wait_for_function("document.querySelector('#circle-status').textContent.includes('Scan saved')")
                assert len(posted)==25
            await page.click("#circle-forget")
            await page.reload()
            await page.wait_for_function("!document.querySelector('#circle-start').disabled")
            assert await page.locator("#circle-results").is_hidden()
            assert not errors,errors
        finally:
            await browser.close()


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("video",type=Path,help="Shareable Y4M fake camera recording")
    args.add_argument("--url",default="http://127.0.0.1:8793")
    args.add_argument("--live",action="store_true")
    args.add_argument("--panorama",action="store_true",help="Use a 2:1 room panorama instead of a Y4M recording (Pillow and NumPy)")
    opts=args.parse_args()
    asyncio.run(run(opts.url,opts.video,opts.live,opts.panorama))
