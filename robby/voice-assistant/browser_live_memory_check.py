"""Live browser regression. Uses its own disposable profile and never touches a visitor's memory."""
import argparse
import asyncio
import json
import secrets
from playwright.async_api import async_playwright


async def run(url, engine):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=[
            "--no-sandbox","--autoplay-policy=no-user-gesture-required",
            "--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream"])
        page = await browser.new_page(viewport={"width":390 if engine=="gemini" else 1280,"height":850})
        page.set_default_timeout(12000)
        changes, errors, sockets = [], [], []
        def watch(ws):
            sockets.append(ws)
            def receive(data):
                if isinstance(data,str):
                    record=json.loads(data)
                    changes.append((len(sockets),record))
            ws.on("framereceived",receive)
        page.on("websocket",watch)
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("dialog",lambda dialog: asyncio.create_task(dialog.accept()))
        async def event(since,kind,timeout=40):
            for _ in range(timeout*10):
                for _,data in changes[since:]:
                    if data.get("type")==kind:return data
                    if data.get("type")=="error":raise AssertionError(data["text"])
                await asyncio.sleep(.1)
            raise AssertionError((kind,[d.get("type") for _,d in changes[since:]][-10:]))
        async def send(text):
            await page.fill("#message",text)
            await page.press("#message","Enter")
        async def counts():
            return await page.evaluate("""async()=>await (await fetch('/desk-robot/api/memory',{method:'POST',
              headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'status',capability:localStorage.getItem('robby.memoryCapability')})})).json()""")
        try:
            assert (await page.goto(url)).ok
            await page.wait_for_function("window.robo")
            await page.evaluate("(key)=>localStorage.setItem('robby.memoryCapability',key)",secrets.token_hex(32))
            await page.click("#memory-link")
            assert await page.locator("#memory-enabled").is_checked()
            assert await page.evaluate("!robo.ws && !robo.stream && document.querySelector('#memory-settings').open")
            await page.click("#classic-settings summary")
            iframe=page.frame_locator("#settings-host iframe")
            for value in await page.locator("#settings-category option").evaluate_all("(opts)=>opts.map(o=>o.value)"):
                await page.select_option("#settings-category",value)
                target=('#'+value) if not value.startswith('.') else value
                await iframe.locator("#settings-slot > "+target).wait_for(state="visible")
            child=await (await page.locator("#settings-host iframe").element_handle()).content_frame()
            assert await child.evaluate("!robo.stream && !robo.ws && !robotFace.cameraControls.active")
            await page.click("#classic-settings summary")
            await page.select_option("#live-model",engine)
            await send("Ich heiße Iris. Mein Lieblingsinstrument ist die Oboe. Bitte bestätige das kurz.")
            await event(0,"live_ready")
            await event(0,"turn_done")
            assert (await counts())["messages"]>0
            print(engine,"completed and persisted exchange",flush=True)
            for _ in range(90):
                if (await counts())["count"]>0:break
                await asyncio.sleep(.5)
            first=await counts()
            assert first["count"],(engine,"wiki extraction failed",first)
            await page.click("#memory-library summary")
            await page.wait_for_function("document.querySelector('#memory-entries article')")
            print(engine,"test wiki",await page.locator("#memory-entries").inner_text(),flush=True)
            n=len(changes)
            await page.click("#context-reset")
            await event(n,"live_ready")
            assert await page.locator("#turns li").count()==0
            assert await counts()=={"count":first["count"],"messages":0}
            assert await page.evaluate("!robo.stream")
            if engine=="haru":
                length=(await event(n,"context_usage"))["positions"]
                print(engine,"new native context positions",length,flush=True)
            n=len(changes)
            await send("Welches Instrument mag Iris laut deinem Gedächtnis?")
            await event(n,"turn_done")
            if engine=="haru":
                # A natural pause can precede the rest of the spoken answer.
                await page.wait_for_timeout(6500)
            assert any(d.get("type")=="memory_recall" and d.get("titles") for _,d in changes[n:]), "no entries retrieved"
            reply=''.join(d.get('text','') for _,d in changes[n:] if d.get('role')=='robby')
            print(engine,"test recall reply:",reply,flush=True)
            assert "oboe" in reply.casefold(), "model did not verbalize the retrieved test fact"
            n=len(changes)
            await page.uncheck("#memory-enabled")
            await event(n,"live_ready")
            before=await counts()
            n=len(changes)
            await send("Merke dir bitte den Namen Tulpenturm. Sag kurz okay.")
            await event(n,"turn_done")
            assert before==await counts()
            n=len(changes)
            await page.check("#memory-enabled")
            await event(n,"live_ready")
            n=len(changes)
            await page.click("#memory-reset")
            await event(n,"live_ready")
            assert await counts()=={"count":0,"messages":0}
            await page.click("#call")
            await page.wait_for_function("robo.stream && robo.stream.active")
            n=len(changes)
            await page.click("#context-reset")
            await event(n,"live_ready")
            assert await page.evaluate("robo.stream.active")
            await page.click("#call")
            assert await page.evaluate("!robo.stream && !robo.ws")
            assert not errors,errors
            assert page.url.split('#')[0]==url
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            print(engine,"browse, native restart, off/on, deletion and microphone-mode restoration passed",flush=True)
        finally:
            await browser.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("url");p.add_argument("engine",choices=["gemini","haru"])
    args=p.parse_args()
    asyncio.run(run(args.url,args.engine))
