"""Exercise the actual mobile page with Chrome's WAV-backed microphone."""
import argparse, asyncio
from pathlib import Path
from playwright.async_api import async_playwright

async def main(url,wav):
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox',
            '--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',
            '--use-file-for-fake-audio-capture='+str(Path(wav).resolve()),'--autoplay-policy=no-user-gesture-required'])
        ctx=await browser.new_context(viewport={'width':393,'height':820},permissions=['microphone'])
        await ctx.add_init_script('''window.tracks=[];window.report={sent:0,pcm:0,ready:0,done:0,ended:0,actions:[]};
        const original=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia=async req=>{const s=await original(req);tracks.push(...s.getTracks());return s;};
        const Native=WebSocket;window.WebSocket=class extends Native{
        constructor(...args){super(...args);this.addEventListener('message',e=>{
          if(typeof e.data!=='string'){report.pcm++;return;}const m=JSON.parse(e.data);
          if(m.type==='live_ready')report.ready++;if(m.type==='turn_done')report.done++;
          if(m.type==='action')report.actions.push(...m.steps.map(s=>s.kind));
        });this.addEventListener('close',()=>report.ended++);}
        send(x){if(typeof x!=='string')report.sent++;return super.send(x);}
        };''')
        page=await ctx.new_page();errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(url);await page.locator('#speak:enabled').wait_for()
        async def until(expression,timeout=30000):
            async with asyncio.timeout(timeout/1000):
                while not await page.evaluate(expression):await asyncio.sleep(.1)
        assert await page.evaluate('tracks.length===0')
        await page.locator('#settings').click()
        await page.locator('#memory').uncheck()
        await page.locator('#save').click();await page.locator('#sheet').wait_for(state='hidden')
        b=await page.locator('#speak').bounding_box();await page.mouse.move(b['x']+20,b['y']+12);await page.mouse.down()
        await page.wait_for_timeout(1500)
        print('Capture start:',await page.evaluate("({status:document.querySelector('#statusText').textContent,permission:tracks.map(t=>t.readyState),report})"), errors, flush=True)
        await until("tracks.some(t=>t.readyState==='live') && report.ready===1")
        await page.wait_for_timeout(4900)
        assert await page.evaluate('report.sent===0')
        await page.mouse.up()
        await until("tracks.every(t=>t.readyState==='ended')", timeout=2000)
        await until('report.done>=1 && report.pcm>0',timeout=45000)
        print('Push-to-talk:',await page.evaluate('report'))
        await page.locator('#settings').click();await page.locator('input[value=live]').check();await page.locator('#save').click();await page.locator('#sheet').wait_for(state='hidden')
        await page.locator('#speak').click();await until("report.ready===2 && tracks.some(t=>t.readyState==='live')")
        await page.locator('#speak').click()
        await until("tracks.every(t=>t.readyState==='ended') && report.ended>=2")
        print('Live start/stop:',await page.locator('#statusText').text_content())
        assert not errors,errors
        await browser.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('wav');p.add_argument('--url',default='http://127.0.0.1:8793/desk-robot/mobile/')
    args=p.parse_args();asyncio.run(main(args.url,args.wav))
