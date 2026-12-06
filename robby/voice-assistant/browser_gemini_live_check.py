"""Public end-to-end Gemini test. Uses synthetic sound through a real browser worklet."""
import argparse
import asyncio
import base64
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import time

from playwright.async_api import async_playwright

FIXTURES = Path(__file__).resolve().parents[1] / 'buddy-test'
WIRE_MIC = """navigator.mediaDevices.getUserMedia=async constraints=>{if(!constraints.audio)throw new DOMException('No test camera','NotAllowedError');const dest=robo.ctx.createMediaStreamDestination();window.testMic=dest;return dest.stream};
window.inject=async function(data){const raw=Uint8Array.from(atob(data),c=>c.charCodeAt(0)),x=new Float32Array(raw.buffer),ctx=robo.ctx,b=ctx.createBuffer(1,x.length+12000,16000);b.getChannelData(0).set(x);const s=ctx.createBufferSource();s.buffer=b;s.connect(testMic);await new Promise(r=>{s.onended=r;s.start()});s.disconnect()};"""


async def main(url, mode, backend):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for tag, text in [('spin','Robby, bitte dreh dich einmal im Kreis.'),('flip','Mach bitte einen Salto.'),
                          ('news','Lies mir bitte die erste aktuelle Schlagzeile der Tagesschau vor.'),('anger','Robby, guck mal richtig böse.'),('sadness','Schau mal traurig.'),('surprise','Schau mal überrascht.'),('math','Hallo Robby. Wie viel ist zwei plus zwei?')]:
            subprocess.run(['espeak-ng','-v','de','-s','155','-w',str(root/f'{tag}.wav'),text],check=True)
        async with async_playwright() as p:
            browser = await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
            page = await browser.new_page(viewport={'width':1024,'height':800})
            await page.add_init_script(WIRE_MIC)
            events, errors, audio = [], [], bytearray()
            def record(frame):
                if isinstance(frame,str):
                    event=json.loads(frame)
                    events.append(event)
                elif mode=='question':
                    audio.extend(frame[4:])
            page.on('websocket',lambda ws:ws.on('framereceived',record))
            page.on('pageerror',lambda e:errors.append(str(e)))
            async def inject(name):
                if name=='bell':
                    src=['-f','lavfi','-i','aevalsrc=0.28*sin(2*PI*784*t)*exp(-4*mod(t\\,0.56))+0.18*sin(2*PI*1046*t)*exp(-5*mod(t\\,0.56)):d=2.2']
                else:
                    path = (root if (root/f'{name}.wav').exists() else FIXTURES)/f'{name}.wav'
                    custom=Path(os.environ.get('ROBBY_TEST_SPEECH_DIR',str(root)))/(name+'.wav')
                    src=['-i',str(custom if custom.exists() else path)]
                raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error',*src,'-ar','16000','-ac','1','-f','f32le','pipe:1'])
                await page.evaluate('data=>inject(data)',base64.b64encode(raw).decode())
            async def event_from(index,kind,timeout=22):
                end=time.monotonic()+timeout
                while time.monotonic()<end:
                    for m in events[index:]:
                        if m['type']==kind:return m
                    await asyncio.sleep(.15)
                raise AssertionError(f'No {kind}: {events[index:][-10:]}')
            try:
                assert (await page.goto(url)).ok
                await page.wait_for_function('window.robo && !document.querySelector("#call").disabled')
                assert await page.locator('#live-model').input_value() in ('inkling','gemini')
                await page.locator('#live-model').select_option(backend)
                await page.locator('#buddy-mode').set_checked(mode=='buddy')
                if mode=='buddy': await page.select_option('#wake-language','en')
                await page.click('#call')
                await event_from(0,'live_ready')
                if mode=='buddy':
                    await page.wait_for_function("document.querySelector('#lamp').dataset.state==='waiting'")
                    await page.wait_for_timeout(1700)
                    assert await page.evaluate('robo.sentMicSamples')==0
                    await inject('hey')
                    await page.wait_for_function("document.querySelector('#lamp').dataset.state==='recording'")
                    await inject('flip');await inject('stop')
                    await page.wait_for_function("document.querySelector('#status').textContent.includes('Verworfen')")
                    assert await page.evaluate('robo.sentMicSamples')==0
                    await inject('hey')
                    await page.wait_for_function("document.querySelector('#lamp').dataset.state==='recording'")
                else:
                    await page.wait_for_function('robo.sentMicSamples>12000',timeout=8000)
                    if mode=='ambient':
                        await inject('bell')
                        await event_from(0,'turn_done',22)
                        assert await page.evaluate('robo.metrics.chunks')>0
                        assert not errors,errors
                        print('ambient output:', ''.join(m['text'] for m in events if m['type']=='transcript' and m['role']=='robby'),flush=True)
                        return
                if mode=='question':
                    await inject('math')
                    if backend=='haru':
                        await event_from(0,'user_turn',25)
                    deadline=time.monotonic()+15
                    while time.monotonic()<deadline:
                        words=''.join(e['text'] for e in events if e['type']=='transcript' and e['role']=='robby')
                        if re.search(r'\b(?:vier|4)\b',words,re.I) and await page.evaluate('robo.metrics.reply_chunks>0'):
                            print('Spoken question; audio received and model said',words,flush=True)
                            break
                        await asyncio.sleep(.2)
                    else:
                        if backend!='haru' or not words.strip() or not await page.evaluate('robo.metrics.reply_chunks>0'):
                            raise AssertionError(f'No matching answer. Input: {[e.get("text") for e in events if e["type"]=="user_turn"]}. Reply: '+words)
                        print('Native speech did not contain the expected number:',words,flush=True)
                    if os.environ.get('ROBBY_TEST_PCM_OUTPUT'):
                        await page.wait_for_timeout(3000)
                        Path(os.environ['ROBBY_TEST_PCM_OUTPUT']).write_bytes(audio)
                    if backend=='haru':
                        labels=await page.locator('#turns li strong').all_text_contents()
                        assert set(labels)=={'Du','Robby'},labels
                        assert all(e['type']!='text_answer' for e in events)
                        print('Browser labels:',labels,'; only native reply audio and captions received.',flush=True)
                        mark=len(events)
                        old=await page.evaluate('robo.ws.url')
                        await page.locator('#live-model').select_option('gemini')
                        await event_from(mark,'live_ready',25)
                        new=await page.evaluate('robo.ws.url')
                        assert '/haru/ws' in old and '/gemini/ws' in new,(old,new)
                        await page.wait_for_function('robo.sentMicSamples>12000')
                        print('Switched the running microphone session from Haru to Gemini.',flush=True)
                    assert not errors,errors
                    return
                if mode=='emotions':
                    for slug in ['anger','sadness','surprise']:
                        mark=len(events)
                        await inject(slug)
                        m=await event_from(mark,'action',28)
                        assert m['steps'][0].get('emotion')==slug,m
                        await page.wait_for_function('slug=>robotFace.rig.snapshot().expression===slug',arg=slug,timeout=9000)
                        await page.wait_for_timeout(4800)
                        print(backend,slug,'visible; audio chunks', await page.evaluate('robo.metrics.chunks'),flush=True)
                    words=''.join(e['text'] for e in events if e['type']=='transcript' and e['role']=='robby').strip()
                    assert words and await page.evaluate('robo.metrics.reply_chunks>0'),events[-10:]
                    print(backend,'simultaneous output text:',words[:150],flush=True)
                    assert not errors,errors
                    return
                for req in (['flip'] if mode=='buddy' else ['spin','news']):
                    mark=len(events)
                    await page.evaluate("""()=>{window.peak=0;clearInterval(window.probeTimer);window.probeTimer=setInterval(()=>{const s=robotFace.rig.snapshot();window.peak=Math.max(window.peak,Math.abs(s.bodySpin||0),Math.abs(s.bodyFlip||0))},30)}""")
                    await inject(req)
                    if mode=='buddy':
                        assert await page.evaluate('robo.sentMicSamples')==0
                        await inject('go')
                    m=await event_from(mark,'lookup' if req=='news' else 'action')
                    if req=='news': assert m['name']=='search_news' and m['sources']
                    else: assert m['steps'][0]['kind']==('spin' if req=='spin' else 'somersault')
                    if backend=='haru' and mode=='open':
                        # Duplex speech can continue across a request boundary.
                        await page.wait_for_function('robo.metrics.reply_chunks>0',timeout=18000)
                        assert all(e['type']!='text_answer' for e in events[mark:])
                    else:
                        await event_from(mark,'turn_done')
                        await page.wait_for_function('robo.metrics.chunks>0 && !robo.sources.length',timeout=65000)
                    if req!='news':
                        await page.wait_for_function('window.peak>60',timeout=8000)
                    print(req, json.dumps({'tool':m.get('name') or m['steps'][0]['kind'],'sources':len(m.get('sources',[])),
                          'peak_degrees':round(await page.evaluate('peak')),'audio_chunks':await page.evaluate('robo.metrics.chunks'),
                          'reply':''.join(e['text'] for e in events[mark:] if e['type']=='transcript' and e['role']=='robby')[:150]},ensure_ascii=False),flush=True)
                await page.click('#call')
                assert await page.evaluate('!robo.stream && !robo.ws')
                assert not errors,errors
            finally:
                await browser.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('url');parser.add_argument('mode',choices=['open','buddy','ambient','emotions','question'])
    parser.add_argument('--backend',choices=['gemini','haru'],default='gemini')
    opts=parser.parse_args()
    asyncio.run(main(opts.url,opts.mode,opts.backend))
