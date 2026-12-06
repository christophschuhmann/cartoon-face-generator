"""Inject real speech through Chrome's capture worklet during live Inkling/Humaneness playback."""
import argparse
import asyncio
import os
import subprocess
import tempfile
from urllib.parse import urljoin
from pathlib import Path

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC, FIXTURES
from browser_haru_content_check import speech


async def run(url, cases):
    with tempfile.TemporaryDirectory() as work:
        phrases={'stop':'Stopp!', 'wait':'Warte bitte!', 'takeover':'Wie viel ist sieben plus zwei?',
                 'address':'Stopp Robby, stopp!', 'combined':'Stopp! Wie viel ist sieben plus zwei?', 'enough':'Danke, das reicht.'}
        samples={name:speech(words,Path(work),neural=True) for name,words in phrases.items()
                 if name in cases or name=='takeover' and 'buddy-takeover' in cases}
        if 'female-stop' in cases:
            clip=Path(work)/'female-stop.wav'
            subprocess.run(['espeak-ng','-v','de+f3','-s','150','-w',str(clip),'Stopp!'],check=True)
            samples['female-stop']=speech('',Path(work),clip)
        fixtures=Path(os.environ.get('BUDDY_FIXTURES',FIXTURES))
        for key,file in [('buddy','stop'),('hey','hey'),('go','go')]:
            if key=='buddy' and 'buddy' in cases or key!='buddy' and 'buddy-takeover' in cases:
                samples[key]=speech('',Path(work),fixtures/(file+'.wav'))
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
        status=await pw.request.new_context()
        try:
            for _ in range(60):
                response=await status.get(urljoin(url,'/api/state'))
                if response.ok and (await response.json()).get('ready'):break
                await asyncio.sleep(.5)
            else:raise RuntimeError('Voice backend did not become ready')
        finally:await status.dispose()
        failed=[]
        for case in cases:
            is_buddy=case.startswith('buddy')
            ctx=await browser.new_context()
            page=await ctx.new_page()
            await page.add_init_script(WIRE_MIC+"localStorage.setItem('robby.memorySettings', JSON.stringify({enabled:false}));")
            try:
                await page.goto(url)
                await page.wait_for_function('window.robo')
                await page.evaluate("""() => {window.events=[];const m=robo.on.message;
                  robo.on.message=e=>{if(['ready','reply_cancelled','barge','asr_preview','stop_command','endpoint','speaker_focus','turn_done','error','reply','buddy_wake','asr_sentence'].includes(e.type))
                    events.push({t:performance.now(),type:e.type,by:e.source??e.reason,text:e.transcript??e.text??e.command_hint,barged:e.barged,id:e.reply_id});m(e);}}""")
                await page.locator('#buddy-mode').set_checked(is_buddy)
                if is_buddy: await page.select_option('#wake-language','en')
                await page.click('#call')
                await page.wait_for_function("events.some(e=>e.type==='ready')")
                if is_buddy:await page.wait_for_function("document.querySelector('#lamp').dataset.state==='waiting'")
                if is_buddy and os.environ.get('ROBBY_TEST_MIC_DIR'):
                    await page.evaluate("""()=>{window.fixturePCM=[];const ws=robo.ws,send=ws.send.bind(ws);
                        ws.send=data=>{if(data==='buddy:browser:begin')fixturePCM=[];
                        if(data instanceof ArrayBuffer)fixturePCM.push(...new Int16Array(data,8));send(data);}}""")
                await page.fill('#message','Erzähl bitte ausführlich in acht Sätzen, wie eine Dampflokomotive funktioniert.')
                await page.locator('#typing button').click()
                if case=='planning':
                    await page.locator('#interrupt:enabled').wait_for(timeout=10000)
                    assert not await page.evaluate('robo.metrics.reply_chunks')
                    await page.click('#interrupt')
                    await page.wait_for_function("events.some(e=>e.type==='turn_done'&&e.barged)")
                    await page.wait_for_timeout(1750)
                    assert not await page.evaluate('robo.metrics.reply_chunks')
                    print('planning PASS',flush=True)
                    continue
                await page.wait_for_function("robo.clock?.position()?.sample>9000",timeout=60000)
                await page.evaluate("""()=>{window.rid=robo.clock.position().id;window.leak=robo.ctx.createGain();leak.gain.value=0.07;
                    window.delay=robo.ctx.createDelay();delay.delayTime.value=.07;robo.output.connect(delay);delay.connect(leak);leak.connect(testMic)}""")
                await page.wait_for_timeout(1500)
                assert not await page.evaluate("events.some(e=>e.type==='barge')")
                if case in ('echo','buddy-echo'):
                    positions=await page.evaluate("""async()=>{const samples=[];
                        for(let i=0;i<32;i++){const p=robo.clock.position();
                            if(p?.id===rid)samples.push(p.sample);
                            await new Promise(resolve=>setTimeout(resolve,160));}
                        return samples}""")
                    assert not await page.evaluate("events.some(e=>e.type==='barge'||e.type==='endpoint')")
                    assert len(positions)>=12 and max(positions)-min(positions)>=24000
                    print(case,'PASS',flush=True)
                    continue
                if case=='button':
                    await page.evaluate('window.started=performance.now()');await page.click('#interrupt')
                else:
                    await page.evaluate('async data=>{window.started=performance.now();await inject(data)}',samples['hey' if case=='buddy-takeover' else case])
                await page.wait_for_function("events.some(e=>e.type==='turn_done'&&e.barged)",timeout=7000)
                assert not await page.evaluate('robo.sources.some(s=>s.roboId===rid)')
                ms=await page.evaluate("Math.round(events.find(e=>e.type==='barge').t-started)")
                if is_buddy:assert await page.evaluate('robo.sentMicSamples===0')
                if case=='buddy-takeover':
                    await page.evaluate('data=>inject(data)',samples['takeover'])
                    await page.evaluate('data=>inject(data)',samples['go'])
                if case in ('takeover','combined','buddy-takeover'):
                    await page.wait_for_function("events.some(e=>e.type==='endpoint'&&/sieben|7/i.test(e.text))",timeout=14000)
                    await page.wait_for_function("events.some(e=>e.type==='reply'&&e.id!==rid&&/neun|9/i.test(e.text)) && Object.keys(robo.queued).some(id=>+id!==rid&&+id>0)",timeout=30000)
                else:
                    await page.wait_for_timeout(1750)
                    assert not await page.evaluate("events.some(e=>e.t>started && e.type==='endpoint')")
                via=await page.evaluate("events.find(e=>e.type==='stop_command')?.by || ''")
                print(case,'PASS',ms,'ms',via,flush=True)
            except Exception as exc:
                print(case,'FAIL',(str(exc) or type(exc).__name__).splitlines()[0],await page.evaluate("events.slice(-24).map(e=>[e.type,e.by,e.text?.slice(0,70)])"),flush=True)
                if is_buddy:
                    print('wake diagnostics',await page.evaluate("""()=>({lamp:document.querySelector('#lamp').dataset.state,canStop:robo.on.canInterrupt(),captured:robo.captureBlocks,submitted:robo.sentMicSamples,windows:buddyWakeDiagnostics().length,maxima:Object.fromEntries(['hey','go','stop'].map(k=>[k,Math.max(...buddyWakeDiagnostics().map(s=>s.scores[k]))]))})"""),flush=True)
                if is_buddy and os.environ.get('ROBBY_TEST_MIC_DIR'):
                    import array,wave
                    samples16=await page.evaluate('window.fixturePCM||[]')
                    if samples16:
                        target=Path(os.environ['ROBBY_TEST_MIC_DIR']);target.mkdir(exist_ok=True,parents=True)
                        with wave.open(str(target/(case+'.wav')),'wb') as out:
                            out.setparams((1,2,16000,0,'NONE','NONE'))
                            out.writeframes(array.array('h',samples16).tobytes())
                failed.append(case)
            finally:await ctx.close()
        await browser.close()
        if failed:raise SystemExit('Failed: '+', '.join(failed))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('url')
    args.add_argument('cases',nargs='*',default=['buddy','buddy-takeover','stop','wait','enough','takeover','combined','button','planning','echo','buddy-echo'])
    opts=args.parse_args()
    asyncio.run(run(opts.url,opts.cases))
