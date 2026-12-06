"""Public browser test with released synthetic wake phrases, an injected microphone and real reply audio."""
import argparse
import asyncio
import base64
import json
import re
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit, parse_qsl, urlencode, urlunsplit

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC


def clip(path, start=None, end=None):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path)]
    if start is not None:
        cmd.extend(['-ss', str(start), '-t', str(end-start)])
    audio = subprocess.check_output(cmd + ['-ar','16000','-ac','1','-f','f32le','pipe:1'])
    return base64.b64encode(audio).decode()


async def check(url, engine, fixture, question, expected):
    parts=urlsplit(url)
    query={**dict(parse_qsl(parts.query)), 'engine':engine}
    url=urlunsplit(parts._replace(query=urlencode(query)))
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',
            args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
        page=await browser.new_page()
        errors=[]
        page.on('pageerror',lambda err:errors.append(str(err)))
        await page.add_init_script(WIRE_MIC + """
            localStorage.setItem('robby.memorySettings', JSON.stringify({enabled:false}));
            """)
        try:
            assert (await page.goto(url)).ok
            await page.wait_for_function('window.robo && !document.querySelector("#call").disabled')
            assert await page.is_checked('#buddy-mode') and await page.input_value('#wake-language')=='de'
            await page.evaluate("""() => {
              window.events=[];window.binary=0;
              const handler=robo.on.message;
              robo.on.message=m=>{if(['buddy_wake','endpoint','reply','asr_sentence','transcript','error','turn_done'].includes(m.type))events.push(m);handler(m)};
              const play=robo.play.bind(robo);robo.play=b=>{binary++;play(b)};
            }""")
            await page.click('#call')
            await page.wait_for_function("document.querySelector('#status').textContent==='Warte auf Hey Robby'",timeout=90000)
            await page.evaluate('data=>inject(data)', clip(fixture,10.95,12.55))  # Hey Rocky
            assert await page.evaluate("document.querySelector('#lamp').dataset.state==='waiting' && robo.sentMicSamples===0")
            for discard in [True,False]:
                await page.evaluate('data=>inject(data)',clip(fixture,0.8,2.25))  # Hey, Robbi
                await page.wait_for_function("document.querySelector('#lamp').dataset.state==='recording'",timeout=8000)
                assert await page.evaluate('robo.sentMicSamples===0')
                if discard:
                    await page.click('#wake-discard')
                    await page.wait_for_timeout(2250)
            await page.evaluate('data=>inject(data)',clip(question))
            assert await page.evaluate('robo.sentMicSamples===0')
            await page.evaluate('data=>inject(data)',clip(fixture,14.35,15.55))  # Los bitte
            await page.wait_for_function("events.some(m=>m.type==='buddy_wake'&&m.reason?.startsWith('Request submitted'))",timeout=35000)
            await page.wait_for_function('binary>0',timeout=120000)
            await page.wait_for_function("events.some(m=>m.type==='turn_done')",timeout=120000)
            result=await page.evaluate("""() => ({
              samples:robo.sentMicSamples, replyPackets:binary,
              user:events.find(e=>e.type==='asr_sentence')?.text || events.filter(e=>e.role==='user'&&e.type==='transcript').map(e=>e.text).join(''),
              answer:document.querySelector('#turns li[data-role=robby]')?.textContent,
              errors:events.filter(e=>e.type==='error').map(e=>e.error),
              state:document.querySelector('#status').textContent
            })""")
            assert result['samples'] and result['replyPackets'] and result['answer'] and not errors and not result['errors'],result
            assert engine!='inkling' or 'los bitte' not in result['user'].lower(),result
            if expected: assert re.search(expected, result['answer'], re.I), result
            print(json.dumps({engine:result},ensure_ascii=False),flush=True)
        except Exception:
            print('Diagnostics',await page.evaluate("""()=>({
              status:document.querySelector('#status')?.textContent,activity:document.querySelector('#activity')?.textContent,
              events:window.events?.slice(-10).map(m=>[m.type,m.reason,m.command_hint,m.error]),
              peaks:window.buddyWakeDiagnostics?.().sort((a,b)=>b.scores.hey_robby-a.scores.hey_robby).slice(0,5), samples:window.robo?.sentMicSamples})"""),errors,flush=True)
            raise
        finally:
            await browser.close()


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('--engine',choices=['gemini','inkling'],default='inkling')
    parser.add_argument('--fixture',type=Path,default=root.parent/'wakewords/examples/reference-voices.wav')
    parser.add_argument('--question',type=Path)
    parser.add_argument('--expect-answer',help='Regular expression for the reply transcript')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        question=args.question
        if not question:
            question=Path(folder)/'question.wav'
            subprocess.run(['espeak-ng','-v','de','-s','146','-w',str(question),'Wie viel ist zwei plus zwei?'],check=True)
        asyncio.run(check(args.url,args.engine,args.fixture,question,args.expect_answer))
