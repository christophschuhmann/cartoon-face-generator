"""Public desk-robot smoke test with real providers, a synthetic microphone and actual PCM."""
import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright
from browser_gemini_live_check import WIRE_MIC, FIXTURES
from browser_haru_content_check import speech as microphone_fixture


async def check(url, speech, buddy):
    with tempfile.TemporaryDirectory() as work:
        request=microphone_fixture('Mach bitte einen Salto.',Path(work),speech,neural=True)
        words={w:microphone_fixture('',Path(work),FIXTURES/(w+'.wav')) for w in ('hey','go')} if buddy else {}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path='/usr/bin/google-chrome',
            args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
        page = await browser.new_page()
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        await page.add_init_script(WIRE_MIC)
        try:
            assert (await page.goto(url)).ok
            await page.wait_for_function('window.robo && !document.querySelector("#call").disabled')
            assert await page.input_value('#live-model') == 'inkling'
            await page.evaluate("""() => {
                window.messages=[];window.firstPCM=0;window.peakFlip=0;
                const prev=robo.on.message;
                robo.on.message=m=>{if(['ready','live_ready','reply','endpoint','avatar_action','turn_done','pipeline_metrics','error','buddy_wake','service_status'].includes(m.type))messages.push(m);prev(m);};
                const receive=robo.play.bind(robo);robo.play=b=>{if(!firstPCM)firstPCM=performance.now();receive(b);};
                setInterval(()=>{peakFlip=Math.max(peakFlip,Math.abs(robotFace.rig.snapshot().bodyFlip||0))},30);
            }""")
            await page.locator('#buddy-mode').set_checked(buddy)
            if buddy: await page.select_option('#wake-language','en')
            await page.click('#call')
            await page.wait_for_function('messages.some(m=>m.type==="ready")',timeout=45000)
            await page.wait_for_timeout(1200)
            if buddy:
                await page.wait_for_function("document.querySelector('#lamp').dataset.state==='waiting'")
                await page.wait_for_timeout(1700)
                assert await page.evaluate('robo.sentMicSamples===0')
                await page.evaluate('data=>inject(data)',words['hey'])
                await page.wait_for_function("document.querySelector('#lamp').dataset.state==='recording'")
            await page.evaluate('data=>inject(data)',request)
            if buddy:
                assert await page.evaluate('robo.sentMicSamples===0')
                await page.evaluate('data=>inject(data)',words['go'])
            await page.wait_for_function('messages.some(m=>m.type==="endpoint")',timeout=20000)
            await page.wait_for_function('messages.some(m=>m.type==="turn_done"||m.type==="error")',timeout=150000)
            data = await page.evaluate("""()=>({endpoint:messages.find(m=>m.type==='endpoint')?.transcript,
                kinds:messages.filter(m=>m.type==='avatar_action').flatMap(m=>m.steps.map(s=>s.kind)),
                peak:peakFlip, chunks:robo.metrics.reply_chunks, metrics:messages.find(m=>m.type==='pipeline_metrics')?.metrics,
                reply:document.querySelector('#turns li[data-role=robby] span')?.textContent,
                failures:messages.filter(m=>m.type==='error')})""")
            metrics=data.pop('metrics') or {}
            stats=[s.get('performance') or {} for s in metrics.get('tts_server_stages',[])]
            print(json.dumps({**data,**{k:metrics.get(k) for k in ('llm_model','llm_actual_provider','llm_ttft_ms','llm_first_sentence_ms','tts_actual_model','tts_first_audio_ms','first_audio_ms','speech_complete')},
                              'batches':[[s.get(k) for k in ('n','beam_width','chunk_ms','mode')] for s in stats]},ensure_ascii=False),flush=True)
            assert not data['failures'] and data['chunks'] and data['peak']>60 and 'somersault' in data['kinds'], data
            assert metrics['tts_actual_model']=='small_rl' and metrics['llm_model'].endswith('inkling-2-mini')
            assert any(s.get('n')==4 and s.get('mode')=='search_quality' and s.get('chunk_ms')==800 for s in stats)
            await page.select_option('#live-model','gemini')
            await page.wait_for_function('messages.some(m=>m.type==="live_ready")',timeout=30000)
            await page.fill('#message','Sag bitte nur: Moin aus Hamburg!')
            await page.locator('#typing button').click()
            await page.wait_for_function('robo.metrics.reply_chunks>0',timeout=30000)
            print('Gemini after live switch:',await page.evaluate('({chunks:robo.metrics.reply_chunks,route:robo.ws.url})'))
            assert not errors,errors
        except Exception:
            print('Diagnostics:',await page.evaluate("""()=>({status:document.querySelector('#status')?.textContent,activity:document.querySelector('#activity')?.textContent, types:window.messages?.slice(-12).map(m=>[m.type,m.text?.slice(0,100)]), pcm:window.robo?.metrics,peak:window.peakFlip})"""),errors,flush=True)
            raise
        finally:
            await browser.close()


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('url')
    args.add_argument('--speech',type=Path,help='German microphone fixture requesting a somersault')
    args.add_argument('--buddy',action='store_true')
    options=args.parse_args()
    asyncio.run(check(options.url,options.speech,options.buddy))
